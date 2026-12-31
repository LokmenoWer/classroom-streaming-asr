/* Single-model CPU worker for antirez/qwen-asr. Only framed data goes to stdout. */
#include "qwen_asr.h"
#include "qwen_asr_kernels.h"
#include "qwen_asr_tokenizer.h"
#include <stdlib.h>
#include <string.h>
#ifdef USE_OPENBLAS
#include <cblas.h>
#endif

_Static_assert(__BYTE_ORDER__ == __ORDER_LITTLE_ENDIAN__, "s16le and uint32_le required");

/* Only qwen_asr.c is built with these two redirects. Its transcribe calls
 * borrow the same read-only BPE tables. main owns them for the worker's life. */
static qwen_tokenizer_t *tokenizer;

qwen_tokenizer_t *borrow_tokenizer(const char *path) {
    (void)path;
    return tokenizer;
}

void return_tokenizer(qwen_tokenizer_t *borrowed) {
    (void)borrowed;
}

static void fail(const char *reason) {
    fprintf(stderr, "qwen_asr_worker: %s\n", reason);
    exit(EXIT_FAILURE);
}

static void count_token(const char *piece, void *userdata) {
    (void)piece;
    int *remaining = userdata;
    if (--*remaining < 0) fail("decode token limit exceeded");
}

static void serve(qwen_ctx_t *ctx) {
    static char prompt[65536 + 1];
    static int16_t pcm[120 * QWEN_SAMPLE_RATE];
    static float audio[120 * QWEN_SAMPLE_RATE];
    int remaining;
    qwen_set_token_callback(ctx, count_token, &remaining);

    for (;;) {
        uint32_t header[2];  /* byte lengths of UTF-8 prompt and mono PCM16 */
        size_t got = fread(header, 1, sizeof header, stdin);
        if (!got && feof(stdin)) return;
        if (got != sizeof header) fail("incomplete header");
        uint32_t p = header[0], n = header[1];
        if (p >= sizeof prompt || n % 2 || n < QWEN_SAMPLE_RATE / 2 || n > sizeof pcm)
            fail("invalid request size");
        if (fread(prompt, 1, p, stdin) != p || memchr(prompt, 0, p))
            fail("invalid prompt");
        if (fread(pcm, 1, n, stdin) != n) fail("incomplete audio");
        prompt[p] = '\0';
        /* Empty prompts must also replace the previous session's prompt. */
        if (strcmp(prompt, ctx->prompt ? ctx->prompt : "") && qwen_set_prompt(ctx, prompt))
            fail("could not set prompt");
        int samples = (int)n / 2;
        for (int i = 0; i < samples; ++i) audio[i] = pcm[i] / 32768.0f;

        /* Offline decoding resets the KV cache for every cut. Stop a runaway
         * decode without returning a truncated transcript as a successful read. */
        remaining = 256 * (1 + (samples - 1) / (30 * QWEN_SAMPLE_RATE));
        char *text = qwen_transcribe_audio(ctx, audio, samples);
        if (!text) fail("transcription failed");
        uint32_t len = (uint32_t)strlen(text);
        if (fwrite(&len, sizeof len, 1, stdout) != 1 ||
            fwrite(text, 1, len, stdout) != len || fflush(stdout))
            fail("response write failed");
        free(text);
    }
}

int main(int argc, char **argv) {
    if (argc != 3) fail("usage: qwen_asr_worker MODEL_DIR THREADS");
    char *end;
    long threads = strtol(argv[2], &end, 10);
    if (*end || threads < 1 || threads > 16) fail("expected 1 to 16 threads");
    qwen_ctx_t *ctx;
    if (strlen(argv[1]) >= sizeof ctx->model_dir) fail("model path too long");
    char vocab[1024];
    snprintf(vocab, sizeof vocab, "%s/vocab.json", argv[1]);
    tokenizer = qwen_tokenizer_load(vocab);
    if (!tokenizer || tokenizer->vocab_size != QWEN_TOKEN_ENDOFTEXT || !tokenizer->merge_map)
        fail("invalid vocab.json or merges.txt");
#ifdef USE_OPENBLAS
    openblas_set_num_threads((int)threads);
#endif
    qwen_set_threads((int)threads);
    ctx = qwen_load(argv[1]);
    if (!ctx) fail("model load failed");
    if (printf("QASR1 %s\n", ctx->config.enc_layers == 18 ? "0.6B" : "1.7B") < 0 || fflush(stdout))
        fail("handshake failed");
    serve(ctx);
    qwen_set_threads(1);
    qwen_free(ctx);
    qwen_tokenizer_free(tokenizer);
    return 0;
}
