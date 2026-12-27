"""Apple Silicon Qwen backend. Import MLX only on the inference thread."""
import asyncio
import logging
import platform
import re
import sys
from concurrent.futures import ThreadPoolExecutor

if __package__:
    from . import mlx_decode
    from .acoustic_reader import AcousticWorker
    from .mlx_crops import read_between
    from .mlx_vocab import TokenRanker
    from .mlx_ordered import prepare_ordered_layers
    from .mlx_window import resample
    from .audio import SAMPLE_RATE, pcm_float
else:
    import mlx_decode
    from acoustic_reader import AcousticWorker
    from mlx_crops import read_between
    from mlx_vocab import TokenRanker
    from mlx_ordered import prepare_ordered_layers
    from mlx_window import resample
    from audio import SAMPLE_RATE, pcm_float

MLX_MODEL = "mlx-community/Qwen3-ASR-1.7B-bf16"
# At least 20 consecutive characters. Short units also match in groups
# (e.g. a two-character unit repeated ten times). Allow ordinary stutters.
_DECODE_LOOP = re.compile(r"(.{4,32})\1{4}")


def select_qwen_backend(config, system=None, machine=None):
    backend = config.get("qwen_backend", "auto").lower()
    if backend == "auto":
        apple = (system or sys.platform) == "darwin" and (machine or platform.machine()) == "arm64"
        return "mlx" if apple else "pytorch"
    if backend not in {"pytorch", "mlx"}:
        raise ValueError(f"未知 qwen_backend：{backend}，可选 auto、pytorch、mlx")
    return backend


class MLXQwenCorrector:
    backend = device = "mlx"

    def __init__(self, model_path, context, *, int8=False):
        self.context = context
        # MLX streams are thread-local, including model initialization.
        self.executor = ThreadPoolExecutor(max_workers=1, thread_name_prefix="mlx-asr")
        try:
            self.model = self.executor.submit(self._load, model_path, int8).result()
        except BaseException:
            self.executor.shutdown()
            raise
        self._verify_enabled = mlx_decode.supported(self.model)
        self._boundary_enabled = self._verify_enabled
        self.acoustic = None

    early = None

    def enable_prefill(self):
        if self._verify_enabled and getattr(self.model, "_asr_ordered", None):
            if __package__:
                from .mlx_prefix import LivePrefix
            else:
                from mlx_prefix import LivePrefix
            self.early = LivePrefix(self.executor, self.model, self.context)

    def prefill(self, buffer):
        if self.early is not None and self._verify_enabled and getattr(self.model, "_asr_ordered", None):
            self.early.offer(buffer)

    def enable_coverage(self):
        if self._verify_enabled and self.acoustic is None:
            self.acoustic = AcousticWorker.open_local()

    def close(self, wait=True):
        if self.early is not None:
            self.early.close()
        try:
            self.executor.shutdown(wait=wait)
        finally:
            if self.acoustic is not None:
                self.acoustic.close(wait)

    def _start_coverage(self, audio):
        if self.acoustic is None:
            return None
        try:
            return self.acoustic.submit(audio)
        except Exception:
            # A failed CPU job must not disable MLX verification.
            logging.exception("逐帧任务未能启动，保留双模型识别")
            return None

    @staticmethod
    def _load(model_path, int8):
        from qwen3_asr_mlx import Qwen3ASR

        logging.info("正在加载 Qwen3-ASR MLX 模型，model=%s", model_path)
        model = Qwen3ASR.from_pretrained(model_path)
        if int8:
            import mlx.core as mx
            import mlx.nn as nn

            # The decoder shares its output weights with the embedding.
            decoder = getattr(model, "_decoder", None)
            if isinstance(decoder, nn.Module):
                nn.quantize(decoder, bits=8, group_size=64,
                            class_predicate=lambda _, layer: isinstance(layer, nn.Linear))
                mx.eval(decoder.parameters())
                if mlx_decode.supported(model):
                    model._asr_ordered = prepare_ordered_layers(decoder)
                    model._asr_ranker = TokenRanker(
                        decoder.embed_tokens.weight, prefilter=True,
                    )
                mx.clear_cache()
                mx.set_cache_limit(256 * 1024**2)
            else:
                logging.warning("未找到兼容的 MLX 解码器，沿用原始精度")
        return model

    def _combine_context(self, context_hint: str | None = None) -> str:
        hint = (context_hint or "").strip()
        if not hint:
            return self.context
        base = (self.context or "").strip()
        if not base:
            return hint
        return f"{base}\n{hint}"

    def _is_prompt_echo(self, text: str, context_hint: str | None = None) -> bool:
        normalized = "".join(c for c in text if c.isalnum()).lower()
        if not normalized:
            return False
        base = "".join(c for c in (self.context or "") if c.isalnum()).lower()
        if base and (normalized == base or (len(normalized) >= 6 and normalized in base)):
            return True
        hint_raw = (context_hint or "").strip()
        if not hint_raw:
            return False
        hint = "".join(c for c in hint_raw if c.isalnum()).lower()
        if hint:
            if normalized == hint:
                return True
            # Reject exact echo of any delimiter-separated hint clause, or a very long
            # verbatim substring (>= 12 alnum chars), without falsely flagging a short
            # legitimate spoken phrase that merely happens to appear inside a hint sentence.
            if len(normalized) >= 6:
                for clause in hint_raw.replace("\n", "；").replace(";", "；").split("；"):
                    clause_norm = "".join(c for c in clause if c.isalnum()).lower()
                    if clause_norm and normalized == clause_norm:
                        return True
            if len(normalized) >= 12 and normalized in hint:
                return True
        combined = self._combine_context(hint_raw)
        if combined != hint_raw and combined != self.context:
            combined_norm = "".join(c for c in combined if c.isalnum()).lower()
            if combined_norm and normalized == combined_norm:
                return True
        return False

    def correct(self, session, pcm, context_hint: str | None = None):
        return self.executor.submit(self._infer, pcm, context_hint).result()

    async def correct_async(self, pcm, context_hint: str | None = None):
        return await asyncio.get_running_loop().run_in_executor(
            self.executor, self._infer, pcm, context_hint
        )

    async def correct_with_status_async(
        self, pcm, context_hint: str | None = None
    ) -> tuple[str, bool]:
        return await asyncio.get_running_loop().run_in_executor(
            self.executor, self._infer_with_status, pcm, context_hint
        )

    async def verify_draft_async(self, pcm: bytes, draft_text: str) -> tuple[str, bool, bool]:
        """First-pass correction with a proposal buffer separate from context."""
        text, echo = await asyncio.get_running_loop().run_in_executor(
            self.executor, self._infer_with_status, pcm, None, draft_text
        )
        return text, echo, False

    async def verify_boundary_async(self, pcm: bytes, boundary_text: str) -> tuple[str, bool, bool]:
        """Check proposals from earlier ASR output without first-pass word edits."""
        text, echo = await asyncio.get_running_loop().run_in_executor(
            self.executor, self._infer_with_status, pcm, None, "", boundary_text
        )
        return text, echo, False

    async def read_context_async(self, pcm: bytes, left: str, right: str, fraction: float) -> str:
        """A pair of bigrams requests a blind read. A clause boundary supplies a prefix."""
        if not self._verify_enabled or not 0 <= fraction <= 1:
            return ""
        return await asyncio.get_running_loop().run_in_executor(
            self.executor, self._read_context, pcm, left, right, fraction
        )

    def _read_context(self, pcm, left, right, fraction):
        audio = pcm_float(pcm)
        if not 8 * SAMPLE_RATE < len(audio) <= 30 * SAMPLE_RATE:
            return ""
        with self.model._lock:
            window = mlx_decode.AudioWindow(self.model, audio, self.context)
            if len(left) == len(right) == 2:
                return read_between(window, left, right, fraction)
            prefix = window.tokenizer.encode(left)[-9:]
            check = ()
            for seconds, ratio in ((6, 1.08), (5, 1.20)):
                width = seconds * SAMPLE_RATE
                start = max(0, min(len(audio) - width, round(len(audio) * fraction) - width // 2))
                signal = resample(audio[start:start + width], ratio)
                _, check = window.read_until(
                    signal, prefix, lambda tail: right in tail, check, limit=8,
                    first_min=0.75, rest_min=0.75,
                )
                if not check:
                    return ""
            return window.tokenizer.decode(list(check))

    def _infer(self, pcm, context_hint: str | None = None) -> str:
        text, _ = self._infer_with_status(pcm, context_hint)
        return text

    def _infer_with_status(
        self, pcm, context_hint: str | None = None, draft_text: str = "", boundary_text: str = ""
    ) -> tuple[str, bool]:
        audio = pcm_float(pcm)
        if audio.size < SAMPLE_RATE // 4:
            return "", False
        context = self._combine_context(context_hint)
        max_tokens = 256 if audio.size > 8 * SAMPLE_RATE else 128
        # Penalizing tokens used earlier in the utterance can suppress repeated
        # names and terms. Use the stronger penalty only to retry a decoding loop.
        for penalty in (1.0, 1.2):
            verified = None
            if penalty == 1.0 and not context_hint and audio.size <= 30 * SAMPLE_RATE:
                if boundary_text and self._boundary_enabled:
                    try:
                        verified = mlx_decode.transcribe(
                            self.model, audio, context, boundary_text, max_tokens, relisten=True
                        )
                    except Exception:
                        self._boundary_enabled = False
                        logging.exception("MLX 边界核对不可用，改用原生解码")
                elif draft_text and self._verify_enabled:
                    try:
                        track = self._start_coverage(audio)
                        prefix = self.early
                        if prefix is not None and not prefix.matches(pcm, context):
                            prefix = None
                        verified = mlx_decode.transcribe(
                            self.model, audio, context, draft_text, max_tokens,
                            acoustic=track, prefix=prefix,
                        )
                    except Exception:
                        self._verify_enabled = False
                        logging.exception("MLX 草稿核对不可用，改用原生解码")
            if verified is None:
                verified = self.model.transcribe(
                    audio, language=None, context=context, max_tokens=max_tokens,
                    repetition_penalty=penalty,
                ).text
            text = verified.strip()
            if self._is_prompt_echo(text, context_hint):
                return "", True
            if not _DECODE_LOOP.search("".join(c for c in text if c.isalnum())):
                return text, False
        # Let the caller retain the draft if neither pass produced usable text.
        return "", False
