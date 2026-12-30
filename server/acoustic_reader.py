"""Independent frame evidence for the same immutable PCM window as the MLX decoder."""
import asyncio
import logging
import math
import re
from concurrent.futures import ThreadPoolExecutor
from functools import cached_property

if __package__:
    from .acoustic_model import VOCAB, model_folder, verify_model
    from .acoustic_timeline import Peak, Reading, Rival
    from .mlx_window import letters, resample
    from .audio import AudioReview, SAMPLE_RATE, pcm_float
else:
    from acoustic_model import VOCAB, model_folder, verify_model
    from acoustic_timeline import Peak, Reading, Rival
    from mlx_window import letters, resample
    from audio import AudioReview, SAMPLE_RATE, pcm_float

_SPECIAL = re.compile(r"<\|[^<>]+\|>")


def collapse(blank, decode, ids, scores):
    """Retain frame numbers. A blank splits two occurrences of the same word."""
    peaks = []
    previous = blank
    for i, (token, score) in enumerate(zip(ids, scores, strict=True)):
        if token != previous and token != blank:
            word = letters(_SPECIAL.sub("", decode([token])))
            top, second = score
            peaks.extend(Peak(ch, i, top, top - second) for ch in word)
        previous = token
    return Reading(len(ids), tuple(peaks))


def _read_peaks(logits, blank, decode):
    """Only normalize rows that start a nonblank run. Keep absolute frame indices."""
    import numpy as np
    import torch

    ids = logits.numpy().argmax(axis=-1)
    starts = ids != blank
    starts[1:] &= ids[1:] != ids[:-1]
    rows = np.flatnonzero(starts)
    if not rows.size:
        return Reading(len(ids), ())
    # The vocabulary is large. Avoid a second full frame-by-vocabulary
    # matrix and a top-two search over blank frames.
    peaks = logits.index_select(0, torch.from_numpy(rows))
    scores = peaks.log_softmax(-1).topk(2, dim=-1).values
    values = np.zeros((len(ids), 2), dtype=np.float32)
    values[rows] = scores.numpy()
    return collapse(blank, decode, ids.tolist(), values.tolist())


def _encode(encoder, signal, lengths):
    """Run the unpadded case without allocating two full attention masks per layer.

    One contiguous CPU window has no samples to mask. Preserve both stacks,
    both normalizations and the original layer implementations. The regular
    entry point remains authoritative for padded windows or an unknown layout.
    """
    if (signal.shape[0] != 1 or lengths.item() != signal.shape[1]
            or type(encoder).__module__ != "funasr.models.sense_voice.model"
            or type(encoder).__name__ != "SenseVoiceEncoderSmall" or encoder.training):
        return encoder(signal, lengths)[0]

    state = encoder.embed(signal * (encoder.output_size() ** .5))
    for stack in (encoder.encoders0, encoder.encoders):
        for layer in stack:
            state = layer(state, None)[0]
    state = encoder.after_norm(state)
    for layer in encoder.tp_encoders:
        state = layer(state, None)[0]
    return encoder.tp_norm(state)


def _rivals(logits, blank, decode):
    """A few runner-up syllables on blank frames, never added to the greedy text."""
    import numpy as np

    if blank != 0 or logits.size(1) < 2:
        return ()
    scores = logits.numpy()
    delta = scores[:, 1:].max(axis=1) - scores[:, 0]
    ids = np.flatnonzero((delta >= -1.5) & (delta <= 0.))
    rivals = []
    for i in ids.tolist():
        token = scores[i, 1:].argmax().item() + 1
        text = decode([token])
        if len(text) == 1 and "一" <= text <= "鿿":
            rivals.append(Rival(text, i, float(delta[i])))
    return tuple(rivals)


def _review_logits(logits, blank, tokenizer):
    """Use the automatic language and event queries, not an energy threshold."""
    if logits.size(0) <= 4:
        return None
    no_voice, speech, chinese = (tokenizer.piece_to_id(tag) for tag in
                                 ("<|nospeech|>", "<|Speech|>", "<|zh|>"))
    if min(no_voice, speech, chinese) <= 0:
        return None
    tags = logits[:4].softmax(-1)
    frames = logits[4:]
    if tags[0, no_voice] >= .98 and tags[2, speech] < .05:
        # One possible syllable anywhere, including at the edges, vetoes
        # classifying this entire window as background.
        if frames.softmax(-1)[:, blank].min() >= .95:
            return AudioReview(non_speech=True)
    elif tags[2, speech] >= .90 and tags[0, chinese] >= .90:
        words = _read_peaks(frames, blank, tokenizer.decode).words
        if len(words) >= 4 and len(set(words)) >= 3:
            return AudioReview(words=words)
    return None


class FrameReader:
    """Pinned local FunASR encoder. Never fetch or run code from a model directory."""

    def __init__(self, folder):
        verify_model(folder)
        import sentencepiece
        import torch
        import yaml
        from funasr.frontends.wav_frontend import WavFrontend
        from funasr.models.sense_voice.model import SenseVoiceSmall

        config = yaml.safe_load((folder / "config.yaml").read_text(encoding="utf-8"))
        self.frontend = WavFrontend(**dict(config["frontend_conf"], dither=0.,
                                          cmvn_file=str(folder / "am.mvn")))
        self.tokenizer = sentencepiece.SentencePieceProcessor(model_file=str(folder / VOCAB))
        # Memory-map the CPU weights. Never allocate or randomize a second copy.
        weights = torch.load(folder / "model.pt", map_location="cpu", mmap=True, weights_only=True)
        with torch.device("meta"):
            m = SenseVoiceSmall(
                encoder=config["encoder"], encoder_conf=config["encoder_conf"],
                input_size=self.frontend.output_size(), vocab_size=self.tokenizer.get_piece_size(),
                **config["model_conf"],
            )
        m.load_state_dict(weights, strict=True, assign=True)
        self.model = m.eval()
        # Up to 30 seconds of 60 ms frames plus the four query frames.
        if __package__:
            from .paraformer_cpu import optimize_streaming_filters
        else:
            from paraformer_cpu import optimize_streaming_filters
        optimize_streaming_filters(self.model.encoder, max_steps=504)
        # SenseVoiceSmall reserves four input frames for language, event,
        # emotion and number formatting. None represents speech.
        self.query = torch.tensor([[m.lid_dict["zh"], 1, 2, m.textnorm_dict["woitn"]]])

        self.accelerated = None

    def prepare(self):
        """Initialize the optional acceleration on its own worker thread."""
        if __package__:
            from .acoustic_mlx import prepare_encoder
        else:
            from acoustic_mlx import prepare_encoder
        self.accelerated = prepare_encoder(self.model, self._cpu)

    def _cpu(self, signal, lengths, prefix):
        encoded = _encode(self.model.encoder, signal, lengths)
        return self.model.ctc.ctc_lo(encoded)[0, prefix:]

    def _logits(self, signal, lengths, prefix):
        if self.accelerated is not None and signal.shape[0] == 1 and lengths.item() == signal.shape[1]:
            try:
                return self.accelerated(signal, prefix)
            except Exception:
                self.accelerated = None
                logging.exception("MLX 逐帧识别失败，本段和后续音频改用 CPU")
        return self._cpu(signal, lengths, prefix)

    def read(self, audio):
        import torch

        with torch.inference_mode():
            x, lengths = self.frontend(torch.from_numpy(audio)[None, :], [audio.size])
            prefix = self.model.embed(self.query)
            n = prefix.size(1)
            logits = self._logits(torch.cat((prefix, x), dim=1), lengths + n, n)
            args = logits, self.model.blank_id, self.tokenizer.decode
            track = _read_peaks(*args)
            return track._replace(rivals=_rivals(*args))

    def _auto_review(self, audio):
        import torch

        with torch.inference_mode():
            x, lengths = self.frontend(torch.from_numpy(audio)[None, :], [audio.size])
            query = self.query.clone()
            query[0, 0] = self.model.lid_dict["auto"]
            prefix = self.model.embed(query)
            logits = self._logits(torch.cat((prefix, x), dim=1), lengths + prefix.size(1), 0)
            return _review_logits(logits, self.model.blank_id, self.tokenizer)

    def _local_speech(self, audio):
        """Short speech can vanish in the context of a long noisy window.

        Cover both edges with overlapping 800 ms views. Project only the
        event query, never the whole frame-by-vocabulary matrix per view.
        """
        import numpy as np
        import torch

        width = 8 * SAMPLE_RATE // 10
        count = 1 + math.ceil((audio.size - width) / (width // 2))
        starts = np.linspace(0, audio.size - width, count, dtype=int)
        # The very first/last syllable has no neighbouring window on one
        # side. Give it a second view with a short silent margin. This
        # padding is only for the veto and never enters the stored audio.
        margin = width // 4
        windows = np.stack([
            np.pad(audio[:width - margin], (margin, 0)),
            *(audio[i:i + width] for i in starts),
            np.pad(audio[-(width - margin):], (0, margin)),
        ])
        count = len(windows)
        speech = self.tokenizer.piece_to_id("<|Speech|>")
        with torch.inference_mode():
            query = self.query.clone()
            query[0, 0] = self.model.lid_dict["auto"]
            prefix = self.model.embed(query)
            x, lengths = self.frontend(torch.from_numpy(windows), [width] * count)
            signal = torch.cat((prefix.expand(count, -1, -1), x), dim=1)
            encoded = _encode(self.model.encoder, signal, lengths + prefix.size(1))
            scores = self.model.ctc.ctc_lo(encoded[:, 2]).softmax(-1)[:, speech]
            # Be more conservative for isolated edge cues. Elsewhere the
            # windows overlap and can provide two consecutive observations.
            return bool(not torch.isfinite(scores).all()
                        or (scores[:2] >= .75).any() or (scores[-2:] >= .75).any()
                        or (scores >= .95).any()
                        or ((scores[1:] >= .90) & (scores[:-1] >= .90)).any())

    def review(self, audio):
        first = self._auto_review(audio)
        if first is None or not first.non_speech:
            return first
        # Require two explicit no-speech decisions. Blank text alone is
        # never enough to treat a failed clip as covered.
        second = self._auto_review(resample(audio, 1.04))
        return first if second == first and not self._local_speech(audio) else None


class FrameJob:
    """Own one immutable window. A second pass is only needed for disputed gaps."""

    def __init__(self, primary, submit_alternate):
        self.primary = primary
        self._submit_alternate = submit_alternate

    def ready(self):
        return self.primary.done()

    def result(self, timeout):
        return self.primary.result(timeout=timeout)

    @cached_property
    def _alternate(self):
        try:
            return self._submit_alternate() if self._submit_alternate else None
        except Exception:
            logging.exception("无法安排变速逐帧核对")
            return None

    def prefetch(self):
        """Start the optional read. This never waits for its result."""
        return self._alternate is not None

    @cached_property
    def _second(self):
        try:
            return self._alternate.result(timeout=.75) if self._alternate is not None else None
        except TimeoutError:
            logging.debug("变速逐帧核对超时，保留原速核对")
        except Exception:
            logging.exception("变速逐帧识别失败，保留原速核对")
        return None

    def confirm(self):
        return self._second


class AcousticWorker:
    """A separate, single-slot frame reader for the serialized ASR decoder."""

    @classmethod
    def open_local(cls):
        try:
            folder = model_folder()
            if not folder.is_dir():
                return None
            reader = FrameReader(folder)
            worker = cls(reader)
        except Exception:
            logging.exception("本地逐帧模型不可用，保留双模型识别")
            return None
        try:
            worker._pool.submit(reader.prepare).result()
        except Exception:
            logging.exception("逐帧加速初始化失败，保留 CPU 逐帧识别")
        logging.info("已启用本地逐帧核对，模型 SenseVoiceSmall")
        return worker

    def __init__(self, reader):
        self._reader = reader
        self._pool = ThreadPoolExecutor(max_workers=1, thread_name_prefix="asr-frames")
        self._pending = None

    async def review(self, pcm: bytes) -> AudioReview | None:
        """Save-only review. Never queue behind an in-flight live read."""
        if (not 2 * SAMPLE_RATE <= len(pcm) // 2 <= 28 * SAMPLE_RATE
                or self._pending is not None and not self._pending.done()):
            return None
        future = self._pending = self._pool.submit(self._reader.review, pcm_float(pcm))
        return await asyncio.wrap_future(future)

    def submit(self, audio):
        # The previous window may already have fallen back to the draft.
        # Do not queue additional audio or reuse its result for another window.
        if self._pending is not None and not self._pending.done():
            return None
        primary = self._pending = self._pool.submit(self._reader.read, audio)
        if not 8 * SAMPLE_RATE < audio.size <= 30 * SAMPLE_RATE / 1.04:
            return FrameJob(primary, None)

        def submit_alternate():
            # A stale job must not delay a more recent window.
            if self._pending is not primary or not primary.done():
                return None
            # Fractional np.arange can include one extra sample at the end.
            n = round(audio.size * 1.04)
            self._pending = self._pool.submit(lambda: self._reader.read(resample(audio, 1.04)[:n]))
            return self._pending

        return FrameJob(primary, submit_alternate)

    def close(self, wait):
        self._pool.shutdown(wait=wait, cancel_futures=True)
