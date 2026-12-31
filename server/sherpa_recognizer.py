"""Local sherpa-onnx streaming drafts, with one decoder stream per active cut."""
import logging
import threading
from pathlib import Path

_ROOT = Path(__file__).resolve().parents[1]
_PARTS = {
    "transducer": ("encoder", "decoder", "joiner"),
    "paraformer": ("encoder", "decoder"),
    "zipformer2_ctc": ("model",),
}
MODEL_TYPES = tuple(_PARTS)


def _model_file(directory, part, config):
    key = "sherpa_ctc_model" if part == "model" else f"sherpa_{part}"
    if key in config:
        path = directory / config[key]
    elif part == "tokens":
        path = directory / "tokens.txt"
    else:
        candidates = [p for p in directory.glob(f"{part}*.onnx") if p.is_file()]
        # Keep the transducer decoder in full precision when both variants
        # exist. A quantized decoder can produce repeated words.
        prefer_int8 = part != "decoder" or config.get("sherpa_model_type", "transducer") != "transducer"
        preferred = [p for p in candidates if ("int8" in p.name.lower()) == prefer_int8] or candidates
        if not preferred:
            raise FileNotFoundError(f"{directory} 中未找到 {part}*.onnx，请检查模型或指定 {key}")
        if len(preferred) > 1:
            raise ValueError(f"{directory} 中有多个 {part} 文件，请用 {key} 指定其中一个")
        path = preferred[0]
    if not path.is_file():
        raise FileNotFoundError(f"未找到 {key} 文件：{path}")
    return str(path)


class SherpaRecognizer:
    backend = "sherpa-onnx"
    device = "cpu"
    # A later result can replace the previous hypothesis, including its prefix.
    returns_full_text = True

    def __init__(self, config):
        kind = config.get("sherpa_model_type", "transducer")
        if kind not in MODEL_TYPES:
            raise ValueError(f"sherpa_model_type 可选 {'、'.join(MODEL_TYPES)}")
        if config.get("streaming_device", self.device) != self.device:
            raise ValueError("sherpa-onnx 草稿请设置 streaming_device 为 cpu")
        threads = config.get("draft_threads", 1)
        if type(threads) is not int or not 1 <= threads <= 64:
            raise ValueError("draft_threads 必须为 1 到 64 的整数")
        directory = (_ROOT / config["model"]).resolve()
        if not directory.is_dir():
            raise FileNotFoundError(f"请将 model 设为本地流式 sherpa-onnx 模型目录：{directory}")
        files = {part: _model_file(directory, part, config) for part in ("tokens", *_PARTS[kind])}

        try:
            from sherpa_onnx import OnlineRecognizer
        except ImportError as exc:
            raise ImportError("请先安装 server/requirements-sherpa.txt 中的依赖") from exc

        self.lock = threading.Lock()
        self._stream_key = object()
        # AudioBuffer owns all boundaries, including silence, pause and save.
        factory = getattr(OnlineRecognizer, f"from_{kind}")
        self.model = factory(**files, num_threads=threads, provider=self.device,
                             decoding_method="greedy_search", enable_endpoint_detection=False)
        logging.info("已加载 sherpa-onnx 流式草稿，模型类型=%s，CPU 线程=%d", kind, threads)

    def recognize(self, session, pcm: bytes, is_final: bool = False) -> str:
        if __package__:
            from .audio import SAMPLE_RATE, pcm_float
        else:
            from audio import SAMPLE_RATE, pcm_float

        # Zipformer zh-14M can still withhold the last syllable at a hard
        # cut with only AudioBuffer's 500 ms. Give the decoder 1 s in total
        # without changing the segment used for correction or the WAV.
        if is_final:
            half_second = bytes(SAMPLE_RATE)
            pcm += half_second if pcm.endswith(half_second) else 2 * half_second
        samples = pcm_float(pcm)
        with self.lock:
            stream = session.cache.get(self._stream_key)
            if stream is None:
                stream = self.model.create_stream()
                session.cache[self._stream_key] = stream
            try:
                if samples.size:
                    stream.accept_waveform(SAMPLE_RATE, samples)
                if is_final:
                    stream.input_finished()
                while self.model.is_ready(stream):
                    self.model.decode_stream(stream)
                return self.model.get_result(stream)
            finally:
                if is_final:
                    session.cache.pop(self._stream_key, None)
