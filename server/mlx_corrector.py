"""Apple Silicon Qwen backend. Import MLX only on the inference thread."""
import asyncio
import logging
import platform
import sys
from concurrent.futures import ThreadPoolExecutor

if __package__:
    from .audio import SAMPLE_RATE, pcm_float
else:
    from audio import SAMPLE_RATE, pcm_float

MLX_MODEL = "mlx-community/Qwen3-ASR-1.7B-bf16"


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
                mx.clear_cache()
                mx.set_cache_limit(256 * 1024**2)
            else:
                logging.warning("未找到兼容的 MLX 解码器，沿用原始精度")
        return model

    def correct(self, session, pcm):
        return self.executor.submit(self._infer, pcm).result()

    async def correct_async(self, pcm):
        return await asyncio.get_running_loop().run_in_executor(self.executor, self._infer, pcm)

    def _infer(self, pcm):
        audio = pcm_float(pcm)
        if audio.size < SAMPLE_RATE // 4:
            return ""
        # On quiet clips MLX can repeat the previous transcript or the prompt.
        result = self.model.transcribe(audio, language=None, context=self.context,
                                       max_tokens=256 if audio.size > 8 * SAMPLE_RATE else 128)
        text = result.text.strip()
        normalized = "".join(c for c in text if c.isalnum())
        prompt = "".join(c for c in self.context if c.isalnum())
        if normalized == prompt or (len(normalized) >= 6 and normalized in prompt):
            return ""
        return text
