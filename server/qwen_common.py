"""Backend selection and safeguards shared by the local Qwen decoders."""
import platform
import re
import sys

# At least 20 consecutive characters. Short units also match in groups
# (e.g. a two-character unit repeated ten times). Allow ordinary stutters.
_DECODE_LOOP = re.compile(r"(.{4,32})\1{4}")


def select_qwen_backend(config, system=None, machine=None):
    backend = config.get("qwen_backend", "auto").lower()
    if backend == "auto":
        apple = (system or sys.platform) == "darwin" and (machine or platform.machine()) == "arm64"
        return "mlx" if apple else "pytorch"
    if backend not in {"pytorch", "mlx", "antirez", "speech.cpp", "none"}:
        raise ValueError(f"未知 qwen_backend：{backend}，可选 auto、pytorch、mlx、antirez、speech.cpp、none")
    return backend


def has_decode_loop(text: str) -> bool:
    return bool(_DECODE_LOOP.search("".join(c for c in text if c.isalnum())))


class QwenPrompt:
    context: str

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
