"""Run the production Protocol v2 server on loopback with deterministic model outputs."""
import asyncio
import sys
from pathlib import Path
from unittest.mock import patch

from websockets.asyncio.server import serve

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "server"))
import asr_server  # noqa: E402


async def main(folder):
    asr_server.RECORDINGS = folder
    asr_server.CONFIG_PATH = folder / "unused.json"
    with patch.object(asr_server, "StreamingRecognizer"), patch.object(asr_server, "create_corrector"):
        app = asr_server.AsrServer(dict(model="test", token="local+token&1"))

    draft_calls = {"n": 0}
    correct_calls = {"n": 0}

    def fake_recognize(session, pcm, final):
        if final:
            return ""
        draft_calls["n"] += 1
        return "草稿"

    def fake_correct(session, pcm, context_hint=None):
        correct_calls["n"] += 1
        return "上半节" if correct_calls["n"] == 1 else "下半节"

    app.recognizer.recognize.side_effect = fake_recognize
    app.corrector.correct.side_effect = fake_correct
    async with serve(app.handle, "127.0.0.1", 0) as listener:
        (folder / "port").write_text(str(listener.sockets[0].getsockname()[1]))
        await asyncio.sleep(30)


if __name__ == "__main__":
    asyncio.run(main(Path(sys.argv[1])))
