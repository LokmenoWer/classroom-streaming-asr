"""Run the production protocol on loopback with deterministic model outputs."""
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
    app.recognizer.recognize.side_effect = lambda session, pcm, final: "" if final else "草稿"
    app.corrector.correct.side_effect = ["上半节", "下半节"]
    async with serve(app.handle, "127.0.0.1", 0) as listener:
        (folder / "port").write_text(str(listener.sockets[0].getsockname()[1]))
        await asyncio.sleep(30)


if __name__ == "__main__":
    asyncio.run(main(Path(sys.argv[1])))
