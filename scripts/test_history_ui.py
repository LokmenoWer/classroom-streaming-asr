"""Run iOS history UI tests against temporary classes on a throwaway simulator."""
import json
from pathlib import Path
import subprocess
import sys
import tempfile
import time
import os

ROOT = Path(__file__).resolve().parents[1]


def create_simulator():
    runtimes = json.loads(subprocess.check_output(["xcrun", "simctl", "list", "runtimes", "-j"]))["runtimes"]
    for runtime in sorted(runtimes, key=lambda r: tuple(map(int, r["version"].split("."))), reverse=True):
        if not runtime["isAvailable"] or not runtime["name"].startswith("iOS "):
            continue
        phones = [d for d in runtime.get("supportedDeviceTypes", ()) if d.get("productFamily") == "iPhone"]
        if phones:
            model = next((d for d in phones if d["name"] in ("iPhone 17e", "iPhone 16")), phones[0])
            return subprocess.check_output(["xcrun", "simctl", "create", "Classroom-History-Tests",
                                            model["identifier"], runtime["identifier"]], text=True).strip()
    raise SystemExit("请在 Xcode 中安装 iOS 模拟器运行时。")


def run_tests(folder: Path):
    fixture = subprocess.Popen([sys.executable, "server/tests/history_fixture.py", str(folder),
                                "--lifetime", "1800"], cwd=ROOT)
    simulator = None
    try:
        port = folder / "port"
        for _ in range(300):
            if port.is_file() and port.read_text().strip().isdigit():
                break
            if fixture.poll() is not None:
                raise SystemExit("本机测试服务启动失败。")
            time.sleep(.1)
        else:
            raise SystemExit("测试服务等待超时。")
        simulator = create_simulator()
        env = dict(os.environ, TEST_RUNNER_ASR_FIXTURE_PORT=port.read_text().strip())
        command = ["xcodebuild", "test", "-project", "ios/ClassroomASR.xcodeproj", "-scheme", "ClassroomASR",
                   "-destination", f"platform=iOS Simulator,id={simulator}", "-parallel-testing-enabled", "NO",
                   "-derivedDataPath", "ios/build/HistoryUITests", "-only-testing:ClassroomASRUITests"]
        return subprocess.run(command, cwd=ROOT, env=env, timeout=1500).returncode
    finally:
        if fixture.poll() is None:
            fixture.terminate()
            fixture.wait()
        if simulator:
            subprocess.run(["xcrun", "simctl", "shutdown", simulator], stderr=subprocess.DEVNULL)
            subprocess.run(["xcrun", "simctl", "delete", simulator], check=True)


if __name__ == "__main__":
    with tempfile.TemporaryDirectory(prefix="classroom-ui-") as tmp:
        sys.exit(run_tests(Path(tmp)))
