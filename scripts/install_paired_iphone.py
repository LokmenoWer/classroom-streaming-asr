"""Install a signed local build and import this Mac's pairing into one iPhone."""
from __future__ import annotations

import argparse
from datetime import datetime, timezone
import json
import os
from pathlib import Path
import plistlib
import subprocess
import time

PROFILE = Path.home() / "Library/Application Support/ClassroomASR/Remote/pairing.json"
TRANSFER = "Library/ClassroomASR-pairing.json"


def device(device_id, *args, timeout=12):
    # Never log app container contents, provisioning data or other apps.
    # Launch treats every argument after the bundle ID as an App argument.
    # Put CoreDevice's flags before any positional parameters.
    proc = subprocess.run(
        ["xcrun", "devicectl", "device", *args[:2], "--device", device_id,
         "--timeout", str(timeout), "--quiet", "--json-output", "-", *args[2:]],
        capture_output=True, text=True, timeout=timeout + 10,
    )
    if proc.returncode:
        raise RuntimeError(" ".join(args[:2]))
    return json.loads(proc.stdout).get("result", {})


def check_build(app, device_id, *, pairing=True):
    if pairing and not PROFILE.is_file():
        raise SystemExit("未找到这台 Mac 的配对文件。")
    info = plistlib.loads((app / "Info.plist").read_bytes())
    if info["CFBundleExecutable"] != "ClassroomASR":
        raise SystemExit("请选择课堂转录的真机版 App。")
    subprocess.run(["codesign", "--verify", "--strict", "--deep", app], check=True)
    embedded = subprocess.check_output(["security", "cms", "-D", "-i", app / "embedded.mobileprovision"])
    profile = plistlib.loads(embedded)
    if device_id not in profile.get("ProvisionedDevices", ()):
        raise SystemExit("该签名未包含指定的 iPhone。")
    expiry = profile["ExpirationDate"].replace(tzinfo=timezone.utc).astimezone()
    if expiry <= datetime.now(timezone.utc):
        raise SystemExit("开发签名已失效，请在 Xcode 中重新签名。")
    print(f"已验证课堂转录 {info['CFBundleShortVersionString']}。开发描述文件有效至 {expiry:%Y-%m-%d %H:%M}。")
    return info["CFBundleIdentifier"], info["CFBundleShortVersionString"]


def ready(device_id):
    details = device(device_id, "info", "details", timeout=5)
    if details["connectionProperties"].get("tunnelState") == "unavailable":
        return "请用数据线连接这台 iPhone，解锁并在提示时点“信任”。"
    lock = device(device_id, "info", "lockState", timeout=6)
    if lock.get("locked") or lock.get("isLocked") or lock.get("passcodeRequired"):
        return "请解锁 iPhone 并保持亮屏。"
    processes = device(device_id, "info", "processes", "--search", "ClassroomASR")
    if "ClassroomASR" in json.dumps(processes.get("runningProcesses", processes)):
        return "课堂转录还在运行。请先保存录音，再从多任务界面退出旧 App。"
    return None


def install_build(device_id, app, bundle, version, build=None):
    print("正在安装，请保持手机解锁并连接。")
    device(device_id, "install", "app", str(app), timeout=120)
    result = device(device_id, "info", "apps", "--bundle-id", bundle)
    if not any(a.get("bundleIdentifier") == bundle and a.get("version") == version
               and (build is None or a.get("bundleVersion") == build)
               for a in result.get("apps", [])):
        raise SystemExit("未能确认目标版本。请解锁 iPhone 后检查安装结果。")


def install(device_id, app, bundle, version):
    domain = ("--domain-type", "appDataContainer", "--domain-identifier", bundle)

    def has_transfer():
        result = device(device_id, "info", "files", *domain, "--subdirectory", "Library", "--no-recurse")
        if not result:
            raise RuntimeError("检查配对文件")
        return "ClassroomASR-pairing.json" in json.dumps(result)

    install_build(device_id, app, bundle, version)
    print("已确认版本。正在导入此 Mac 的配对信息。")
    device(device_id, "copy", "to", *domain, "--source", str(PROFILE), "--destination", TRANSFER, timeout=30)
    if not has_transfer():
        raise SystemExit("App 已安装，未确认配对文件送达。")
    device(device_id, "process", "launch", bundle, timeout=30)
    # Only a successful Keychain write removes the one-time file. Inspect
    # names in Library, never download the user's preferences or recordings.
    for _ in range(12):
        time.sleep(1)
        if not has_transfer():
            print("安装和配对完成。请在手机上点“开始转录”。")
            return
    raise SystemExit("App 已安装，尚未确认配对。请解锁手机并重新打开 App。")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--device", required=True, help="已配对的 iPhone UDID")
    parser.add_argument("--app", required=True, type=Path)
    parser.add_argument("--wait", type=int, default=0, help="等待设备上线的秒数")
    args = parser.parse_args()
    os.umask(0o077)
    bundle, version = check_build(args.app, args.device)
    end = time.monotonic() + args.wait
    if args.wait > 0:
        print(f"仅等待指定手机，最多 {args.wait // 60} 分钟。按 Control+C 可取消。")
    previous = None
    while True:
        try:
            status = ready(args.device)
        except (RuntimeError, ValueError, subprocess.TimeoutExpired):
            status = "正在等待设备可用，请保持 iPhone 连接并解锁。"
        if status is None:
            break
        if status != previous:
            print(status)
            previous = status
        if time.monotonic() >= end:
            raise SystemExit("手机尚未就绪，未安装。连接后可重新运行。")
        time.sleep(5)
    try:
        install(args.device, args.app, bundle, version)
    except (RuntimeError, ValueError, subprocess.TimeoutExpired) as exc:
        step = str(exc) if isinstance(exc, RuntimeError) else "设备通信"
        raise SystemExit(f"未能确认安装和配对完成（{step}）。请检查手机的解锁和信任提示后重试。") from None


if __name__ == "__main__":
    main()
