"""Build and update one existing wired development install without copying any credentials."""
from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
import plistlib
import re
import subprocess

if __package__:
    from . import install_paired_iphone as installer
else:
    import install_paired_iphone as installer

ROOT = Path(__file__).resolve().parents[1]
BUILD = ROOT / "ios/build/PhoneUpdate"


def wired_phone():
    response = subprocess.run(
        ["xcrun", "devicectl", "list", "devices", "--quiet", "--timeout", "10", "--json-output", "-"],
        capture_output=True, check=True, timeout=20,
    )
    phones = []
    for entry in json.loads(response.stdout)["result"]["devices"]:
        hw, link = entry.get("hardwareProperties", {}), entry.get("connectionProperties", {})
        if (hw.get("deviceType") == "iPhone" and hw.get("platform") == "iOS" and hw.get("udid")
                and link.get("transportType") == "wired" and link.get("pairingState") == "paired"):
            phones.append(hw["udid"])
    if len(phones) != 1:
        raise SystemExit("请只用数据线连接一台已信任的 iPhone，并保持解锁。")
    return phones[0]


def build_app(check_only):
    print("正在编译课堂转录，请保持手机连接。")
    command = ["xcodebuild", "-quiet", "-project", "ios/ClassroomASR.xcodeproj", "-scheme", "ClassroomASR",
               "-configuration", "Release", "-destination", "generic/platform=iOS", "-derivedDataPath", str(BUILD)]
    if not check_only:
        command.append("-allowProvisioningUpdates")
    result = subprocess.run([*command, "build"], cwd=ROOT, capture_output=True, timeout=900)
    if result.returncode:
        raise SystemExit("编译或签名失败。请用 Xcode 打开 ios/ClassroomASR.xcodeproj，检查账号和签名团队。")
    return BUILD / "Build/Products/Release-iphoneos/ClassroomASR.app"


def version_tuple(value):
    if not isinstance(value, str) or not re.fullmatch(r"[0-9]+(?:\.[0-9]+){0,2}", value):
        raise SystemExit("无法确认版本顺序，已停止更新。")
    return tuple((list(map(int, value.split("."))) + [0, 0])[:3])


def update(check_only=False):
    phone = wired_phone()
    if not check_only and (reason := installer.ready(phone)):
        raise SystemExit(reason)
    app = build_app(check_only)
    bundle, version = installer.check_build(app, phone, pairing=False)
    info = plistlib.loads((app / "Info.plist").read_bytes())
    build = str(info["CFBundleVersion"])
    apps = installer.device(phone, "info", "apps", "--bundle-id", bundle)["apps"]
    if len(apps) != 1 or apps[0].get("bundleIdentifier") != bundle or not apps[0].get("builtByDeveloper"):
        raise SystemExit("未在手机上找到同一开发版 App。首次安装请按 README 操作。")
    prior = apps[0]
    old = (version_tuple(prior.get("version")), version_tuple(prior.get("bundleVersion")))
    if old > (version_tuple(version), version_tuple(build)):
        raise SystemExit("手机上的版本较新，已停止更新。")
    print(f"手机当前为 {prior['version']}（{prior['bundleVersion']}），本次构建为 {version}（{build}）。")
    if check_only:
        print("仅检查完成，手机未作更改。")
        return
    if wired_phone() != phone:
        raise SystemExit("连接的手机已变更，未安装。")
    if reason := installer.ready(phone):
        raise SystemExit(reason)
    # In-place installation retains the existing app container and keychain.
    # A refresh never imports a new profile, exits an app or restarts the server.
    installer.install_build(phone, app, bundle, version, build)
    print("手机已原位更新。配对沿用原设置，签名到期时间以上方显示为准。")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check", action="store_true", help="检查有线设备、编译与签名，不安装")
    os.umask(0o077)
    try:
        update(parser.parse_args().check)
    except (OSError, subprocess.SubprocessError, ValueError, RuntimeError, KeyError):
        raise SystemExit("未能确认更新结果。请检查 Xcode、数据线和手机信任提示，再运行检查。") from None


if __name__ == "__main__":
    main()
