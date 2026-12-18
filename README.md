# Classroom Streaming ASR

中文课堂实时语音转录系统。Android / iOS App 采集麦克风音频，Windows / macOS 电脑在本地完成识别，不依赖云端 ASR API。

- **Paraformer Streaming**：默认每积累 300ms 音频生成一次草稿，实际出字还取决于语音内容和推理耗时。
- **Qwen3-ASR-1.7B**：使用 NVIDIA GPU 或 Apple Silicon Metal，结合较长的语音上下文校正草稿并补充标点。
- **中英文与数字**：Qwen 按音频片段自动识别语言。校正后，常见日期、页码、小数、百分比和逐位读出的编号会转为阿拉伯数字，例如 `第42页`、`3.14%`、`0123`。快速草稿仍以中文为主，手动编辑的文字不会再次转换。
- **边转录边编辑**：已校正文字可随时修改，后续识别不会覆盖人工修改。
- **暂停、继续、保存**：暂停后修改全文，继续时追加到同一个 WAV，保存时写回最终 TXT。
- **阅读友好**：iOS 上回看前文时停止跟随，点击“回到最新”恢复。Android 在交互结束 5 秒后自动跟随。
- **本地留存**：每次会话保存 16kHz 单声道 PCM16 WAV 和 UTF-8 TXT。

新版 iOS 在 WebSocket 的 `start` 消息中发送 `compact_text: true`。服务端只在 `paused` 和 `done` 返回全文。实时 `text` 消息中，客户端追加 `corrected` 阶段的 `text`，并用 `pending_text` 和 `draft_text` 替换未定稿部分。旧客户端未声明此选项时仍会收到全文。音频继续使用无损 PCM16。

## 直接安装 Android APK

可以从 [GitHub Releases](https://github.com/SoulGateKey/classroom-streaming-asr/releases/latest) 下载公开发布的 APK。

发布包使用占位配置，不包含任何私人服务器地址或令牌。首次打开会弹出服务器设置，也可以在主界面右上角点击齿轮，随时修改：

- `serverUrl`：例如 `ws://192.168.1.100:14514/ws`
- `token`：与电脑根目录 `config.json` 中的令牌一致

设置保存在手机本地，修改后无需重新编译 APK。

## 工作原理

```text
Android / iOS 麦克风
    │ 16kHz / 单声道 / PCM16 / WebSocket
    ▼
Windows / macOS WebSocket 服务
    ├─ Paraformer Streaming → 快速草稿
    ├─ Qwen3-ASR-1.7B     → 连续语音校正
    └─ recordings/        → WAV + 人工修改后的 TXT
```

Qwen 的强制对齐模型不是必需的：它用于生成时间戳，不负责纠正识别错误。本项目使用 Qwen 重新识别短句来提高准确率。

## 环境要求

### 服务端电脑

- Windows 10 / 11，或 macOS 14 及更高版本。
- Windows 使用 Python 3.11；macOS 安装脚本支持 Python 3.11 / 3.12。
- Windows 推荐 NVIDIA 显卡，建议至少 8GB 显存（已在 RTX 4060 Laptop 8GB 验证）。
- Apple Silicon Mac 默认通过 MLX / Metal 运行 Qwen；Intel Mac 使用 PyTorch CPU。
- 建议 16GB 内存或统一内存，启动模型前保留约 5GB 可用内存。
- 约 10GB 可用磁盘空间，用于 Python 环境和模型。

### Android 构建

- JDK 17
- Android SDK Platform 34
- Android Build Tools 34.0.0
- 项目附带 Gradle Wrapper，不需要单独安装 Gradle

### iOS 构建

- Xcode 16 或更高版本。
- iOS 16 或更高版本的 iPhone / iPad；模拟器仅用于界面与协议测试，麦克风链路需使用真机。
- 真机安装需要 Apple Developer 签名；个人免费开发者账号可用于本机调试。

### 手机

- Android 8.0（API 26）或更高版本，或 iOS 16 及更高版本。
- 麦克风权限；iOS 还需要允许本地网络访问。
- Android 13 及以上需要通知权限，用于前台录音通知。

## 1. 下载源码

```bash
git clone https://github.com/SoulGateKey/classroom-streaming-asr.git
cd classroom-streaming-asr
```

## 2. 创建 Python 环境并安装依赖

### Windows

在项目根目录执行：

```bash
python -m venv .venv
.venv/Scripts/python -m pip install --upgrade pip
.venv/Scripts/python -m pip install torch==2.6.0 --index-url https://download.pytorch.org/whl/cu124
.venv/Scripts/python -m pip install -r server/requirements.txt
```

如果需要使用其他 CUDA 版本，请根据 [PyTorch 官方说明](https://pytorch.org/get-started/locally/) 调整第一条 PyTorch 安装命令。

### macOS

安装 Python 3.11 或 3.12 后，在项目根目录执行（本机已有 uv 时，脚本也会自动补齐 Python 3.11）：

```bash
bash scripts/setup_macos.sh
```

脚本会创建 `.venv`、安装 `server/requirements-macos.txt`，并在缺少配置时复制 `config.example.json`。也可以通过 `PYTHON_BIN=python3.12 bash scripts/setup_macos.sh` 指定解释器。

## 3. 下载模型

### Qwen3-ASR-1.7B（Windows / Intel Mac）

Windows 和 Intel Mac 使用官方 PyTorch 模型：

```bash
.venv/Scripts/modelscope download --model Qwen/Qwen3-ASR-1.7B --local_dir server/models/Qwen3-ASR-1.7B
```

Intel Mac 将命令中的 `.venv/Scripts/modelscope` 换成 `.venv/bin/modelscope`。

### Qwen3-ASR-1.7B MLX（Apple Silicon Mac）

`qwen_backend` 保持 `auto` 时，首次启动会自动从 Hugging Face 下载 `mlx-community/Qwen3-ASR-1.7B-bf16`。也可以预先下载到本地：

```bash
.venv/bin/hf download mlx-community/Qwen3-ASR-1.7B-bf16 --local-dir server/models/Qwen3-ASR-1.7B-MLX
```

使用预下载目录时，将 `config.json` 的 `mlx_model` 改为 `server/models/Qwen3-ASR-1.7B-MLX`。MLX 权重与上面的 PyTorch 权重目录不通用。

### Paraformer Streaming

首次启动服务时自动下载，也可以手动下载：

```bash
.venv/Scripts/modelscope download --model iic/speech_paraformer-large_asr_nat-zh-cn-16k-common-vocab8404-online --local_dir server/models/paraformer-online
```

手动下载后，需要把 `config.json` 中的 `model` 改为对应本地路径。macOS 手动下载时将命令中的 `.venv/Scripts/modelscope` 换成 `.venv/bin/modelscope`。

## 4. 创建全局配置

复制示例配置：

```bash
cp config.example.json config.json
```

Windows PowerShell 也可以使用：

```powershell
Copy-Item config.example.json config.json
```

编辑根目录的 `config.json`：

```json
{
  "host": "0.0.0.0",
  "port": 14514,
  "serverUrl": "ws://192.168.1.100:14514/ws",
  "token": "请替换为自己的随机令牌",
  "qwen_model": "server/models/Qwen3-ASR-1.7B",
  "qwen_backend": "auto",
  "mlx_model": "mlx-community/Qwen3-ASR-1.7B-bf16"
}
```

主要字段：

| 字段 | 作用 |
| --- | --- |
| `host` | 服务监听地址，端口映射时通常为 `0.0.0.0` |
| `port` | 电脑端 WebSocket 端口 |
| `serverUrl` | **手机访问电脑**的地址，必须包含 `/ws` |
| `token` | App 与服务端共用的访问令牌 |
| `streaming_device` | 快速草稿设备，默认 `cpu`，GPU 留给 Qwen |
| `draft_ms` | 草稿窗口，支持 300、360、480 毫秒，默认 300 |
| `draft_threads` | 可选推理线程数，Apple Silicon 默认 1，其他平台默认 4 |
| `qwen_model` | PyTorch 版 Qwen 本地模型目录，支持相对项目根目录的路径 |
| `qwen_backend` | 默认 `auto`：Apple Silicon 使用 `mlx`，其他平台使用 `pytorch` |
| `mlx_int8` | 默认 `true`，仅对 MLX 解码器的线性层做 8 位量化，并将 MLX 可复用缓存限制在 256 MiB。量化可能改变个别识别结果，设为 `false` 后重启可恢复原始精度和默认缓存策略。 |
| `mlx_model` | Apple Silicon 的 MLX 模型 ID 或本地目录 |
| `qwen_device` | 可选 PyTorch 设备覆盖，如 `cuda:0`、`mps`、`cpu` |
| `context` | 课堂领域和术语提示，可按课程修改 |
| `min_segment_seconds` | 静音触发校正的最短分段 |
| `max_segment_seconds` | 连续讲话时的最长校正分段 |
| `silence_seconds` | 最短分段处需要的静音时长，接近最长分段时逐渐缩短 |
| `silence_threshold` | 静音 RMS 阈值，教室噪声大时可适当调整 |

可以用下面的命令生成随机令牌：

```bash
python -c "import secrets; print(secrets.token_urlsafe(32))"
```

`config.json` 供电脑服务和 Android 构建使用。iOS 在首次启动时填写相同的 `serverUrl` 和 `token`，以后可直接在 App 齿轮设置中修改，无需重新编译。该文件已被 `.gitignore` 忽略，不要提交真实地址或令牌。

### 本机性能调优（Windows 和 macOS）

完成服务端依赖安装、创建配置并将两个模型缓存到本机后，断开手机，在 Windows 双击 `性能调优.bat`，在 Mac 双击 `性能调优.command`。窗口使用 Python 的 Tk，缺少时请安装带 Tcl/Tk 的 Python 并重新创建虚拟环境。建议先关闭占用显存的服务进程，尤其是 Windows 上的 CUDA 服务。

1. 默认选取最近的本地录音，也可以选择至少 7.2 秒的中文讲话 WAV。程序从前 45 秒选取较有声的一段，建议使用有停顿的真实课堂录音。
2. 点击「检测并应用」完成测速和配置写入，或点「仅检测」再决定是否应用。测速期间可取消。录音只在本地读取，不上传音频或转写文本。
3. 默认 CPU 草稿比较 1、2、4 线程及 300、360、480 毫秒窗口。保留当前识别模型和设备。程序通过首字估算、推理耗时的第 95 百分位和草稿与 Qwen 的文本一致度筛选组合，再根据校正耗时、录音音量和停顿估算分段参数。首字估算不含网络和手机显示时间，一致度不等于准确率。建议在真实教室复测。
4. 只改写上表中的草稿窗口、线程数和四项分段设置。旧值保存在本机 `.asr-tuning-backup.json`，点「恢复上次配置」可撤销最近一次调优。旧版服务首次升级需重启。新版服务在全部客户端断开后的下一次连接读取参数，改变线程数时会重新加载草稿模型。

## 5. 启动电脑服务

### Windows

双击 `启动服务.bat`，或者手动执行：

```bash
PYTHONUTF8=1 .venv/Scripts/python -u server/asr_server.py
```

### macOS

双击 `启动服务.command`，无需使用 `sudo`。首次启动且 `.venv` 不存在时，会自动执行依赖安装。也可以手动执行：

```bash
PYTHONUTF8=1 .venv/bin/python -u server/asr_server.py
```

Apple Silicon 首次加载 MLX 模型时需要下载权重。看到服务监听提示后，在浏览器检查：

```text
http://127.0.0.1:14514/health
```

正常结果示例（Apple Silicon）：

```json
{
  "status": "ok",
  "draft": "Paraformer 300ms cpu",
  "corrector": "Qwen3-ASR-1.7B mlx",
  "corrector_backend": "mlx"
}
```

Windows / Intel Mac 的 `corrector_backend` 为 `pytorch`，`corrector` 会显示实际设备，例如 `cuda:0`、`mps` 或 `cpu`。

## 6. 配置 Android SDK 并编译 APK

复制 Android 本机配置：

```bash
cp android/local.properties.example android/local.properties
```

编辑 `android/local.properties`，设置你的 Android SDK 路径：

```properties
sdk.dir=C:\\Users\\你的用户名\\AppData\\Local\\Android\\Sdk
```

`serverUrl` 和 `token` **不在这里配置**，构建脚本会自动读取根目录的 `config.json`。

编译：

```bash
cd android
./gradlew.bat assembleDebug
```

APK 输出位置：

```text
android/app/build/outputs/apk/debug/app-debug.apk
```

将 APK 传到手机安装，并允许安装未知来源应用。Debug APK 使用本机调试证书签名，适合自己测试；正式分发请自行配置 Release 签名。

也可以自行构建不含私人配置的公开版本：

```bash
./gradlew.bat assembleRelease -PASR_CONFIG_FILE=../config.example.json
```

公开 APK 会在首次启动时要求填写服务器设置。正式发布包可以从 GitHub Releases 下载，源码仓库不包含 APK 文件。

## 7. 编译并安装 iOS App

在 macOS 上打开工程：

```bash
open ios/ClassroomASR.xcodeproj
```

1. 选择 `ClassroomASR` Target，在 **Signing & Capabilities** 中选择开发团队；如 bundle identifier 冲突，修改为自己的唯一标识。
2. 选择真机或模拟器，使用 **Product → Run** 构建并启动。
3. 真机首次安装后，按系统提示信任开发者证书，并允许麦克风与本地网络权限。
4. 首次打开填写 `serverUrl` 和 `token`；之后点击右上角齿轮修改。

也可以验证模拟器构建：

```bash
cd ios
xcodebuild -project ClassroomASR.xcodeproj -scheme ClassroomASR -configuration Debug -destination 'generic/platform=iOS Simulator' CODE_SIGNING_ALLOWED=NO build
```

工程包含 `ClassroomASRTests`，可在 Xcode 中通过 **Product → Test** 运行。iOS App 使用原生 SwiftUI、AVAudioEngine 和 URLSessionWebSocketTask，不依赖第三方客户端库。

## 8. 让手机连接电脑

### 同一局域网

1. Windows 执行 `ipconfig`；macOS 执行 `ipconfig getifaddr en0`（有线或特殊网络可在“系统设置 → 网络”查看），找到局域网 IPv4 地址。
2. 将 `config.json` 的 `serverUrl` 设置为：
   ```text
   ws://电脑局域网IP:14514/ws
   ```
3. 在 Android / iOS App 右上角齿轮中填入相同地址，无需重新编译。
4. Windows 防火墙允许 Python 或 TCP 14514 入站；macOS 如启用防火墙，允许 Python 接受传入网络连接。
5. iPhone / iPad 弹出“本地网络”权限请求时选择允许。

不要使用 `127.0.0.1` 作为手机访问地址，除非是在本机模拟器或明确配置了端口转发。

### 公网或内网穿透

将公网 TCP 端口映射到电脑的 `14514`，然后把 `serverUrl` 设置为对应的公网地址。

默认使用 `ws://`，音频和文字未加密。公网部署建议：

- 使用 ZeroTier、Tailscale 等虚拟局域网；或
- 使用带有效证书的反向代理，将地址改成 `wss://`。

不要在公开渠道泄露 `config.json` 或访问令牌。

## 使用方法

1. 首次打开时填写服务器地址和令牌；以后可点击右上角齿轮修改。
2. iOS 点击“开始转录”，Android 点击“开始使用麦克风转录”，允许麦克风权限；Android 还需允许通知，iOS 还需允许本地网络访问。
3. 快速草稿会持续显示，Qwen 校正后自动替换对应片段。
4. iOS 点击“编辑已校正文字”，修改后点“完成”。录音会继续，新识别内容会追加到编辑段落后。Android 可直接修改已校正的前文。
5. 点击“暂停”等待当前片段完成，可以编辑全文。
6. 选择“继续转录”追加内容，或点击“保存并结束”（Android 为“保存”）写入最终版本。
7. 结果默认位于 `server/recordings/`。如果旧目录不可写，新录音会保存到 `server/recordings-local/`，实际路径见启动日志。
   - `.wav`：原始课堂录音，不包含暂停期间的空白。
   - `.txt`：包含人工修改的最终文字。

### iOS 锁屏录音与断线恢复

在前台点击“开始转录”，看到“正在转录”后再锁屏或切换应用。录音期间可与普通媒体播放共存。通话等系统中断可能暂停录音，中断结束后点击“继续转录”。暂停期间不录音，系统可以挂起 App，连接断开后可重新连接继续或保存。

- 录音中网络中断时，App 自动重连，内存最多暂存约 2 分钟未发送的 PCM。达到上限自动暂停，联网后点“继续转录”或“保存并结束”补发。强制退出、系统终止进程或选择“仅本机结束”会丢失未发送音频。需要保留文稿时请先分享。
- 服务器以连接为单位创建文件。重连后 WAV 分段保存，最后一次“保存并结束”成功后，最后一份 TXT 包含 App 中的全文。断线时可见的草稿会保留，可能未经校正。协议没有逐帧回执，断线交界处可能有少量遗漏或重复。
- 真机验证时，脱离 Xcode 调试器，分别锁屏和切换应用持续说话，检查服务器 WAV 的时长和内容。再短暂关闭网络并恢复，核对重连后的文稿和录音分段。最后在暂停状态锁屏，确认返回后能继续或保存。

## 常见问题

### 模型加载时崩溃或内存不足

关闭浏览器和其他占用内存的应用，确保启动前约有 5GB 可用内存。服务先加载 Qwen，再加载 Paraformer，以降低加载峰值。

### CUDA 不可用

确认安装的是 CUDA 版 PyTorch，并检查：

```bash
.venv/Scripts/python -c "import torch; print(torch.__version__, torch.cuda.is_available())"
```

### macOS 使用了哪个校正后端

打开 `/health`，检查 `corrector_backend`。Apple Silicon 的 `auto` 配置应显示 `mlx`，Intel Mac 显示 `pytorch`。也可以检查：

```bash
.venv/bin/python -c "import platform, torch; print(platform.machine()); print('MPS:', torch.backends.mps.is_available())"
```

MLX 模型下载失败时，可先执行第 3 节的手动下载命令，并把 `mlx_model` 指向本地目录。

### App 提示访问令牌错误

确认 App 齿轮设置中的 `token` 与电脑根目录 `config.json` 一致。可以直接在 App 中修改，无需重新构建。

### 手机无法连接

依次检查：

- 电脑健康检查是否可以打开。
- `serverUrl` 是否为手机可访问的地址，而不是 `127.0.0.1`。
- 端口映射和 Windows / macOS 防火墙。
- iOS“设置 → 隐私与安全性 → 本地网络”中是否允许课堂流式转录。
- 地址是否以 `/ws` 结尾。
- 公网使用 `wss://` 时，代理是否支持 WebSocket 升级。

### 识别一直出草稿但长时间不校正

快速草稿默认仍按 300 毫秒窗口识别。高精度校正默认积累 10 秒音频后开始寻找停顿，每 10 毫秒检测一次 RMS。起初需要连续 650 毫秒低于 0.006，之后逐渐放宽至约 130 毫秒。连续讲话没有合适停顿时，最迟在 20 秒切分。暂停或停止会立即提交尾段。定稿还需等待模型推理，短暂停顿期间可以继续看草稿。

升级时，已有的 `config.json` 会保留自定义设置。如仍使用旧版 1.5～5 秒分段，请将四项分段参数同步为 `config.example.json` 中的值并重启服务。轻声讲话频繁断句时可调低 `silence_threshold`。

### 修改配置后哪端需要重启

- 修改模型、切句或服务端口：重启 Python 服务。
- 修改服务端 `token`：重启 Python 服务，并在 App 齿轮设置中同步修改。
- 修改 App 的 `serverUrl` 或 `token`：在齿轮设置中修改，下次开始转录时生效，无需重新构建。
- 修改 `context`：重启 Python 服务即可。

## 项目结构

```text
.
├── android/                    # 原生 Android App 与 Gradle Wrapper
├── ios/
│   ├── ClassroomASR.xcodeproj/ # 可直接打开的 iOS 工程
│   ├── ClassroomASR/           # SwiftUI、音频采集、WebSocket、文本编辑
│   └── ClassroomASRTests/      # 文本缓冲区单元测试
├── scripts/
│   └── setup_macos.sh          # macOS Python 环境与依赖安装
├── server/
│   ├── asr_server.py           # WebSocket、双模型识别、暂停/继续/保存
│   ├── requirements.txt        # Windows / CUDA 依赖
│   ├── requirements-macos.txt  # macOS / MLX 或 PyTorch 依赖
│   ├── tests/                  # 平台选择与 MLX 协议测试
│   ├── models/                 # 本地模型，不提交
│   └── recordings/             # WAV/TXT，不提交
├── config.example.json         # 公共配置模板
├── config.json                 # 你的真实配置，不提交
├── 启动服务.bat                # Windows 启动脚本
├── 启动服务.command            # macOS 启动脚本
└── LICENSE
```

## 验证情况

已在以下环境完成真实音频链路测试：

- RTX 4060 Laptop 8GB、16GB 内存、Windows 11
- 中文课堂录音的流式草稿、Qwen 校正、暂停/继续和编辑保存
- 连续校正过程中保留人工修改
- Android 编译、Lint、APK 签名及版本检查

新增平台的工程验证：

- iOS App 与测试 Target 已通过 `generic/platform=iOS Simulator` 编译。
- 文本编辑、实时尾部保护、Emoji UTF-16 边界核心测试已通过。
- Apple Silicon macOS 的完整依赖安装、FunASR / PyTorch MPS / MLX 导入及后端测试已通过。
- iPhone 真机麦克风、完整 MLX 权重推理和跨设备音频链路需按上述步骤在部署环境验收。

不同手机输入法、教室噪声和远距离麦克风的识别效果可能不同。

## Roadmap / TODO

1. 允许 App 使用第三方云端语音识别模型，例如 Qwen Streaming ASR 或 Whisper。
2. 新增电脑端 GUI，用于查看、修改和回听录音与文本。

## 开源许可

项目源码使用 [MIT License](LICENSE)。

FunASR、Qwen、PyTorch、MLX、qwen3-asr-mlx、Android / iOS 依赖及各模型权重分别遵循其原有许可。再分发模型或用于商业场景前，请查阅对应项目与模型页面的许可条款。
