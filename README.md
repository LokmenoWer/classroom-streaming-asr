# Classroom Streaming ASR

中文课堂实时语音转录系统。Android App 采集麦克风音频，电脑在本地完成识别，不依赖云端 ASR API。

- **[Sherpa-ONNX 轻量模式](#sherpa-onnx-轻量模式)** 可在没有显卡的服务器上单模型转写，提供中文和中英双语预设。见 [2 核 2 GB 实测](docs/sherpa-onnx.md)。
- **Paraformer Streaming**：CPU 上生成约 480ms 延迟的快速草稿。
- **Qwen3-ASR-1.7B**：使用 NVIDIA GPU 结合上下文校正短句并补充标点。
- **边转录边编辑**：已校正文字可随时修改，后续识别不会覆盖人工修改。
- **暂停、继续、保存**：暂停后修改全文，继续时追加到同一个 WAV，保存时写回最终 TXT。
- **阅读友好**：输入、移动光标或滚动阅读后，空闲 5 秒才自动回到最新行。
- **本地留存**：每次会话保存 16kHz 单声道 PCM16 WAV 和 UTF-8 TXT。

## 直接安装 APK

可以从 [GitHub Releases](https://github.com/SoulGateKey/classroom-streaming-asr/releases/latest) 下载公开发布的 APK。

发布包使用占位配置，不包含任何私人服务器地址或令牌。首次打开会弹出服务器设置，也可以在主界面右上角点击齿轮，随时修改：

- `serverUrl`：例如 `ws://192.168.1.100:14514/ws`
- `token`：与电脑根目录 `config.json` 中的令牌一致

设置保存在手机本地，修改后无需重新编译 APK。

## 工作原理

```text
Android 麦克风
    │ 16kHz / 单声道 / PCM16 / WebSocket
    ▼
电脑 WebSocket 服务
    ├─ Paraformer 或 Sherpa-ONNX → 流式草稿
    ├─ Qwen3-ASR-1.7B（可选）   → 短句上下文校正
    └─ recordings/        → WAV + 人工修改后的 TXT
```

Qwen 的强制对齐模型不是必需的：它用于生成时间戳，不负责纠正识别错误。本项目使用 Qwen 重新识别短句来提高准确率。

## 环境要求

### 电脑（默认双模型方案）

- Windows 10 / 11（已在 Windows 11 验证）
- Python 3.11
- NVIDIA 显卡，建议至少 8GB 显存（已在 RTX 4060 Laptop 8GB 验证）
- 建议 16GB 内存，启动模型前保留约 5GB 可用内存
- 约 10GB 可用磁盘空间，用于 Python 环境和模型

### Android 构建

- JDK 17
- Android SDK Platform 34
- Android Build Tools 34.0.0
- 项目附带 Gradle Wrapper，不需要单独安装 Gradle

### 手机

- Android 8.0（API 26）或更高版本
- 麦克风权限
- 通知权限（Android 13 及以上，用于前台录音通知）

## 1. 下载源码

```bat
git clone https://github.com/SoulGateKey/classroom-streaming-asr.git
cd classroom-streaming-asr
```

## 2. 创建 Python 环境并安装依赖

### Sherpa-ONNX 轻量模式

若只需实时转写，可在独立 Python 3.11 或 3.12 环境安装轻量依赖。以下命令会准备一个流式模型，关闭 Qwen 二次校正。不需要 PyTorch、FunASR 或 CUDA。手机端仍可暂停、编辑、续录、保存 WAV 和 TXT。单模型不会自动补标点，同音字和术语请对照录音核实。

**Linux**

```bash
python3 -m venv .venv
.venv/bin/python -m pip install -r server/requirements-sherpa.txt
.venv/bin/python scripts/prepare_sherpa.py --preset zh-en
.venv/bin/python -u server/asr_server.py
```

**Windows CMD**

```bat
python -m venv .venv
.venv\Scripts\python.exe -m pip install -r server\requirements-sherpa.txt
.venv\Scripts\python.exe scripts\prepare_sherpa.py --preset zh-en
.venv\Scripts\python.exe -u server\asr_server.py
```

`zh-en` 支持中英双语，模型约 199 MB。更在意内存时，可将参数换成 `--preset zh`，使用约 25 MB 的中文 14M 模型。准备脚本校验固定版本的模型文件并试加载。首次运行会生成随机令牌，服务仅监听 `127.0.0.1`。如果已有 `config.json`，脚本会打印需合并的字段并保留原文件。

跳过下方 CUDA 安装和第 3 节。手机在可信局域网中连接时，按第 4 节设置 `host` 和 `serverUrl` 后重启服务。外网使用 WSS 反向代理或受保护的隧道。访问 `/health` 可检查 `streaming_backend` 和 `corrector_backend` 是否为 `sherpa-onnx` 和 `none`。详见[离线模型、硬件实测和复测步骤](docs/sherpa-onnx.md)。

### 默认 Paraformer 与 Qwen 方案

在项目根目录执行：

```bat
python -m venv .venv
.venv\Scripts\python.exe -m pip install --upgrade pip
.venv\Scripts\python.exe -m pip install torch==2.6.0 --index-url https://download.pytorch.org/whl/cu124
.venv\Scripts\python.exe -m pip install -r server\requirements.txt
```

如果需要使用其他 CUDA 版本，请根据 [PyTorch 官方说明](https://pytorch.org/get-started/locally/) 调整第一条 PyTorch 安装命令。

## 3. 下载模型

### Qwen3-ASR-1.7B

```bat
.venv\Scripts\modelscope.exe download --model Qwen/Qwen3-ASR-1.7B --local_dir server\models\Qwen3-ASR-1.7B
```

### Paraformer Streaming

首次启动服务时自动下载，也可以手动下载：

```bat
.venv\Scripts\modelscope.exe download --model iic/speech_paraformer-large_asr_nat-zh-cn-16k-common-vocab8404-online --local_dir server\models\paraformer-online
```

手动下载后，需要把 `config.json` 中的 `model` 改为对应本地路径。

## 4. 创建全局配置

已有配置请直接编辑并保留生成的模型字段和令牌。首次手动创建配置时执行以下命令。

```bat
if not exist config.json copy config.example.json config.json
```

编辑根目录的 `config.json`，以下是默认双模型方案的部分字段。

```json
{
  "host": "0.0.0.0",
  "port": 14514,
  "serverUrl": "ws://192.168.1.100:14514/ws",
  "token": "请替换为自己的随机令牌",
  "qwen_model": "server/models/Qwen3-ASR-1.7B"
}
```

主要字段：

| 字段 | 作用 |
| --- | --- |
| `host` | 服务监听地址，端口映射时通常为 `0.0.0.0` |
| `port` | 电脑端 WebSocket 端口 |
| `serverUrl` | **手机访问电脑**的地址，必须包含 `/ws` |
| `token` | App 与服务端共用的访问令牌 |
| `streaming_backend` | 默认 `funasr`，也支持 `sherpa-onnx` |
| `model` | FunASR 模型名称或本地目录。Sherpa-ONNX 使用本地模型目录 |
| `qwen_backend` | 默认 `pytorch`。设为 `none` 可直接采用流式模型的分段结果 |
| `streaming_device` | 快速草稿设备，默认 `cpu`，为 Qwen 保留显存 |
| `qwen_model` | Qwen 本地模型目录，支持相对项目根目录的路径 |
| `context` | 课堂领域和术语提示，可按课程修改 |
| `min_segment_seconds` | 静音触发校正的最短分段 |
| `max_segment_seconds` | 连续讲话时的最长校正分段 |
| `silence_seconds` | 触发校正的静音时长 |
| `silence_threshold` | 静音 RMS 阈值，教室噪声大时可适当调整 |

可以用下面的命令生成随机令牌：

```bat
python -c "import secrets; print(secrets.token_urlsafe(32))"
```

`config.json` 同时供电脑服务和 Android 构建使用，**只需配置一次**。该文件已被 `.gitignore` 忽略，不要提交真实地址或令牌。

## 5. 启动电脑服务

Windows 双击：

```text
启动服务.bat
```

或者手动执行：

```bat
set PYTHONUTF8=1
.venv\Scripts\python.exe -u server\asr_server.py
```

首次加载模型需要一些时间。看到服务监听提示后，检查：

```text
http://127.0.0.1:14514/health
```

默认双模型方案的结果示例：

```json
{
  "status": "ok",
  "draft": "Paraformer 480ms CPU",
  "streaming_backend": "funasr",
  "corrector_backend": "pytorch",
  "corrector": "Qwen3-ASR-1.7B cuda:0"
}
```

## 6. 配置 Android SDK 并编译 APK

复制 Android 本机配置：

```bat
copy android\local.properties.example android\local.properties
```

编辑 `android/local.properties`，设置你的 Android SDK 路径：

```properties
sdk.dir=C:\\Users\\你的用户名\\AppData\\Local\\Android\\Sdk
```

`serverUrl` 和 `token` **不在这里配置**，构建脚本会自动读取根目录的 `config.json`。

编译：

```bat
cd android
gradlew.bat assembleDebug
```

APK 输出位置：

```text
android/app/build/outputs/apk/debug/app-debug.apk
```

将 APK 传到手机安装，并允许安装未知来源应用。Debug APK 使用本机调试证书签名，适合自己测试；正式分发请自行配置 Release 签名。

也可以自行构建不含私人配置的公开版本：

```bat
gradlew.bat assembleRelease -PASR_CONFIG_FILE=..\config.example.json
```

公开 APK 会在首次启动时要求填写服务器设置。正式发布包可以从 GitHub Releases 下载，源码仓库不包含 APK 文件。

## 7. 让手机连接电脑

### 同一局域网

1. 在电脑执行 `ipconfig`，找到局域网 IPv4 地址。
2. 将 `config.json` 的 `serverUrl` 设置为：
   ```text
   ws://电脑局域网IP:14514/ws
   ```
3. 在 App 右上角齿轮中填入相同地址，无需重新编译。
4. 确保 Windows 防火墙允许 Python 或 TCP 14514 入站。

不要使用 `127.0.0.1` 作为手机访问地址，除非是在本机模拟器或明确配置了端口转发。

### 公网或内网穿透

将公网 TCP 端口映射到电脑的 `14514`，然后把 `serverUrl` 设置为对应的公网地址。

默认使用 `ws://`，音频和文字未加密。公网部署建议：

- 使用 ZeroTier、Tailscale 等虚拟局域网；或
- 使用带有效证书的反向代理，将地址改成 `wss://`。

不要在公开渠道泄露 `config.json` 或访问令牌。

## 使用方法

1. 首次打开时填写服务器地址和令牌；以后可点击右上角齿轮修改。
2. 点击“开始使用麦克风转录”，允许麦克风和通知权限。
3. 快速草稿会持续显示，Qwen 校正后自动替换对应片段。
4. 已校正的前文可直接修改；实时尾部在校正后开放编辑。
5. 点击“暂停”等待当前片段完成，可以编辑全文。
6. 选择“继续转录”追加内容，或点击“保存”写入最终版本。
7. 结果位于 `server/recordings/`：
   - `.wav`：原始课堂录音，不包含暂停期间的空白。
   - `.txt`：包含人工修改的最终文字。

## 常见问题

### 模型加载时崩溃或内存不足

关闭浏览器和其他占用内存的应用，确保启动前约有 5GB 可用内存。服务先加载 Qwen，再加载 Paraformer，以降低加载峰值。

### CUDA 不可用

确认安装的是 CUDA 版 PyTorch，并检查：

```bat
.venv\Scripts\python.exe -c "import torch; print(torch.__version__, torch.cuda.is_available())"
```

### App 提示访问令牌错误

确认 App 齿轮设置中的 `token` 与电脑根目录 `config.json` 一致。可以直接在 App 中修改，无需重新构建。

### 手机无法连接

依次检查：

- 电脑健康检查是否可以打开。
- `serverUrl` 是否为手机可访问的地址，而不是 `127.0.0.1`。
- 端口映射和 Windows 防火墙。
- 地址是否以 `/ws` 结尾。
- 公网使用 `wss://` 时，代理是否支持 WebSocket 升级。

### 识别一直出草稿但长时间不校正

连续讲话时最长约 12 秒校正一次。如果环境噪声较大，`silence_threshold` 可能把静音判断为讲话，可适当调整阈值或增大 `max_segment_seconds` 附近的参数进行测试。

### 修改配置后哪端需要重启

- 修改模型、切句或服务端口：重启 Python 服务。
- 修改服务端 `token`：重启 Python 服务，并在 App 齿轮设置中同步修改。
- 修改 App 的 `serverUrl` 或 `token`：在齿轮设置中修改，下次开始转录时生效，无需重新构建。
- 修改 `context`：重启 Python 服务即可。

## 项目结构

```text
.
├── android/                 # 原生 Android App 与 Gradle Wrapper
├── server/
│   ├── asr_server.py        # WebSocket、双模型识别、暂停/继续/保存
│   ├── requirements.txt     # Python 依赖
│   ├── models/              # 本地模型，不提交
│   └── recordings/          # WAV/TXT，不提交
├── config.example.json      # 公共配置模板
├── config.json              # 你的真实配置，不提交
├── 启动服务.bat             # Windows 启动脚本
└── LICENSE
```

## 验证情况

已在以下环境完成真实音频链路测试：

- RTX 4060 Laptop 8GB、16GB 内存、Windows 11
- 中文课堂录音的流式草稿、Qwen 校正、暂停/继续和编辑保存
- 连续校正过程中保留人工修改
- Android 编译、Lint、APK 签名及版本检查

不同手机输入法、教室噪声和远距离麦克风的识别效果可能不同。

## Roadmap / TODO

1. 允许 App 使用第三方云端语音识别模型，例如 Qwen Streaming ASR 或 Whisper。
2. 新增电脑端 GUI，用于查看、修改和回听录音与文本。

## 开源许可

项目源码使用 [MIT License](LICENSE)。

Sherpa-ONNX、FunASR、Qwen、PyTorch、Android 依赖及各模型权重分别遵循其原有许可。再分发模型或用于商业场景前，请查阅对应项目与模型页面的许可条款。
