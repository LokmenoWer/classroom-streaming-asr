# Classroom Streaming ASR

中文课堂实时语音转录系统。Android App 采集麦克风音频，电脑在本地完成识别，不依赖云端 ASR API。

- **Paraformer Streaming**：CPU 上生成约 480ms 延迟的快速草稿。
- **Qwen3-ASR** 结合上下文校正短句并补充标点。默认用 NVIDIA GPU 运行 1.7B，也可在[无 GPU 的 Windows 和 Linux 服务器](#无-gpu-的-windows-和-linux-服务器)上运行 0.6B 或 1.7B。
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
    ├─ Paraformer Streaming → 快速草稿
    ├─ Qwen3-ASR          → 短句上下文校正
    └─ recordings/        → WAV + 人工修改后的 TXT
```

Qwen 的强制对齐模型不是必需的：它用于生成时间戳，不负责纠正识别错误。本项目使用 Qwen 重新识别短句来提高准确率。

## 环境要求

### 电脑

- Windows 10 / 11 或 Linux x86-64
- Python 3.11
- 默认 CUDA 方案建议使用至少 8GB 显存的 NVIDIA 显卡（已在 Windows 11、RTX 4060 Laptop 8GB 验证）。纯 CPU 方案无需显卡。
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

在项目根目录选择一套安装步骤。Windows 命令使用 CMD。

### 无 GPU 的 Windows 和 Linux 服务器

建议先试 **speech.cpp 0.6B Q8_0**。校正模型约 0.84 GB，Windows 和 Linux 都有预编译程序。Linux 上已有官方 BF16 权重的用户也可选 antirez。两种方案都用 CPU 版 PyTorch 运行 Paraformer 流式草稿，手机端无需改动。可参考[纯 CPU 校正耗时和内存占用](BENCHMARKS.md)。

**Windows x64**

```bat
python -m venv .venv
.venv\Scripts\python.exe -m pip install -r server\requirements-cpu.txt
.venv\Scripts\python.exe scripts\prepare_cpu.py
```

[speech.cpp 0.20.3 的 Windows 发行包](https://github.com/nyosegawa/speech.cpp/blob/v0.20.3/docs/install.md#requirements)名称含 `vulkan`，没有 Vulkan 驱动也能使用 CPU。脚本校验发行包的 SHA-256 并解压到 `tools\speech`。迁移时请连同配套的 `ggml*.dll` 复制整个目录。

**Linux x86-64**

```bash
python3.11 -m venv .venv
.venv/bin/python -m pip install -r server/requirements-cpu.txt
.venv/bin/python scripts/prepare_cpu.py
```

speech.cpp 的 Linux CPU 发行包需要 AVX2、FMA、F16C 和 glibc 2.34 或更高版本。若选 [antirez/qwen-asr](https://github.com/antirez/qwen-asr/tree/924694251d9e0f18e5d86bbd06aa3ab5f870002d)，在 Debian / Ubuntu 上先安装 `git build-essential libopenblas-dev`，然后用以下命令替换上面的第三条命令。

```bash
.venv/bin/python scripts/prepare_cpu.py --backend antirez
```

首次准备 antirez 时，脚本从固定提交编译 `tools/qwen_asr_worker`，再从 ModelScope 下载官方 0.6B 权重到 `server/models/Qwen3-ASR-0.6B`。编译会使用本机 CPU 指令集。迁移到其他型号的服务器时，请在目标机运行 `bash scripts/build_qwen_worker.sh` 重新编译。

**已有模型或离线部署**

- speech.cpp 默认调用 `speech pull qwen3-asr-0.6b`，通过系统的 `curl` 下载模型并校验。也可以手动下载[适用于 speech.cpp 的 GGUF 文件](https://huggingface.co/sakasegawa/Qwen3-ASR-0.6B-GGUF)。例如在 Windows 上复用已有程序和权重，可运行以下命令。

  ```bat
  .venv\Scripts\python.exe scripts\prepare_cpu.py --worker tools\speech\speech.exe --model server\models\Qwen3-ASR-0.6B-Q8_0.gguf
  ```

- antirez 的 `--model` 指向含 `vocab.json`、`merges.txt` 和原版 BF16 safetensors 的 0.6B 或 1.7B 目录。`--worker` 指向本项目编译的 `qwen_asr_worker`。如有包含指定提交的本地仓库，可用 `bash scripts/build_qwen_worker.sh /path/to/qwen-asr` 离线编译。
- 断网前还需按第 3 节准备 Paraformer。迁移程序或模型后，请按新位置更新配置中的路径。

**配置与启动**

准备脚本会试加载校正模型。首次安装会生成 `config.json` 和随机令牌。若配置已存在，脚本会保留原文件，请将它打印的字段合并到原配置。可以跳过下方 CUDA 依赖和第 3 节的 Qwen 模型下载，按第 4 节设置手机地址，再按第 5 节启动服务。

### 默认方案（Windows、NVIDIA GPU）

在项目根目录执行：

```bat
python -m venv .venv
.venv\Scripts\python.exe -m pip install --upgrade pip
.venv\Scripts\python.exe -m pip install torch==2.6.0 --index-url https://download.pytorch.org/whl/cu124
.venv\Scripts\python.exe -m pip install -r server\requirements.txt
```

如果需要使用其他 CUDA 版本，请根据 [PyTorch 官方说明](https://pytorch.org/get-started/locally/) 调整第一条 PyTorch 安装命令。

## 3. 下载模型

### Qwen3-ASR-1.7B（默认 PyTorch 方案）

```bat
.venv\Scripts\modelscope.exe download --model Qwen/Qwen3-ASR-1.7B --local_dir server\models\Qwen3-ASR-1.7B
```

### Paraformer Streaming

首次启动服务时自动下载，也可以手动下载：

```bat
.venv\Scripts\modelscope.exe download --model iic/speech_paraformer-large_asr_nat-zh-cn-16k-common-vocab8404-online --local_dir server\models\paraformer-online
```

Linux 上可用 `.venv/bin/modelscope` 替换上面的 `.venv\Scripts\modelscope.exe`，并将下载目录改为 `server/models/paraformer-online`。手动下载后，需要把 `config.json` 中的 `model` 改为对应本地路径。

## 4. 创建全局配置

如果已经运行 `prepare_cpu.py`，请直接编辑 `config.json`，保留校正设置和随机令牌。仅当尚无配置文件时，才复制示例配置。

```bat
if not exist config.json copy config.example.json config.json
```

编辑根目录的 `config.json`，将 `serverUrl` 改为手机可访问的地址。以下示例只列出部分字段，保留文件中的其他设置。

```json
{
  "host": "0.0.0.0",
  "port": 14514,
  "serverUrl": "ws://192.168.1.100:14514/ws",
  "token": "请替换为自己的随机令牌"
}
```

主要字段：

| 字段 | 作用 |
| --- | --- |
| `host` | 服务监听地址，端口映射时通常为 `0.0.0.0` |
| `port` | 电脑端 WebSocket 端口 |
| `serverUrl` | **手机访问电脑**的地址，必须包含 `/ws` |
| `token` | App 与服务端共用的访问令牌 |
| `streaming_device` | 快速草稿设备，默认 `cpu`，为 Qwen 保留显存 |
| `draft_threads` | Paraformer 草稿线程数，默认 4，CPU 准备脚本设为 1 |
| `qwen_backend` | 默认 `pytorch`，纯 CPU 部署可选 `speech.cpp` 或 `antirez` |
| `qwen_model` | PyTorch 和 antirez 使用本地模型目录，speech.cpp 使用单个 GGUF 文件。路径可相对项目根目录 |
| `qwen_worker` | speech.cpp 或 antirez 的本地可执行程序路径，可相对项目根目录 |
| `qwen_device` | PyTorch 默认优先使用 CUDA，speech.cpp 默认使用 `cpu`，antirez 固定使用 CPU |
| `qwen_threads` | speech.cpp 和 antirez 的推理线程数，整数 1–16。准备脚本最多分配 4 个线程，尽量为草稿留一个逻辑核 |
| `qwen_timeout_seconds` | 两种原生后端的启动握手和每次校正分别限时，默认各 60 秒 |
| `speech_cpp_speculative` | 默认 `true`。仅 speech.cpp 将草稿作为独立的 `draft` 参数交给模型核对，设为 `false` 可关闭 |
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

Linux 上从项目根目录启动。

```bash
.venv/bin/python -u server/asr_server.py
```

首次加载模型需要一些时间。看到服务监听提示后，检查：

```text
http://127.0.0.1:14514/health
```

检查 `corrector_backend` 是否为所选的 `speech.cpp`、`antirez` 或 `pytorch`，并核对 `draft` 和 `corrector` 中的模型及设备。默认 CUDA 方案返回的主要字段如下。

```json
{
  "status": "ok",
  "draft": "Paraformer 480ms CPU",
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

如果准备使用原生 CPU 后端，请检查是否已将准备脚本打印的字段合并到 `config.json`。这两种后端不需要安装 CUDA。

使用默认 GPU 方案时，请确认安装的是 CUDA 版 PyTorch，并运行以下检查。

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

连续讲话时默认每 12 秒提交一段音频等待校正。若环境噪声较大，服务可能把静音判断为讲话，可适当调高 `silence_threshold` 后重试。

使用 speech.cpp 或 antirez 时，每个服务进程常驻一个校正模型，多路会话排队推理。运行中校正超时或子进程异常时，服务保留该段草稿，下次校正重新加载。可先在目标机[测量单段推理耗时](BENCHMARKS.md#在目标服务器复测)，再按实际 CPU 配额调整 `qwen_threads`，观察草稿是否仍能及时更新。

### 修改配置后哪端需要重启

- 修改模型、切句或服务端口：重启 Python 服务。
- 修改服务端 `token`：重启 Python 服务，并在 App 齿轮设置中同步修改。
- 修改 App 的 `serverUrl` 或 `token`：在齿轮设置中修改，下次开始转录时生效，无需重新构建。
- 修改 `context`：重启 Python 服务即可。

## 项目结构

```text
.
├── android/                 # 原生 Android App 与 Gradle Wrapper
├── scripts/                 # 纯 CPU 后端准备、编译和测速
├── server/
│   ├── asr_server.py        # WebSocket、双模型识别、暂停/继续/保存
│   ├── native_corrector.py  # speech.cpp 和 antirez 进程管理
│   ├── requirements.txt     # 默认 PyTorch 校正依赖
│   ├── requirements-cpu.txt # 纯 CPU 部署依赖
│   ├── models/              # 本地模型，不提交
│   └── recordings/          # WAV/TXT，不提交
├── config.example.json      # 公共配置模板
├── config.json              # 你的真实配置，不提交
├── 启动服务.bat             # Windows 启动脚本
└── LICENSE
```

## 验证情况

默认 CUDA 方案已在以下环境完成真实音频链路测试：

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

FunASR、Qwen、PyTorch、antirez/qwen-asr、speech.cpp、Android 依赖及各模型权重分别遵循其原有许可。再分发模型或用于商业场景前，请查阅对应项目与模型页面的许可条款。
