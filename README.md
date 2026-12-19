# Classroom Streaming ASR

中文课堂实时语音转录系统。Android 或 iOS App 采集麦克风音频，电脑在本地完成识别，不依赖云端 ASR API。

- **Paraformer Streaming**：默认每 300ms 音频更新一次草稿，出字时间还取决于语音和推理耗时。
- **Qwen3-ASR-1.7B**：在电脑上自动识别语种，校正草稿并补充标点。服务端只在日期、页码、编号等明确场景转换口述数字。例如“第四十二页讲一元二次方程”会写成“第42页讲一元二次方程”。
- **边转录边编辑**：已校正文字可随时修改，后续识别不会覆盖人工修改。
- **暂停、继续、保存**：暂停后修改全文，继续时追加到同一个 WAV，保存时写回最终 TXT。
- **阅读友好**：Android 在交互结束 5 秒后自动跟随。iOS 回看前文后可点“回到最新”。
- **本地留存**：每次会话保存 16kHz 单声道 PCM16 WAV 和 UTF-8 TXT。

## 直接安装 APK

可以从 [GitHub Releases](https://github.com/SoulGateKey/classroom-streaming-asr/releases/latest) 下载公开发布的 APK。

发布包使用占位配置，不包含任何私人服务器地址或令牌。首次打开会弹出服务器设置，也可以在主界面右上角点击齿轮，随时修改：

- `serverUrl`：例如 `ws://192.168.1.100:14514/ws`
- `token`：与电脑根目录 `config.json` 中的令牌一致

设置保存在手机本地，修改后无需重新编译 APK。

## 工作原理

```text
手机麦克风
    │ 16kHz / 单声道 / PCM16 / WebSocket
    ▼
电脑 WebSocket 服务
    ├─ Paraformer Streaming → 快速草稿
    ├─ Qwen3-ASR-1.7B     → 分段校正
    └─ recordings/        → WAV + 人工修改后的 TXT
```

Qwen 的强制对齐模型不是必需的：它用于生成时间戳，不负责纠正识别错误。本项目使用 Qwen 重新识别整段语音来提高准确率。

iOS 在 `start` 中声明 `compact_text: true` 后，实时消息只传校正增量和待定稿文字，暂停和结束时仍返回全文。旧客户端继续接收全文。

## 环境要求

### Windows 电脑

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

### Android 手机

- Android 8.0（API 26）或更高版本
- 麦克风权限
- 通知权限（Android 13 及以上，用于前台录音通知）

## 1. 下载源码

```bash
git clone https://github.com/SoulGateKey/classroom-streaming-asr.git
cd classroom-streaming-asr
```

## 2. 创建 Python 环境并安装依赖

**Intel Mac** 请先安装 Xcode 命令行工具（`xcode-select --install`）和 [Rust](https://rust-lang.org/tools/install/)。`text2num` 在这类设备上需要从源码编译。

已有 `.venv` 的用户升级后需补装 `cn2an` 和 `text2num`。在项目根目录运行对应命令即可。

- macOS 用 `.venv/bin/python -m pip install -r server/requirements-macos.txt`
- Windows 用 `.venv/Scripts/python -m pip install -r server/requirements.txt`

**macOS 14+** 安装 Python 3.11 或 3.12 后执行 `bash scripts/setup_macos.sh`，也可直接双击 `启动服务.command` 自动安装。安装脚本会在缺少配置时生成带随机令牌的 `config.json`。按第 4 节编辑已有文件即可。

- Apple Silicon 默认用 MLX，首次启动下载 `mlx-community/Qwen3-ASR-1.7B-bf16`，可跳到第 4 节。可选的 `mlx_model` 支持本地目录。默认将解码器线性层量化为 8 位，限制缓存为 256 MiB，设置 `mlx_int8` 为 `false` 可关闭两项优化。
- Intel Mac 使用 PyTorch，请按第 3 节下载模型，将命令中的 `.venv/Scripts/` 换成 `.venv/bin/`。

**Windows** 在项目根目录执行以下命令。

```bash
python -m venv .venv
.venv/Scripts/python -m pip install --upgrade pip
.venv/Scripts/python -m pip install torch==2.6.0 --index-url https://download.pytorch.org/whl/cu124
.venv/Scripts/python -m pip install -r server/requirements.txt
```

如果需要使用其他 CUDA 版本，请根据 [PyTorch 官方说明](https://pytorch.org/get-started/locally/) 调整第一条 PyTorch 安装命令。

## 3. 下载模型

### Qwen3-ASR-1.7B

```bash
.venv/Scripts/modelscope download --model Qwen/Qwen3-ASR-1.7B --local_dir server/models/Qwen3-ASR-1.7B
```

### Paraformer Streaming

首次启动服务时自动下载，也可以手动下载：

```bash
.venv/Scripts/modelscope download --model iic/speech_paraformer-large_asr_nat-zh-cn-16k-common-vocab8404-online --local_dir server/models/paraformer-online
```

手动下载后，需要把 `config.json` 中的 `model` 改为对应本地路径。

## 4. 创建全局配置

缺少 `config.json` 时复制示例配置。已有配置可跳过这一步。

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
| `streaming_device` | 快速草稿设备，默认 `cpu`，为 Qwen 保留显存 |
| `qwen_model` | Qwen 本地模型目录，支持相对项目根目录的路径 |
| `context` | 课堂领域和术语提示，可按课程修改 |
| `min_segment_seconds` | 静音触发校正的最短分段 |
| `max_segment_seconds` | 连续讲话时的最长校正分段 |
| `silence_seconds` | 触发校正的静音时长 |
| `silence_threshold` | 静音 RMS 阈值，教室噪声大时可适当调整 |

可选参数 `draft_ms` 支持 300、360 或 480 毫秒，`draft_threads` 控制草稿线程数。`qwen_backend` 默认为 `auto`，也可指定 `mlx` 或 `pytorch`。使用 PyTorch 时可用 `qwen_device` 指定设备。

可以用下面的命令生成随机令牌：

```bash
python -c "import secrets; print(secrets.token_urlsafe(32))"
```

`config.json` 同时供电脑服务和 Android 构建使用，**只需配置一次**。该文件已被 `.gitignore` 忽略，不要提交真实地址或令牌。

## 5. 启动电脑服务

Mac 双击 `启动服务.command`。Windows 双击：

```text
启动服务.bat
```

或者手动执行：

```bash
PYTHONUTF8=1 .venv/Scripts/python -u server/asr_server.py
```

首次加载模型需要一些时间。看到服务监听提示后，检查：

```text
http://127.0.0.1:14514/health
```

正常结果示例：

```json
{
  "status": "ok",
  "draft": "Paraformer 300ms cpu",
  "corrector": "Qwen3-ASR-1.7B cuda:0"
}
```

### 可选的本机调优

缓存好两个模型，断开手机后双击 Windows 的 `性能调优.bat` 或 Mac 的 `性能调优.command`。需安装带 Tk 的 Python，显存不足时请先退出服务。

选择至少 7.2 秒的中文讲话 WAV，默认使用最近的录音。可“仅检测”后查看首字估算、推理耗时和草稿与校正文字的一致度，或直接“检测并应用”。录音仅在本机处理。工具只改草稿窗口、线程数和四项断句参数，可恢复上次配置。全部客户端断开后，下次连接生效。

## 6A. 配置 Android SDK 并编译 APK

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

## 6B. 编译并安装 iOS App

用 Xcode 16+ 打开 `ios/ClassroomASR.xcodeproj`，选择签名团队和 iOS 16+ 设备，按需修改 Bundle ID 后运行。首次填写服务器地址和令牌，允许麦克风及本地网络访问。

在前台点“开始转录”。麦克风启动后会立即采集音频，连接电脑期间的声音也会保留。出现“正在录音”或“正在转录”后，可返回主屏幕、切换应用或锁屏。计时按实际采集的音频帧计算。录音中可以编辑已校正的文字，后续校正会接在修改后的内容后面。暂停后可编辑全文、继续录音或保存并结束。

- **来电与音频设备切换**　普通切换应用不会发送暂停指令。系统独占麦克风时无法采集那段声音。中断结束且系统允许时会自动恢复。若仍显示麦克风被占用，可在通话结束后点“恢复录音”。手动暂停后只有点“继续转录”才会重新录音。
- **断线与补发**　网络断开后录音继续。待发音频先放在内存，超过 8 秒后转到受系统文件保护的临时文件，约需 1.92 MB/分钟。重连后按顺序补发，不再因积压两分钟而暂停。若存储空间不足会暂停并提示。断线时可先暂停，联网后点继续或保存。保存前请等补发结束，直至显示“已保存到电脑”。
- **保存范围**　同一连接内暂停和继续会追加到同一个 WAV。重连会新建 WAV，最后保存的 TXT 包含全文。协议没有逐帧服务端确认，断线边界可能少量遗漏或重复。暂存仅限本次会话，强制退出、系统终止进程或选择“仅本机结束”都会丢失未发送的录音。需要保留当前文字时请先分享文稿。

### iOS 回归验证

在 Mac 上执行 `swift test --package-path ios` 可运行录音状态、音频转换、网络补发和文稿测试。项目根目录的 `.venv` 安装好服务端依赖后，还会自动运行 Swift 与 Python 的本机 WebSocket 联调。该测试使用合成音频、固定的模型输出和临时目录，不读取私人配置。也可以在 Xcode 里选择 iPhone 模拟器后按 ⌘U。

真机验证请脱离调试器运行。开始转录后说一段话，切换应用或锁屏至少一分钟，期间再说一段话。回到前台后检查计时和两段文字，暂停并保存，核对电脑上的 WAV 时长及 TXT。再试一次手动暂停后锁屏，确认计时保持不变。

## 7. 让手机连接电脑

### 同一局域网

1. Windows 执行 `ipconfig`，Mac 在“系统设置 → 网络”中查看局域网 IPv4 地址。
2. 将 `config.json` 的 `serverUrl` 设置为：
   ```text
   ws://电脑局域网IP:14514/ws
   ```
3. 在 App 右上角齿轮中填入相同地址，无需重新编译。
4. 确保电脑防火墙允许 Python 或 TCP 14514 入站。

不要使用 `127.0.0.1` 作为手机访问地址，除非是在本机模拟器或明确配置了端口转发。

### 公网或内网穿透

将公网 TCP 端口映射到电脑的 `14514`，然后把 `serverUrl` 设置为对应的公网地址。

默认使用 `ws://`，音频和文字未加密。公网部署建议：

- 使用 ZeroTier、Tailscale 等虚拟局域网；或
- 使用带有效证书的反向代理，将地址改成 `wss://`。

不要在公开渠道泄露 `config.json` 或访问令牌。

## 使用方法（Android）

1. 首次打开时填写服务器地址和令牌；以后可点击右上角齿轮修改。
2. 点击“开始使用麦克风转录”，允许麦克风和通知权限。
3. 快速草稿会持续显示，Qwen 校正后自动替换对应片段。
4. 已校正的前文可直接修改；实时尾部在校正后开放编辑。
5. 点击“暂停”等待当前片段完成，可以编辑全文。
6. 选择“继续转录”追加内容，或点击“保存”写入最终版本。
7. 结果位于 `server/recordings/`（目录不可写时使用 `server/recordings-local/`）：
   - `.wav`：原始课堂录音，不包含暂停期间的空白。
   - `.txt`：包含人工修改的最终文字。

## 常见问题

### 模型加载时崩溃或内存不足

关闭浏览器和其他占用内存的应用，确保启动前约有 5GB 可用内存。服务先加载 Qwen，再加载 Paraformer，以降低加载峰值。

### CUDA 不可用

确认安装的是 CUDA 版 PyTorch，并检查：

```bash
.venv/Scripts/python -c "import torch; print(torch.__version__, torch.cuda.is_available())"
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

默认到 10 秒开始寻找停顿，所需的静音时长从 650ms 逐渐缩短，最迟 20 秒切分。暂停或停止会立即提交尾段。旧配置沿用原值，可对照 `config.example.json` 调整。

### 修改配置后哪端需要重启

- 修改模型或服务端口：重启 Python 服务。
- 修改服务端 `token`：重启 Python 服务，并在 App 齿轮设置中同步修改。
- 修改 App 的 `serverUrl` 或 `token`：在齿轮设置中修改，下次开始转录时生效，无需重新构建。
- 修改 `context`：重启 Python 服务即可。

## 项目结构

```text
.
├── android/                 # 原生 Android App 与 Gradle Wrapper
├── ios/                     # 原生 iOS App 与 Xcode 工程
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

FunASR、Qwen、PyTorch、MLX、qwen3-asr-mlx、Android 依赖及各模型权重分别遵循其原有许可。再分发模型或用于商业场景前，请查阅对应项目与模型页面的许可条款。
