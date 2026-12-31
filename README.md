# Classroom Streaming ASR

中文课堂实时语音转录系统。Android 或 iOS App 采集麦克风音频，电脑在本地完成识别，不依赖云端 ASR API。

- **流式识别** 默认用 Paraformer 每 300 ms 处理一次音频。2 核 2 GB 服务器可用 [Sherpa-ONNX 轻量模式](#sherpa-onnx-轻量模式)，单模型实时转写。
- **Qwen3-ASR** 默认使用 1.7B，支持[无 GPU 服务器部署](#无-gpu-的-windows-和-linux-服务器)。在电脑上自动识别语种，校正草稿并补充标点。服务端只在日期、页码、编号等明确场景转换口述数字。例如“第四十二页讲一元二次方程”会写成“第42页讲一元二次方程”。
- Apple Silicon 可选用 [SenseVoiceSmall](#sensevoicesmall) 核对漏字。它独立读取同一段原声，定位可能被跳过的字词。
- **边转录边编辑**：可以修改草稿和已校正的文字。服务端按版本、音频范围和上下文合并修改，遇到无法定位的冲突时会提示核对。
- **暂停、继续、保存**：暂停后修改全文，继续时追加到同一个 WAV，保存时写回最终 TXT。
- **阅读友好**：Android 在交互结束 5 秒后自动跟随。iOS 回看前文后可点“回到最新”。
- **本地留存**：每次会话保存 16kHz 单声道 PCM16 WAV 和 UTF-8 TXT。
- **[历史会话](#历史会话)**　手机和电脑都可以查找课程、回听原声、校订文稿、做笔记和导出字幕。手机还可保留离线文稿。

## 历史会话

从 1.4 起，保存一节课后可以随时回来继续整理。已有录音按原目录读取，无须导入或批量改名。

用示例课程预览 [iPhone 历史列表](docs/history-ios.png)、[分段回听](docs/history-play.png) 和 [电脑历史窗口](docs/history-desktop.png)。

| 设备 | 打开方式 |
| --- | --- |
| iPhone | 在转录页点左上角的时钟，或点“查看历史会话”。在设置里点“测试历史会话连接”可以检查连接，不会启动麦克风。 |
| Android | 在转录页点“历史会话”。可在历史页菜单里管理本机文稿。 |
| Mac / Windows | 双击 [历史会话.command](历史会话.command) 或 [历史会话.bat](历史会话.bat)。浏览器窗口仅供本机使用。按 Ctrl+C 可关闭这次浏览服务，不影响正在运行的识别服务。 |

1. **找课。** 搜索课程标题、备注或正文。用“星标”收藏重点课程，用“待核对”查找保存时报告过问题的课堂。“未结束”里的录音只能查看，打开历史不会接管录音。
2. **回听。** 点文稿时间戳，从对应位置播放原声。可以调速、跳转和定位有问题的段落。电脑上按 `/` 搜索所有课程，按 ⌘F 或 Ctrl+F 查找课内文字，按空格键播放或暂停。
3. **校订。** 在已保存的 V2 段落上修改文字，保存后同步更新文稿和 TXT。录音、时间戳和保存时的核对提示会保留。若另一台设备已先保存，先复制自己的修改，再刷新核对。手工改过且与会话不一致的 TXT 不会被自动覆盖。
4. **整理与导出。** 可添加标题、备注和星标，导出 TXT、带时间戳的 SRT 或原声 WAV。格式取决于这节课保存的数据。移入回收站后仍可恢复，电脑上不会物理删除原声。早期录音没有分段信息，可查看、整理并回听已有原声。

**断网阅读。** 新课收到电脑保存回执后，手机默认保留一份本机文稿。旧课可从详情中选“保存本机文稿”。副本按服务器和凭据隔离，不含录音。离线时在“本机文稿”中阅读，回听原声、校订电脑版本和获取其他设备的新修改需要连回电脑。清除本机副本不会删除电脑文件。未上传的录音需在退出 App 前完成补发。

**为什么手机上的课程比电脑少？** 使用电脑访问令牌的设备能浏览这台服务器的所有课程。跨网自动配对默认只显示通过该配对入口录制的课程。升级到支持历史会话的 App、服务端和配对网关后，可在 Mac 的项目根目录修改 `config.json`，下次启动服务时生效。

| `paired_history_scope` | 持有同一配对密钥的设备能看到什么 |
| --- | --- |
| `"paired"`（默认） | 在该配对入口录制的课程，保留原有整理和校订权限。 |
| `"all_saved"` | 在原有权限之外，只读共享电脑上其他已保存的课程，包括旧版 WAV 与 TXT。可搜索、看文稿和备注、回听、导出、保存本机文稿。不能改稿、整理、删除或接管这些录音。其他来源的未结束会话和回收站内容保持隐藏。 |

只在信任所有配对设备时启用 `"all_saved"`。恢复为 `"paired"` 后重新启动服务即可停止额外共享，已经导出或保存在手机的副本仍会保留。请使用加密连接，切勿公开令牌、配对文件或电脑浏览器入口。旧版 App 仍可录音。

**本机只读。** 即使没有启用识别服务，也能用电脑历史窗口回看文稿、回听和导出。要保存改动，请启动新版服务。强制只读可运行 `.venv/bin/python server/history_desktop.py --read-only`。备份时请完整复制 `server/recordings/` 与 `server/recordings-local/`，包括隐藏的 `.history/`，以保留标题、备注、星标和回收站状态。

## 直接安装 APK

可以从 [GitHub Releases](https://github.com/SoulGateKey/classroom-streaming-asr/releases/latest) 查看已发布的 APK。历史会话需要配套的 1.4 或更新版本。若发布页尚未提供对应版本，可按下文从源码构建。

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
    ├─ Paraformer 或 Sherpa-ONNX → 实时草稿
    ├─ Qwen3-ASR           → 分段校正与切点复听
    ├─ SenseVoiceSmall     → 逐帧核对（可选）
    └─ recordings/         → 原声、文稿、恢复状态与历史会话
```

实时草稿直接发给手机。每次切段后，Qwen 从原始音频重新识别。启用逐帧核对时，另一个工作线程同时记录每个候选字的声音位置。两份结果可相互核对，整个过程无需另装强制对齐模型。

当前源码中的 Android 和 iOS 客户端使用 V2 协议，按采样位置确认音频，按文稿版本同步增量。断线后使用同一个 `lecture_id` 恢复，重复上传的音频会被去重。服务端仍支持旧版 V1 客户端。V1 每次重连会创建新录音。

## 环境要求

### Windows 电脑（默认 CUDA 方案）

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

### Sherpa-ONNX 轻量模式

**2 核 2 GB 服务器可以直接运行流式识别**。关闭 Qwen 后，切段时采用流式模型最后一次输出。保留录音、手动编辑、V2 断线续传和历史会话。没有二次语音校正或自动补标点，同音字和课堂术语需要核对。参见[服务器实测](BENCHMARKS.md#sherpa-onnx-单模型转写)。

在项目根目录使用独立的 Python 3.11 或 3.12 环境。以下是 Linux 命令，Windows 将 `.venv/bin/python` 换成 `.venv\Scripts\python.exe`。本方案不需要 PyTorch、FunASR、CUDA 或单独安装 ONNX Runtime，可跳过下方双模型安装和下载步骤。

```bash
python3 -m venv .venv
.venv/bin/python -m pip install -r server/requirements-sherpa.txt
.venv/bin/python scripts/prepare_sherpa.py --preset zh-en
.venv/bin/python -u server/asr_server.py
```

| 预设 | 适用场景 | 模型文件合计 |
| --- | --- | ---: |
| [zh](https://huggingface.co/csukuangfj/sherpa-onnx-streaming-zipformer-zh-14M-2023-02-23)（默认） | 普通话，优先低内存。Zipformer 14M，三个组件均为 INT8 | 25.4 MB |
| [zh-en](https://huggingface.co/csukuangfj/sherpa-onnx-streaming-zipformer-bilingual-zh-en-2023-02-20) | 中英双语。INT8 编码器和 Joiner，浮点解码器 | 199.1 MB |

准备脚本校验固定版本的四个文件，试加载后生成 `config.json` 和随机令牌。首次仅监听 `127.0.0.1:14514`。访问 `/health` 应看到 `streaming_backend` 为 `sherpa-onnx`、`corrector_backend` 为 `none`。如已有配置，脚本保留原文件，按打印的字段合并后重启即可切换模型。手机在异地时建议用受保护的隧道或 WSS 反向代理，保留令牌校验。

**离线或自定义模型**　可用 `--model /path/to/model --model-type transducer` 替代 `--preset zh-en`。目录需提供流式 ONNX 文件和 `tokens.txt`。脚本不会下载自定义模型。其他 [Sherpa-ONNX 流式模型](https://k2-fsa.github.io/sherpa/onnx/pretrained_models/index.html)的文件要求见下表。两个预设都使用 Transducer。

| `sherpa_model_type` | 自动查找 | 可手动指定的配置字段 |
| --- | --- | --- |
| `transducer` | `encoder*.onnx`、`decoder*.onnx`、`joiner*.onnx` | `sherpa_encoder`、`sherpa_decoder`、`sherpa_joiner` |
| `paraformer` | `encoder*.onnx`、`decoder*.onnx` | `sherpa_encoder`、`sherpa_decoder` |
| `zipformer2_ctc` | `model*.onnx` | `sherpa_ctc_model` |

`model` 可以是项目根目录下的相对路径或绝对路径。手动指定的文件名（含 `sherpa_tokens`）相对模型目录解析。自动选择优先使用 INT8，Transducer 解码器优先使用浮点版本。发现多个同优先级文件时需明确指定。每路会话保留独立的解码状态，所有会话共享模型。默认 `draft_threads` 为 1。

### 无 GPU 的 Windows 和 Linux 服务器

**需要 Qwen 二次校正时建议先试 speech.cpp 0.6B Q8**。只需约 0.84 GB 的校正模型，Windows 和 Linux 都有预编译程序。Linux 也可选 antirez，复用官方 BF16 权重。见[纯 CPU 速度与字错率实测](BENCHMARKS.md#纯-cpu-校正后端)。两种方案都保留 Paraformer 流式草稿、V2 复听、手改保护和保存流程，手机无需改动。

| 后端 | 系统与依赖 | 模型格式 |
| --- | --- | --- |
| [speech.cpp 0.20.3](https://github.com/nyosegawa/speech.cpp/blob/v0.20.3/docs/install.md#requirements) | Windows x64 或 Linux x86-64。Linux 发行包需要 AVX2、FMA、F16C 和 glibc 2.34+ | 单个 Qwen3-ASR GGUF 文件，默认 Q8_0 |
| [antirez/qwen-asr](https://github.com/antirez/qwen-asr/tree/924694251d9e0f18e5d86bbd06aa3ab5f870002d) | Linux 本机编译，需要 Git、C 编译器和 OpenBLAS。macOS 可用系统 Accelerate | 官方 0.6B 或 1.7B 原版 safetensors 目录，含 `vocab.json`、`merges.txt` |

以下步骤用于新建 Python 3.11 环境，可跳过后面的 CUDA 和默认 Qwen 安装步骤。仍需 CPU 版 PyTorch 运行 FunASR 草稿。已有能运行草稿的环境可直接执行准备脚本。

**Windows x64，PowerShell**

```powershell
py -3.11 -m venv .venv
.venv/Scripts/python.exe -m pip install -r server/requirements-cpu.txt
.venv/Scripts/python.exe scripts/prepare_cpu.py
.venv/Scripts/python.exe -u server/asr_server.py
```

Windows 官方包名含 `vulkan`，可在没有 Vulkan 驱动的机器上使用 CPU。脚本校验发行包 SHA-256 并保留配套 DLL。迁移时请完整复制 `tools/speech/`。

**Linux x86-64**

```bash
python3.11 -m venv .venv
.venv/bin/python -m pip install -r server/requirements-cpu.txt
.venv/bin/python scripts/prepare_cpu.py
.venv/bin/python -u server/asr_server.py
```

要使用 **antirez**，在 Debian / Ubuntu 上先安装 `git build-essential libopenblas-dev`，将上面第三条命令换成以下命令。首次运行从固定提交构建常驻程序，再从 ModelScope 下载 0.6B。编译使用本机 CPU 指令集，在不同型号的服务器迁移时请重新运行 `bash scripts/build_qwen_worker.sh`。

```bash
.venv/bin/python scripts/prepare_cpu.py --backend antirez
```

**已有模型或离线部署**　准备脚本可追加 `--model 路径` 和 `--worker 路径` 指定本地权重与程序。speech.cpp 默认调用 `speech pull qwen3-asr-0.6b`，也可以手动下载 [GGUF 模型](https://huggingface.co/sakasegawa/Qwen3-ASR-0.6B-GGUF)。antirez 使用本项目编译的 `qwen_asr_worker`，可执行 `bash scripts/build_qwen_worker.sh /path/to/qwen-asr` 从包含指定提交的本地 Git 仓库构建。断网启动还需按第 3 节提前准备 Paraformer。

**配置和验证**　脚本会试加载校正模型。新安装自动生成 `config.json` 和随机令牌，请按第 4 节设置手机地址。若配置已存在，脚本仅打印需合并的字段，保留原文件。重启后检查 `/health` 中的 `corrector_backend`、`corrector` 和 `draft`。不要向外公开令牌。下面是 Windows 上已有本地模型的配置片段，路径可相对项目根目录。

```json
{
  "streaming_device": "cpu",
  "draft_threads": 1,
  "qwen_backend": "speech.cpp",
  "qwen_device": "cpu",
  "qwen_model": "server/models-local/Qwen3-ASR-0.6B-Q8_0.gguf",
  "qwen_worker": "tools/speech/speech.exe",
  "qwen_threads": 4
}
```

- `qwen_threads` 可设为 1–16。准备脚本给草稿留一个逻辑核，校正最多先用 4 个线程。受容器配额限制时请按实际配额调低。在目标机用[原速回放](#在同一批录音上比较两版识别)观察草稿和校正等待时间。
- 每个服务进程只加载一个校正模型。音频和提示词经本机管道传递，多会话依次推理。超时或进程异常时保留草稿，下次校正重新加载。启动握手和单次识别的 `qwen_timeout_seconds` 分别默认 60 秒，每次输入上限 120 秒。
- speech.cpp 默认使用 CPU。V2 将草稿作为单独的 `draft` 参数交给模型验证，可设 `speech_cpp_speculative` 为 `false` 关闭。两个 CPU 后端都不使用 MLX 提前计算和 SenseVoiceSmall 逐帧核对。

### 默认 MLX 或 PyTorch 方案

**Intel Mac** 请先安装 Xcode 命令行工具（`xcode-select --install`）和 [Rust](https://rust-lang.org/tools/install/)。`text2num` 在这类设备上需要从源码编译。

已有 `.venv` 的用户升级后，在项目根目录运行对应命令，确保数字转换和评测依赖齐全。

- macOS 用 `.venv/bin/python -m pip install -r server/requirements-macos.txt`
- Windows 用 `.venv/Scripts/python -m pip install -r server/requirements.txt`

**macOS 14+** 安装 Python 3.11 或 3.12 后执行 `bash scripts/setup_macos.sh`，也可直接双击 `启动服务.command` 自动安装。安装脚本会在缺少配置时生成带随机令牌的 `config.json`。按第 4 节编辑已有文件即可。

- Apple Silicon 默认用 MLX，首次启动下载 `mlx-community/Qwen3-ASR-1.7B-bf16`。需要逐帧核对漏字时，先安装[可选的 SenseVoiceSmall 模型](#sensevoicesmall)，否则可跳到第 4 节。可选的 `mlx_model` 支持本地目录。默认将解码器线性层量化为 8 位，限制缓存为 256 MiB，设置 `mlx_int8` 为 `false` 可关闭两项优化。
- Apple Silicon 上用 CPU 生成 Paraformer 草稿时，服务会批量计算短卷积，并按矩阵乘法读取的顺序存放编码器的线性层权重。启动日志显示两项优化各启用多少层。加载时会做数值自检，形状不兼容或输出不一致的层保留原实现。单帧输入仍按原布局计算。无需另装依赖或更改配置。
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

### SenseVoiceSmall

Apple Silicon 上的 V2 服务可用这个模型独立核对普通话的字和时间位置。安装需要约 0.94 GB 磁盘空间。首次安装在项目根目录执行第一条命令，第二条命令可随时离线校验。

```bash
.venv/bin/python scripts/prepare_acoustic_model.py
.venv/bin/python scripts/prepare_acoustic_model.py --check
```

已有相同版本的模型时，可在安装命令末尾加 `--source /本地模型目录`，从本机复制。工具逐一校验六个文件的 SHA-256，全部通过后才把目录放到模型缓存下。已有目录校验失败时会保留原文件。默认位置为 `server/models/SenseVoiceSmall`，原缓存只读时使用 `server/models-local/SenseVoiceSmall`。自定义了 `MODELSCOPE_CACHE` 的用户应在安装和启动服务时使用相同的环境变量。

从旧版升级时，先运行 `bash scripts/setup_macos.sh` 更新依赖。安装后重启电脑端服务。看到“已启用本地逐帧核对”表示模型加载成功。服务不会自动下载这个模型，也不会执行模型目录里的 Python 代码。模型缺失或校验失败时，草稿和 Qwen 校正仍可使用。

启动时会在逐帧线程上比较 MLX 与 CPU 的计算结果。只有版本和精度检查都通过才启用 GPU 加速。运行中加速失败时，逐帧线程用 CPU 重算当前段，后续也继续用 CPU。如果这个线程忙于上一段，下一段直接按原有流程校正，绝不会套用上一段的候选词。可以在 `config.json` 中把 `acoustic_coverage` 设为 `false`，重启服务后关闭逐帧核对。

SenseVoiceSmall 由阿里巴巴 FunAudioLLM / FunASR 团队提供。参见[原始模型](https://huggingface.co/FunAudioLLM/SenseVoiceSmall)和[模型许可与说明](https://huggingface.co/FunAudioLLM/SenseVoiceSmall/blob/26eee0565f24dce3224a5f37285ce634de652ef2/MODEL_LICENSE.md)。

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
| `history_enabled` | 默认 `true`。设为 `false` 并重启服务可关闭历史接口，电脑仍可在本机只读浏览 |
| `paired_history_scope` | 自动配对默认仅显示该入口的课程。设为 `"all_saved"` 可额外只读共享其他已保存课程，详见[历史会话](#历史会话) |
| `streaming_backend` | 默认 `funasr`，也可指定 `sherpa-onnx` |
| `streaming_device` | 快速草稿设备，默认 `cpu`，为 Qwen 保留显存 |
| `qwen_model` | PyTorch 和 antirez 使用本地模型目录，speech.cpp 使用 GGUF 文件。均支持相对项目根目录的路径 |
| `context` | 课堂领域和术语提示，可按课程修改 |
| `mlx_speculative` | 在兼容的 MLX 后端启用草稿提议和复核，默认开启 |
| `mlx_prefill` | 实时录音时提前计算已经收齐的音频，默认开启。需要默认的 MLX 模型、8 位解码器和 `mlx_speculative` |
| `acoustic_coverage` | 已安装 SenseVoiceSmall 时启用逐帧核对，默认开启。依赖 `mlx_speculative` |
| `min_segment_seconds` | 静音触发校正的最短分段 |
| `max_segment_seconds` | 连续讲话时的最长校正分段 |
| `silence_seconds` | 触发校正的静音时长 |
| `silence_threshold` | 静音 RMS 阈值，教室噪声大时可适当调整 |

可选参数 `draft_ms` 支持 300、360 或 480 毫秒，`draft_threads` 控制草稿线程数。`qwen_backend` 默认为 `auto`，也可指定 `mlx`、`pytorch`、`antirez` 或 `speech.cpp`。设为 `none` 可直接定稿，避免加载校正模型。使用 PyTorch 时可用 `qwen_device` 指定设备。

### 草稿与校正的等待时间

实时录音时，V2 先发草稿。默认 MLX 后端还会尝试使用空闲计算时间。按默认分段设置，当前段说到约 9 秒时可以先处理前 8 秒，到约 16.2 秒时可以再处理 8 秒。切段后，服务端核对音频、声学特征和提示词，只复用完全匹配的部分。提前计算只保留一份临时缓存，不提前出校正文字，也不改变切点。静音、音频积压、断线追赶或一致性检查失败时可跳过这项优化。它会增加切段前的计算量。

MLX 校正第一次解码时不惩罚已经出现过的词，以免压低老师反复提到的人名和术语的概率。检测到长串循环时，模型会加强重复惩罚再识别一次。若第二次仍循环，则交由服务端保留草稿。录音、分段时间和草稿模型输入均保持原样。

V2 在兼容的 MLX 后端默认启用 `mlx_speculative`。普通话片段首次校正时，服务端从匹配的草稿中提议最多 4 个词元，由 Qwen 一次核对。遇到分数很接近的词，会逐词重算当前这几个词元，减少批量计算舍入误差的影响。一旦不匹配，就丢弃未经确认的后续计算。直接补全词尾最多加一个汉字，要求草稿能唯一定位、保留原词开头、模型评分接近，并且后文与草稿相符。草稿原文不拼进提示词。

遇到分数接近、可能漏字或错字的位置，服务端可以用两份轻微变速的音频副本核对备选词和后续词。补词中间的音节还需首尾读音吻合。Apple Silicon 的安装清单包含 `pypinyin`，旧环境缺少它时会跳过需要读音词典的检查。原始音频、时间轴和草稿不做变速处理。

如果上一步没有改动，且重复音节恰好同分，或分数非常接近且草稿提示可能跳过一个字，服务端还会复用音频特征，最多复核一处。只对两个候选字用更高精度比较分数，备选字得分更高且下一个词元与预期相符时才改动。草稿里的“的、地、得”可以触发复核，具体选字仍交给识别模型。

这些解码优化仅适用于支持的 MLX 版本。超过 30 秒、缺少草稿、核对异常或设置 `mlx_speculative` 为 `false` 时使用原生解码。

### 怎样核对漏字

对于超过 8 秒、最长 30 秒的普通话校正片段，逐帧模块把校正文字和间隔约 60 毫秒的声学结果对齐，检查两个已确认片段之间是否还有遗漏的发音。依据包括实时草稿、Qwen 同一位置的备选词，以及变速重读时是否仍在相同位置听到这些字。数字、否定和限定词有额外保护。

有时模型的第一候选是空白，第二候选却是一个字。如果 Qwen 也提出这个字，服务端可截取短音频单独复听。复听时不提供草稿、候选字或课程提示词。再把疑似发音静音或剪去，如果仍然读出同样的字，说明模型可能只是在按上下文补词，放弃这次改动。所有操作都在音频副本上进行。

句首和句尾的疑问语气、停顿处的短语和轻声语气词分别核对。部分短语还要求模型逐词预测出后面的标点和原文，删掉目标声音后能直接接上后文。对于同音的“的、地、得”，音频只能帮助确定位置，程序还会检查候选字和前后词性。旧环境缺少 `jieba` 词典时，依赖词性的判断会跳过。逐帧核对不会持续改写整节课，证据不足时保留已有文字。

V2 定稿时会检查整段文字是否只剩原文的一小截。疑似截断时保留原文并安排复听。在切段附近，复听结果和两边的原文能连续对齐时，服务端会单独核对缺失的字，避免用有争议的整句替换原文。遇到草稿中的“呃、嗯、啊、哦、哎”，只有前后文字能唯一对齐且没有手改冲突等风险时才尝试恢复。仅靠草稿补“啊、哦”还要求原文此处有句号。上面的 MLX 开关不关闭这些保护。远处的回答、多人同时说话和强噪声仍可能导致漏字，重要内容请用原录音核对。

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

自动调优适用于 Paraformer 配合校正模型。缓存好两个模型，断开手机后双击 Windows 的 `性能调优.bat` 或 Mac 的 `性能调优.command`。需安装带 Tk 的 Python，显存不足时请先退出服务。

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

公开 APK 会在首次启动时要求填写服务器设置。如需与原应用并存，可在上述命令后加 `-PASR_FORK_APK=true`，使用独立包名，原应用的数据仍留在原应用内。源码仓库不包含 APK 文件。

## 6B. 编译并安装 iOS App

用 Xcode 16+ 打开 `ios/ClassroomASR.xcodeproj`，选择签名团队和 iOS 16+ 设备，按需修改 Bundle ID 后运行。首次填写服务器地址和令牌，允许麦克风及本地网络访问。

也可以在 `ios/Signing.local.xcconfig` 中写入 `DEVELOPMENT_TEAM = 你的团队标识`。真机更新脚本会沿用此设置。该文件已被 Git 忽略，模拟器测试无需创建它。

在前台点“开始转录”。麦克风启动后会立即采集音频，连接电脑期间的声音也会保留。出现“正在录音”或“正在转录”后，可返回主屏幕、切换应用或锁屏。计时按实际采集的音频帧计算。录音中可以编辑已校正的文字，后续校正会接在修改后的内容后面。暂停后可编辑全文、继续录音或保存并结束。

- **来电与音频设备切换**　普通切换应用不会发送暂停指令。系统独占麦克风时无法采集那段声音。中断结束且系统允许时会自动恢复。若仍显示麦克风被占用，可在通话结束后点“恢复录音”。手动暂停后只有点“继续转录”才会重新录音。
- **断线与补发**　网络断开后录音继续。待发音频先放在内存，超过 8 秒后转到受系统文件保护的临时文件，约需 1.92 MB/分钟。重连后按顺序补发，不再因积压两分钟而暂停。若存储空间不足会暂停并提示。断线时可先暂停，联网后点继续或保存。保存前请等补发结束，直至显示“已保存到电脑”。
- **保存范围**　暂停、继续和同一课次的重连会追加到同一个 WAV。电脑收到音频后，识别可能还在排队。保存回执的 `saved` 表示文件已写入，`complete` 表示没有检测到漏处理的音频、录音缺口、识别失败或编辑冲突等问题。手机暂存仅限本次会话，强制退出、系统终止进程或选择“仅本机结束”都可能丢失未发送的录音。

### iPhone 跨网自动配对（可选）

首次用数据线配对后，在 Mac 双击 `启动服务.command`，等到窗口显示“手机自动配对已就绪”，再用手机点“开始转录”。手机可以用蜂窝网络。Mac 需要保持联网、唤醒并运行服务。手机设置中的“使用已配对的 Mac”可切换回原来的手动设置。

如果显示“公网连接暂未确认”，请保留启动窗口。新分配的临时域名可能还在生效。网关会在原地址上重试身份验证，等待期间局域网转录和电脑历史窗口仍可使用。也可以在手机上测试历史会话连接。

Mac 上可双击 [检查连接.command](检查连接.command)，用 iPhone 的连接代码分别测试本机和公网。它仅用随机搜索词检查响应，不会开始录音、改动配对或重启服务。手机在不同运营商网络下的可达性仍需在手机上确认。

配对入口固定。每次启动时，Mac 把本次 Cloudflare 临时域名、短期令牌和身份验证信息加密，更新到同一条 GitHub Secret Gist。知道链接的人可下载密文。手机把配对密钥保存在本机钥匙串，先尝试缓存地址，失败时再查询。验证 Mac 身份后才发送课堂数据。Cloudflare 会转发音频、文字和短期令牌。GitHub 只接收加密的连接记录。请确认使用环境允许该转发方式。

在新 Mac 上配置时，先装好 macOS 依赖、Xcode、`cloudflared` 和有 Gist 写入权限的 GitHub CLI，并给自己的 iPhone 编译签名。以下命令会用已登录的 GitHub 账号创建一条不公开列出的 Gist。只需初始化一次。

```bash
remote="$HOME/Library/Application Support/ClassroomASR/Remote"
mkdir -p "$remote" tools
chmod 700 "$remote"
install -m 700 "$(command -v cloudflared)" "$remote/cloudflared"
.venv/bin/python scripts/paired_access.py setup
touch tools/.paired-enabled
xcrun devicectl list devices
.venv/bin/python scripts/install_paired_iphone.py --device '目标设备的 UDID' --app '/path/to/ClassroomASR.app' --wait 600
```

先保存录音并退出旧 App，连接并解锁 iPhone。安装器会检查签名和版本，将配对文件复制到 App 的 Library 目录。App 写入钥匙串后会删除传输文件。开发签名过期后需要重新签名安装。请勿分享 Mac 上的 `pairing.json`。要关闭跨网访问，停止配对窗口并移除本项目的 `tools/.paired-enabled`，下次启动将只运行原有转录服务。

### 更新已安装的 iPhone 开发版

确认已经保存且没有待补发内容，从多任务界面退出“课堂转录”。只连接一台已信任的 iPhone 并保持解锁，在 Mac 双击 [更新手机.command](更新手机.command)。程序使用本机 Xcode 构建 Release，核对设备、签名和版本后原位安装。它不会卸载 App、重新导入配对或重启服务。

在仓库根目录运行 `./更新手机.command --check` 可以只编译检查。开发签名的有效期以终端实际显示为准。Xcode 可能复用尚未到期的描述文件，重新编译不保证延长有效期。若签名失败，请在 Xcode 检查账号和原签名团队，保留原 Bundle ID。

### iOS 回归验证

在 Mac 上执行 `swift test --package-path ios` 可运行录音状态、音频转换、网络补发和文稿测试。项目根目录的 `.venv` 安装好服务端依赖后，还会自动运行 Swift 与 Python 的本机 WebSocket 联调。该测试使用合成音频、固定的模型输出和临时目录，不读取私人配置。也可以在 Xcode 里选择 iPhone 模拟器后按 ⌘U。

在仓库根目录运行 `.venv/bin/python scripts/test_history_ui.py` 可复测历史列表、搜索、跨段回听、校订、离线文稿、回收站和连接检查。脚本创建临时 iPhone 模拟器和仅监听本机的示例课堂服务，完成后清理二者。无需连接真机或启动识别模型。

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
4. 草稿和前文均可编辑。保存时如有冲突提示，请核对相应文字。
5. 点击“暂停”等待当前片段完成，可以编辑全文。
6. 选择“继续转录”追加内容，或点击“保存”写入最终版本。
7. 结果位于 `server/recordings/`（目录不可写时使用 `server/recordings-local/`）：
   - `.wav`：原始课堂录音，不包含暂停期间的空白。
   - `.txt`：包含人工修改的最终文字。
   - `.state.json`：V2 的恢复进度、音频区间和最近 25 个文稿版本。文件包含历史文字，请与录音一起妥善保管。

## 测试与性能复测

以下命令从仓库根目录运行。服务端单元测试和合成场景使用固定模型输出，无需下载权重。Android 需要已配置的 SDK，iOS 需要 Mac。

```bash
.venv/bin/python -m unittest discover -s server/tests
.venv/bin/python server/eval_harness.py --synthetic --json
.venv/bin/python scripts/benchmark_document.py --segments 180 --repeat 7
(cd android && ./gradlew -PASR_CONFIG_FILE=../config.example.json testDebugUnitTest lintDebug assembleDebug)
sh android/benchmarks/run.sh
swift test --package-path ios
(cd ios && swiftc -O ClassroomASR/Core/*.swift TestSupport/Benchmark.swift -o /tmp/asr-benchmark && /tmp/asr-benchmark)
```

服务端基准默认使用重复的课堂例句，也可以加 `--transcript class.txt` 读取本地 UTF-8 文稿。它分别统计草稿更新、基于上一版本的单处手改、写入状态和 TXT 的中位耗时。可传入 `--server-dir /path/to/old/server` 比较另一份支持 V2 的代码。详见[本次实测结果与局限](BENCHMARKS.md)。

### 用人工稿评估识别效果

查看[两节整课的漏字和实时延迟](BENCHMARKS.md#两节整课的漏字和实时延迟)，了解实际录音上的字错率、漏字变化和实时等待时间。

如果原件是手机语音备忘录，可以把 M4A 隔空投送到自己的 Mac，再在本地转换一次。下列命令只读取原件，不上传音频。macOS 使用系统自带的 Core Audio。其他平台需要能从命令行调用 `ffprobe` 和 `ffmpeg`。

```bash
.venv/bin/python scripts/prepare_recording.py "$HOME/Downloads/课堂录音.m4a" tools/check/test01.wav
```

转换工具混合声道，分块写入 16 kHz 单声道 PCM16 WAV。它核对原件的 SHA-256、解码时长和写入后读回的 PCM，拒绝覆盖已有文件。保留输出的 `pcm_sha256`，让两版共用这一份 WAV。不同解码器可能对录音尾部的静音作不同处理。单独的转码校验不能证明识别正确。

准备 16 kHz PCM16 WAV 和同一段音频的独立人工参考稿（UTF-8，保留标点）。多声道文件读取第一声道。第一条命令评估已有转录，无需运行模型。第二条用本机模型重跑音频，截取片段时请提供对应片段的参考稿。

```bash
.venv/bin/python server/eval_harness.py --wav class.wav --ref reference.txt --hyp transcript.txt --json
.venv/bin/python server/eval_harness.py --real-wav class.wav --start-sec 60 --duration-sec 30 --ref reference-60-90.txt --json
```

- `cer` 是字符编辑距离除以参考稿字符数，越低越好。评测忽略大小写、空白和一般标点，保留小数点、正负号、百分号及常见运算符。中文口述数字和阿拉伯数字会按各自写法计分。参考稿归一化后为空时，`cer` 返回 `null`，仍报告插入错误数。
- `false_splits` 和 `missed_splits` 分别统计误断和漏断。整句漏转也会计入漏断。句界分数与字错率分开报告。
- `--real-wav` 和 `scripts/benchmark_live_asr.py` 都支持 `--config tools/cpu.json`，可以分别指定完整的测试配置，保留正在使用的 `config.json`。
- `--wav` 在字符或句界有差异时返回退出码 1，适合固定用例回归。`--real-wav` 的退出码反映识别流程是否完成。未提供 `--ref` 时，只报告运行和分段情况。

### 在同一批录音上比较两版识别

把未用于调参的录音切成独立 WAV，每段准备一份听写稿。以 `tools/check/test01.wav` 为例，参考稿命名为 `test01.ref1.txt`。两版分别运行下面前两条命令，各自的模型、配置和录音要一致。对每个片段重复这一步，最后执行汇总命令。

```bash
.venv/bin/python server/eval_harness.py --real-wav tools/check/test01.wav --json > tools/check/test01.before.json
.venv/bin/python server/eval_harness.py --real-wav tools/check/test01.wav --json > tools/check/test01.after.json
.venv/bin/python scripts/compare_asr.py tools/check --prefix test --before before --after after --reference ref1
```

汇总工具逐段统计替换、删除和插入，再用错误总数除以参考总字数。`cer_delta` 为新版减旧版，负数表示字错率下降。缺少任一配对文件或有效参考文字时，汇总会报错。两份报告都有音频校验值时，还会核对实际输入的 PCM 是否一致。请保留校正失败的片段，核查原始报告中的 `failed_count` 和 `stuck_pending_segments`。第二份独立听写稿可命名为 `test01.ref2.txt`，用 `--reference ref2` 单独计分。

`same_text` 比较含标点的最终全文。两版报告都有相应数据时，`same_draft` 还会核对逐块草稿和结束标记，`replay_sec` 汇总两版从送入音频到保存定稿的耗时，排除模型加载。前端加噪可能让同一录音重复运行时出现草稿差异。比较性能时请同时检查字错率和最终全文。

`total.clip_outcomes` 分别统计总错误和漏字改善、持平、变差的片段数。总错误减少时，仍可从这里看出是否有个别录音出现退步。

`deletion_changes` 按同一参考字的位置追踪漏字。旧版漏掉的字会分为新版正确找回的 `recovered`、仍然漏掉的 `still_missing` 和变成替换错误的 `now_substituted`。新版新增的漏字分为原先正确的 `lost_correct` 和原先识别错的 `lost_substitution`。遇到重复字时，最短编辑路径可能不唯一，具体位置要结合原声判断。

如果一份连续录音只有前半段参与调试，可以用 `--split-at N` 分开检查两段。先按相同规则处理听写稿，取前一段的计分字数作为 N。只选择一对录音报告。脚本保留整课的对齐结果，在 `clips[0].sections` 里分别给出前 N 字和其余部分的错误数、字错率及漏字变化。区间为从 0 开始的左闭右开范围。分界上的插入归入后一段，末尾插入归入最后一段。配合 `--deletion-bounds`，还可查看每段在所有最优对齐中都成立的变化。

加上 `--deletion-bounds` 可计算所有最短编辑路径中最少和最多的漏字数。若新版上限仍低于旧版下限，换一种同样最优的对齐方式也不会改变漏字减少的结论。该选项会额外计算加权编辑距离，长录音的计分时间会增加。

同一选项还会输出 `deletion_agreement`。脚本把参考稿和两份转写都倒过来重新对齐，统计正反两次都认定在同一位置补对的字和新增的漏字。例如“好学”改成“好好学”，两次都可能判定补回了一个“好”，却指向不同的位置。这个指标帮助定位需要回听的重复字，只比较两条路径。

`invariant_changes` 会检查所有最短路径。只有旧版的每种对齐都漏掉某个位置，且新版的每种对齐都正确，才把它计入 `recovered`。`lost_correct` 统计反过来的情况。`ambiguous_before` 和 `ambiguous_after` 表示对齐方式会影响判定的参考字数。这些统计用于核对具体位置，字错率和总漏字数的计算方式不变。

每段和合计的 `reference_transitions` 按旧版结果分行、新版结果分列，列出正确、删除和替换之间的全部变化。例如 `correct.substituted` 表示原来正确、后来识别错的字数。这个数字能看出总错误减少时是否也引入了新错字。各格之和等于参考字数，多插入的字另计入 `insertions`。

可在汇总命令后加 `--ignore-fillers` 做一次补充比较。脚本会从参考稿和两版转写中同时去掉“呃嗯啊哦哎”，再重新对齐、计算分母和各项错误。默认仍然逐字计分。两组结果一起看，能分辨变化是否主要来自语气词。

如果参考稿写“百分之七十六”，而转写显示“76%”，可再加 `--normalize-numbers`。脚本按服务端的数字显示规则统一处理参考稿和两版转写，再重新计分。日期、百分比等写法差异会减少，数值或正负号写错仍计错。此选项会改变参考字数，请在同一种计分方式下比较前后结果。

### 按课堂原速测量等待时间

从仓库根目录运行，输入单声道、16 kHz、PCM16 WAV。脚本启动临时 V2 服务，只连接本机，用相同配置和模型按录音原速每 100 毫秒发一个包。两次回放请依次执行。一节 45 分钟的课测两版约需 90 分钟。

```bash
.venv/bin/python scripts/benchmark_live_asr.py --wav tools/check/test01.wav --server-dir /path/to/old/server --include-text --include-drafts --include-first-pass --include-events > tools/check/test01.live-old.json
.venv/bin/python scripts/benchmark_live_asr.py --wav tools/check/test01.wav --include-text --include-drafts --include-first-pass --include-events > tools/check/test01.live-new.json
.venv/bin/python scripts/compare_asr.py tools/check --prefix test --before live-old --after live-new --reference ref1
.venv/bin/python scripts/compare_asr.py tools/check --prefix test --before live-old --after live-new --reference ref1 --drafts
.venv/bin/python scripts/compare_asr.py tools/check --prefix test --before live-old --after live-new --reference ref1 --budget-ms 1500
.venv/bin/python scripts/compare_asr.py tools/check --prefix test --before live-old --after live-new --reference ref1 --first-pass
```

- `draft_ms` 从发出含该段末尾采样的音频包开始，计到收到变化的非空草稿。`correction_ms` 从同一口径的发包时间计到该段首次返回校正结果。延迟分布报告次数、均值、中位数、第 95 和 99 百分位及最大值，单位为毫秒。
- `last_revision_ms` 统计保存在文稿中的非空语音段，从末尾采样发出到该段最后一次校正文字或调整切点。若首次校正后文字和切点一直没变，就取首次校正时延。`finalized_ms` 只统计明确进入定稿状态的段。保存时仍有待确认的文字，两项的计数可能不同。两者都排除合并后消失的段。
- `--unpaced` 取消实时等待，测从开始推流到确认保存的吞吐量。`rtf` 是用时除以音频时长，越小越快。原速回放时请省略此参数。Linux 和 macOS 下 `process_peak_rss_mib` 包含本地测试客户端和服务进程自启动以来的内存峰值，不含单独运行的校正子进程。
- `first_draft_ms` 从开始播放计到首次非空草稿，包含开头的静音。`save_ms` 从请求保存计到收到最终回执。`send_lag_ms` 用于检查实际发包时间偏离计划的程度。这些计时排除模型加载、手机网络和界面绘制。`startup_ms` 单独记录初始化服务端和模型的时间。
- 配对报告的 `clips[].live` 逐段列出两版的时延。多段音频各自的第 95 百分位不能直接平均成整批的第 95 百分位。
- 可选的 `--include-events` 记录每次更新对应的音频结束采样点和时延。两版都开启且 PCM 校验值一致时，`clips[].live.paired` 只对齐结束采样点相同且唯一的更新。重复或未匹配的点单独计数。`median_delta_ms` 是每对更新的新版减旧版时延差的中位数，负值表示更快。
- `same_visible_drafts` 和 `same_first_corrections` 通过哈希比较实际收到的草稿和首次校正。文字、对应音频的起止采样点和更新顺序都一致时才为真。每个阶段各有一个哈希值，不含等待时间或会话 ID。
- 默认比较保存稿。加上 `--first-pass` 可以单独为用户看到的首次非空校正打分，防止后续复听掩盖初次识别的错误。两版都需要 `--include-first-pass`。首次结果按音频顺序拼接，遇到重叠区间或记录不全会停止这项评分。
- `--drafts` 为每段切段前的最后一份流式草稿打分。若切段后、首次校正前收到整段草稿，等待时间另记为 `refresh_ms`。两者都需要 `--include-drafts` 才能保留文字。
- `--budget-ms 1500` 比较每段切段后等待 1.5 秒的结果。按时收到首次校正就取首次校正，尚未收到就取当时最新的整段草稿或流式草稿。`on_time` 统计其中按时收到首次校正的段数。此项需要两次采集都加上 `--include-drafts --include-first-pass --include-events`，且两版切段一致。如果有流式草稿的时延超过所选等待时间，脚本会报错，以免使用当时尚未到达的文字。
- 脚本会逐个核对补丁版本，并检查服务端确认和识别的采样数、保存的 WAV 内容、TXT 和客户端全文。临时目录会在退出时清理。只测延迟时可省略 `--include-text`、`--include-drafts` 和 `--include-first-pass`，默认报告不含课堂文字。带文字的报告请保存在受保护的本地目录中。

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
│   ├── history.py           # 会话索引、权限、文稿版本、原声分段
│   ├── history_desktop.py   # 本机浏览服务
│   ├── desktop/             # 本机历史窗口
│   ├── requirements.txt     # Python 依赖
│   ├── models/              # 本地模型，不提交
│   └── recordings/          # WAV、TXT、会话状态与整理信息，不提交
├── config.example.json      # 公共配置模板
├── config.json              # 你的真实配置，不提交
├── 启动服务.bat             # Windows 启动脚本
├── 历史会话.command         # Mac 历史窗口，Windows 使用同名 .bat
├── 更新手机.command         # Mac 更新已安装的 iPhone 开发版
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

## 开源许可

项目源码使用 [MIT License](LICENSE)。

Sherpa-ONNX、FunASR、Qwen、PyTorch、MLX、qwen3-asr-mlx、antirez/qwen-asr、speech.cpp、Android 依赖及各模型权重分别遵循其原有许可。再分发模型或用于商业场景前，请查阅对应项目与模型页面的许可条款。
