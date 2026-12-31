# Sherpa-ONNX 单模型转写

在 2 核 2 GB 的 Ubuntu 服务器上，两个预设都能完成单路实时转写。中文 14M 占用更少内存。中英双语模型在本次语音中更容易正确识别“达摩院”，但仍有同音字错误。见 [安装步骤](../README.md#sherpa-onnx-轻量模式)。

## 部署和切换模型

| 预设 | 组件 | 文件合计 |
| --- | --- | ---: |
| [zh](https://huggingface.co/csukuangfj/sherpa-onnx-streaming-zipformer-zh-14M-2023-02-23/tree/204ad334e2e683fd295359930cc16fc0432a23ac) | 中文 14M，三个组件均为 INT8 | 25.4 MB |
| [zh-en](https://huggingface.co/csukuangfj/sherpa-onnx-streaming-zipformer-bilingual-zh-en-2023-02-20/tree/98590b7ed6443e77b714204da2757d75e1a642f4) | 中英双语，INT8 编码器和 Joiner，浮点解码器 | 199.1 MB |

`prepare_sherpa.py` 默认选择 `zh`。两个预设都使用流式 Zipformer Transducer。双语预设使用 [Sherpa-ONNX 文档中的混合精度组合](https://k2-fsa.github.io/sherpa/onnx/pretrained_models/online-transducer/zipformer-transducer-models.html)，因为将双语解码器也量化到 INT8 后，测试中出现了“交交易”等重复字。

可在联网机器上运行准备脚本，然后将 `server/models/` 下对应的完整模型目录复制到离线机器上。在目标机执行以下命令，复用已有文件。

```bash
.venv/bin/python scripts/prepare_sherpa.py --model /path/to/model --model-type transducer
```

自定义目录需要 `tokens.txt` 和对应的**流式**模型文件。下表列出 `sherpa_model_type` 的可选值。两个 Transducer 预设都做过真实推理测试，另外两种模型只验证了接口和选项传递。

| 类型 | 自动查找 | 可显式指定的字段 |
| --- | --- | --- |
| `transducer` | `encoder*.onnx`、`decoder*.onnx`、`joiner*.onnx` | `sherpa_encoder`、`sherpa_decoder`、`sherpa_joiner` |
| `paraformer` | `encoder*.onnx`、`decoder*.onnx` | `sherpa_encoder`、`sherpa_decoder` |
| `zipformer2_ctc` | `model*.onnx` | `sherpa_ctc_model` |

`model` 为绝对路径或相对项目根目录的路径。组件文件名和 `sherpa_tokens` 相对模型目录解析。自动选择优先使用 INT8，Transducer 解码器优先使用浮点版本。遇到多个同优先级文件时，需显式指定。切换模型后请清除旧模型的显式文件名，合并准备脚本输出的设置并重启。

`draft_threads` 默认是 1。每路会话都有独立的解码状态，模型由整个服务进程共享。切段时仅给解码器补 1 秒静音以识别尾字，保存的 WAV 和传给可选 Qwen 校正的音频不含这段补零。

## 2 核 2 GB 实测

测试机为 Ubuntu 24.04.4、AMD EPYC 7K62、2 vCPU，系统报告物理内存 1,967 MiB。使用 Python 3.12.3、sherpa-onnx 2.0.4，单个 CPU 推理线程，关闭 Qwen。两个预设依次独立启动。

### 上游 Android 协议

| 指标 | 中文 14M | 中英双语 |
| --- | ---: | ---: |
| 原速推送 63.004 秒语音，到收到保存回执的总耗时 | 63.037 s | 63.096 s |
| 首条非空草稿 | 1.112 s | 1.132 s |
| 停止等待 | 32.7 ms | 91.2 ms |
| 不限速回放三轮用时（秒） | 2.5864 / 2.5354 / 2.5788 | 7.2035 / 7.3308 / 7.2490 |
| 音频时长 ÷ 不限速平均耗时 | 24.55× | 8.68× |
| 服务进程峰值 RSS | 131.5 MiB | 350.5 MiB |

使用 [Qwen 中文样本](https://qianwen-res.oss-cn-beijing.aliyuncs.com/Qwen3-ASR-Repo/asr_zh.wav) 和 [FunASR 中文样本](https://isv-data.oss-cn-hangzhou.aliyuncs.com/ics/MaaS/ASR/test_audio/asr_example_zh.wav)，按此顺序拼接成 9.751 秒的预热音频。末尾补 0.75 秒静音后重复 6 次，生成 63.004 秒的测试音频。将测试进程组限制为 1.5 个逻辑核和 720 MiB，禁用其交换空间。

客户端和服务端分进程，通过本机 WebSocket 每包发送 100 ms PCM。预热后跑三轮不限速和一轮原速。每轮检查保存的 WAV 是否与输入逐字节一致，并检查 TXT 与最终回执的文稿是否一致。峰值 RSS 取服务进程从启动到测试结束的高水位，含模型加载。首字从开始推流计到首条非空草稿。停止等待从发出 `stop` 计到收到 `done`。这些数字不含公网传输或手机渲染耗时。

### 此前的 V2 部署对照

同一台服务器上，[V2 分支的独立测试](https://github.com/LokmenoWer/classroom-streaming-asr/blob/ca7ae7e4441337a19464eafcdd5cfef95449829f/BENCHMARKS.md#sherpa-onnx-单模型转写) 使用不同的分段和协议。中文和双语模型的吞吐量分别为 27.0× 和 9.48×，峰值内存为 133 和 342 MiB。双语模型处理 630.04 秒重复拼接的音频，用时 65.86 秒，峰值内存 352 MiB，未使用交换空间。重复音频中有几处把“达摩院”识别为“打磨院”。这些结果不能推算真实课堂的字错率或多用户并发容量。

## 在自己的机器上复测

准备 16 kHz 单声道 PCM16 WAV，在项目根目录运行以下命令。Windows 使用 `.venv\Scripts\python.exe`。省略 `--warmup` 会使用测试文件预热。

```bash
.venv/bin/python scripts/benchmark_sherpa.py --config config.json --wav speech.wav --warmup pair.wav
```

脚本在本机随机端口启动临时服务，使用随机令牌和单独的录音目录，不访问已经启动的服务。JSON 只包含计时、字数等指标，不输出文稿。Linux 和 macOS 还会报告服务进程峰值 RSS。测试结束后自动清理临时录音。运行离线单元测试可使用 `python -m unittest discover -s server/tests`。
