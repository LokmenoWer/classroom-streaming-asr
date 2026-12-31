# 纯 CPU 校正后端

在 Apple M5 上处理同一批 90 秒课堂录音，antirez 0.6B 的两轮平均校正耗时比官方 PyTorch 0.6B 低约 44%，speech.cpp 0.6B Q8_0 低约 36%。后者的权重文件最小，约 0.84 GB。参见 [Windows 和 Linux 部署方法](README.md#无-gpu-的-windows-和-linux-服务器)。

**本次仅测试 Qwen 校正后端。** 未测量此仓库的端到端延迟，也未在 Windows 或 Linux 服务器上实测。服务器的 CPU 指令集、内存带宽和可用线程数都会影响结果。

| 后端 | 权重文件 | 第一轮 | 第二轮 | 第一轮推理进程峰值 RSS |
| --- | ---: | ---: | ---: | ---: |
| 官方 PyTorch 0.6B，CPU FP32 | 1.88 GB | 16.31 s | 16.14 s | 6.30 GB |
| antirez 0.6B，BF16 权重 | 1.88 GB | 9.15 s | 9.12 s | 2.85 GB |
| speech.cpp 0.6B，Q8_0 | 0.84 GB | 10.33 s | 10.31 s | 1.24 GB |
| speech.cpp 1.7B，Q8_0 | 2.18 GB | 22.46 s | 22.61 s | 2.58 GB |

测试机为 Apple M5、24 GB 内存，使用 Python 3.11、PyTorch 2.6.0、qwen-asr 0.0.6、[antirez 9246942](https://github.com/antirez/qwen-asr/tree/924694251d9e0f18e5d86bbd06aa3ab5f870002d) 和 [speech.cpp 0.20.3](https://github.com/nyosegawa/speech.cpp/releases/tag/v0.20.3)。各方案都指定 CPU 和 4 个推理线程，使用相同课堂提示词并自动识别语言。

每轮启动一次进程，用 3 秒语音预热，再按相同顺序处理 6 段各 15 秒的录音。计时包含进程间传输，排除模型加载和预热。测试没有运行 Paraformer，也没有给 speech.cpp 传草稿。各后端输出的文字和长度可能不同，本表未评估识别准确率。

峰值 RSS 取自 macOS `getrusage`，包括文件映射。官方实现统计 Python 进程，两个原生后端统计校正子进程，调用它们的 Python 进程另占约 0.05 GB。部署时还需为草稿模型、服务和并发音频预留内存。

## 在目标服务器复测

在项目根目录准备单声道、16 kHz、PCM16 的 WAV 文件。把示例文件名换成自己的录音。`--warmup` 取预热文件的前 3 秒，其他文件各取前 15 秒。脚本仅输出计时和设备信息，不输出文稿。

```bat
.venv\Scripts\python.exe scripts\benchmark_cpu.py --config config.json --threads 4 --warmup warm.wav a.wav b.wav c.wav d.wav e.wav f.wav
```

Linux 使用 `.venv/bin/python scripts/benchmark_cpu.py`，参数相同。比较不同后端时，为每个后端分别准备配置并用 `--config` 指定。若要复测官方 0.6B 基线，还需安装 `server/requirements.txt` 中的 Python 版 Qwen 依赖，并将 `qwen_backend` 设为 `pytorch`，`qwen_model` 指向官方 0.6B 模型目录。

`load_sec` 是模型加载时间，`inference_sec` 是计时片段的推理总耗时，`clip_sec` 列出各段耗时。`rtf` 为推理总耗时除以音频总时长，越小越快。
