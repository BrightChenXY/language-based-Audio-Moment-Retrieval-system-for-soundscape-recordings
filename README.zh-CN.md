# 基于自然语言的声景录音片段检索

[English](README.md) · **简体中文**　|　YouTube 演示（待上线） · [版本发布](https://github.com/BrightChenXY/language-based-Audio-Moment-Retrieval-system-for-soundscape-recordings/releases)
<!-- 将演示占位文字替换为 [观看 YouTube 演示](VIDEO_URL)。 -->

**Xingyu Chen**

用一句话在野外录音中找到目标声音。例如，输入 `birds calling over running water`（流水声中的鸟鸣），Gradio 会按相关性列出最多五个时间段。点击结果即可试听，也可以更换查询，继续搜索同一段录音。

## 工作原理

系统基于 [Lighthouse](lighthouse/README.md) 构建。CLAP 分别编码音频和文本，QD-DETR 根据查询预测每个片段的起止时间和相关性得分。更换查询时，演示程序会复用已提取的音频特征。

预处理工具将长录音切分为短窗口，校准每个窗口内的标注时间，并按标签归组重复出现的声音事件。修正版 Vogelinsel 按原始录音划分训练集和验证集，仅对训练音频做数据增强。

## Vogelinsel 实验结果

下表基于修正版验证集的 1,253 条查询，指标单位均为百分比。粗体标出三个 QD-DETR 权重中的各项最高分。

| 模型 | R1@0.5 | R1@0.7 | mAP | mAP@0.5 | mAP@0.75 |
| :--- | ---: | ---: | ---: | ---: | ---: |
| 微调基线（原始查询、无音频增强） | 45.89 | 29.13 | 25.98 | 44.77 | 25.86 |
| Pitch/SNR | **58.02** | **35.59** | 30.87 | **56.26** | 29.52 |
| Tiny-IR | 56.74 | 34.88 | **31.15** | 55.46 | **30.95** |

**Pitch/SNR** 和 **Tiny-IR** 的 R1@0.5 分别比基线提高 12.13 和 10.85 个百分点。Tiny-IR 的 mAP 最高。R1@0.5 表示排名第一的预测片段与任一标注片段的时间交并比（IoU）达到 0.5 的查询占比。mAP 汇总所有查询的平均精度，IoU 阈值从 0.50 到 0.95，步长为 0.05。

## Clotho-Moment 实验结果

两个模型均在 Clotho-Moment 验证集上评估。各项指标均为百分比，仅适合在本表内比较。

| 模型 | R1@0.5 | R1@0.7 | mAP | mAP@0.5 | mAP@0.75 |
| :--- | ---: | ---: | ---: | ---: | ---: |
| QD-DETR 基线 | 72.08 | 58.46 | 54.86 | 81.64 | 59.15 |
| 微调后的 QD-DETR | **85.99** | **79.22** | **75.16** | **90.86** | **80.06** |

微调后，R1@0.7 提高了 **20.76 个百分点**。对应权重为 `qd-detr-clap-clotho-moment-finetuned.ckpt`（epoch 20）。

## 本地运行

以下为 Linux 或 WSL 下的 CPU 安装示例。请先安装 Git、Python 3.10（含 venv）、FFmpeg 和 wget。首次运行需要联网。请在 `lighthouse/` 目录启动程序，以便正确解析权重路径。

```bash
git clone https://github.com/BrightChenXY/language-based-Audio-Moment-Retrieval-system-for-soundscape-recordings.git amr
cd amr/lighthouse
python3.10 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
python -m pip install torch==2.1.0 torchvision==0.16.0 torchaudio==2.1.0 --index-url https://download.pytorch.org/whl/cpu
python -m pip install -e . "gradio==6.5.1" "huggingface-hub==0.36.1" "msclap==1.3.4" "transformers==4.51.3" "numpy==1.23.5"
python -m pip check
python gradio_demo/amr_demo.py
```

打开 Gradio 输出的本地地址，上传一段较短的 WAV 录音。看到 **Finished audio processing!** 后，输入英文描述，点击 **Retrieve moment**，再选择检索结果试听。

默认启动会下载 [Clotho-Moment 权重](https://zenodo.org/records/13961029)。如需切换到微调模型，请先停止服务，再指定对应实验中来源可信的本地权重。

权重发布后，可从 [Releases](https://github.com/BrightChenXY/language-based-Audio-Moment-Retrieval-system-for-soundscape-recordings/releases) 下载并放入 `gradio_demo/weights/`。以下以 Pitch/SNR 为例。

```bash
python gradio_demo/amr_demo.py --model_path gradio_demo/weights/qd-detr-clap-vogelinsel-pitch-snr.ckpt --device cpu
```

请仅在本地使用。各会话共享当前上传的音频。演示程序一次处理一个文件，无法自动合并长录音中多个重叠窗口的预测结果。

## 仓库导航

| 路径 | 用途 |
| --- | --- |
| [预处理](Preprocess/) | 录音切分、标注校正、数据增强与查询改写 |
| [Lighthouse 封装工具](Lighthouse-Wrapper-for-Audio-Moment-Retrieval/) | 生成 Clotho-Moment 数据、提取 CLAP 特征及评估零样本声音事件检测 |
| [预测接口](lighthouse/lighthouse/models.py) | 音频编码与片段检索排序 |
| [数据集配置](lighthouse/configs/dataset/) | 数据路径和实验设置 |
| [训练与评估](lighthouse/training/) | 模型训练、后处理与指标计算 |

准备修正版数据集时，请从[数据集构建脚本](Preprocess/build_vogelinsel_corrected_dataset.py)和 [YAML 配置](lighthouse/configs/dataset/vogelinsel_corrected.yml)开始，按配置提供录音、清单和特征文件。仓库默认忽略 WAV、FLAC 和 NPZ 文件。
