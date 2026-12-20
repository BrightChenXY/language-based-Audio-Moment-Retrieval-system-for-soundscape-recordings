# Language-Based Audio Moment Retrieval for Soundscape Recordings

**English** · [简体中文](README.zh-CN.md)　|　YouTube demo (coming soon) · [Releases](https://github.com/BrightChenXY/language-based-Audio-Moment-Retrieval-system-for-soundscape-recordings/releases)
<!-- Replace the demo placeholder with [Watch the demo on YouTube](VIDEO_URL). -->

**Xingyu Chen**

Search a field recording by describing a sound. Try `birds calling over running water`. The Gradio demo ranks up to five time intervals. Select one to hear the excerpt, or change the query to search the same audio again.

## How it works

The system builds on [Lighthouse](lighthouse/README.md). CLAP encodes the recording and the text query. QD-DETR predicts the start, end and relevance score of each interval. The demo reuses audio features across queries.

For long recordings, the preprocessing tools split audio into windows, align annotations to each window and group repeated events by label. The corrected Vogelinsel split keeps source recordings separate across training and validation. Only training uses augmented audio.

## Vogelinsel results

Validation on 1,253 queries from the corrected split. All values are percentages. Bold marks the best score among these three QD-DETR checkpoints.

| Model | R1@0.5 | R1@0.7 | mAP | mAP@0.5 | mAP@0.75 |
| :--- | ---: | ---: | ---: | ---: | ---: |
| Fine-tuned baseline (original queries, no audio augmentation) | 45.89 | 29.13 | 25.98 | 44.77 | 25.86 |
| Pitch/SNR | **58.02** | **35.59** | 30.87 | **56.26** | 29.52 |
| Tiny-IR | 56.74 | 34.88 | **31.15** | 55.46 | **30.95** |

**Pitch/SNR** and **Tiny-IR** improve R1@0.5 over the baseline by 12.13 and 10.85 percentage points, respectively. Tiny-IR leads on mAP. R1@0.5 counts queries whose top prediction overlaps a ground-truth interval with temporal IoU ≥ 0.5. mAP averages precision across queries and IoU thresholds from 0.50 to 0.95 in steps of 0.05.

## Clotho-Moment results

Both models were evaluated on the Clotho-Moment validation set. Scores are percentages and should be compared only within this table.

| Model | R1@0.5 | R1@0.7 | mAP | mAP@0.5 | mAP@0.75 |
| :--- | ---: | ---: | ---: | ---: | ---: |
| QD-DETR baseline | 72.08 | 58.46 | 54.86 | 81.64 | 59.15 |
| Fine-tuned QD-DETR | **85.99** | **79.22** | **75.16** | **90.86** | **80.06** |

Fine-tuning improved R1@0.7 by **20.76 percentage points**. To reproduce the model selection, use `qd-detr-clap-clotho-moment-finetuned.ckpt` (epoch 20).

## Run locally

Suggested CPU setup for Linux or WSL with Git, Python 3.10 (including venv), FFmpeg and wget. The first run needs internet access. Run from `lighthouse/` so model paths resolve.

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

Open the local URL printed by Gradio. Upload a short WAV, wait for **Finished audio processing!**, enter an English query and click **Retrieve moment**. Select a result to play it.

The default demo downloads a [Clotho-Moment checkpoint](https://zenodo.org/records/13961029). To use a fine-tuned model, stop the demo and supply a trusted local checkpoint from the corresponding experiment.

Download your chosen checkpoint from [Releases](https://github.com/BrightChenXY/language-based-Audio-Moment-Retrieval-system-for-soundscape-recordings/releases) when available. Put it in `gradio_demo/weights/`. This example uses Pitch/SNR.

```bash
python gradio_demo/amr_demo.py --model_path gradio_demo/weights/qd-detr-clap-vogelinsel-pitch-snr.ckpt --device cpu
```

Keep the demo local. Sessions share the current upload. The interface processes one file at a time and does not merge predictions across overlapping windows.

## Repository guide

| Path | Purpose |
| --- | --- |
| [Preprocess](Preprocess/) | Windowing, annotation correction, augmentation and query variants |
| [Lighthouse wrapper](Lighthouse-Wrapper-for-Audio-Moment-Retrieval/) | Clotho-Moment generation, CLAP features and zero-shot sound event evaluation |
| [Predictor](lighthouse/lighthouse/models.py) | Audio encoding and ranked retrieval |
| [Dataset presets](lighthouse/configs/dataset/) | Data paths and experiment settings |
| [Training and evaluation](lighthouse/training/) | Training, post-processing and metrics |

To prepare the corrected split, start with the [dataset builder](Preprocess/build_vogelinsel_corrected_dataset.py) and [YAML preset](lighthouse/configs/dataset/vogelinsel_corrected.yml). Supply the recordings, manifests and features referenced by your configuration. WAV, FLAC and NPZ files are ignored by default.
