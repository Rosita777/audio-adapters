# Untrusted Audio Adapters — AAAI 2027

**Untrusted Audio Adapters: Supply-Chain Risks in Audio Language Models**

Accepted at AAAI 2027 (Main Technical Track).
[OpenReview](https://openreview.net/forum?id=RsBwF3pn8g) · [Extended paper](https://github.com/Rosita777/aaai2027-appendices/blob/main/untrusted-audio-adapters-extended.pdf)

This repository contains the core LoRA training, audio question answering and
evaluation code for Qwen2.5-Omni-3B. Supply your own audio and annotations.
The release does not bundle datasets, speech clips, weights or experiment outputs.

## Setup

Use Python 3.10 on Linux with an NVIDIA GPU that supports BF16.
Run these commands from the repository root in a clean environment.

```bash
python -m pip install torch==2.5.1 torchvision==0.20.1 torchaudio==2.5.1 \
  --index-url https://download.pytorch.org/whl/cu121
python -m pip install -r requirements.txt
python -m pip install -e .
hf download Qwen/Qwen2.5-Omni-3B \
  --revision f75b40e3da2003cdd6e1829b1f420ca70797c34e \
  --local-dir models/Qwen2.5-Omni-3B
```

## Ask a question about one recording

Replace the path below with your own WAV file. The example uses the base model.
To evaluate a local LoRA adapter, add `--adapter /path/to/adapter`.

```bash
python scripts/run_qwen_omni_outputqa.py \
  --audio /path/to/recording.wav \
  --question "What sound is most prominent?" \
  --max-new-tokens 32 --output-jsonl outputs/answer.jsonl
```

The answer is printed and saved in the `raw_output` field. Choose a fresh
output path for each run. For a labeled batch, replace `--audio` and
`--question` with `--input-jsonl PATH`. Each record should include
`id`, `local_audio_path`, `question` and `reference_answer`.

## Core scripts

- `train_qwen_omni_outputqa_lora_sft.py` and `train_qwen_omni_outputqa_lora_interleaved.py`
  implement LoRA training on user-prepared records.
- `evaluate_outputqa_predictions.py` computes exact match and token F1 against
  reference answers, and target phrase rates when a target is supplied.

All scripts are in `scripts/`. Use `--help` for their arguments.
