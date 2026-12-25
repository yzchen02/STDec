<div align="center">

# [NeurIPS 2026] STDec: Spatio-Temporal Stability Guided Decoding for dLLMs

[![arXiv](https://img.shields.io/badge/arXiv-2604.06330-b31b1b.svg)](https://arxiv.org/abs/2604.06330)
[![Project Page](https://img.shields.io/badge/Project-Page-green.svg)](https://yzchen02.github.io/STDec)
[![Venue](https://img.shields.io/badge/NeurIPS-2026-4b44ce.svg)](https://arxiv.org/abs/2604.06330)

</div>

Official implementation of **STDec** (*Spatio-Temporal Stability Guided Decoding for dLLMs*), a **training-free** and **cache-compatible** decoding framework that significantly accelerates Diffusion Large Language Models (dLLMs) across textual reasoning, code generation, and multimodal understanding benchmarks while preserving generation quality.

## News
- **[NeurIPS 2026]** Our paper **STDec** has been accepted to **NeurIPS 2026**!
- Code and evaluation scripts for **LLaDA-8B-Instruct**, **Dream-v0-Instruct-7B**, and **LaViDa-Reason** are released.

---

## Overview

<p align="center">
  <img src="assets/method.png" width="95%" alt="STDec Framework">
</p>

Instead of applying a rigid global confidence threshold to all masked tokens, **STDec** exploits the spatio-temporal regularities of iterative denoising to assign token-adaptive decoding thresholds in a training-free manner:

- **Spatial-Aware Decoding**: Aggregates neighboring decoded states to dynamically lower thresholds for masked tokens adjacent to already-decoded context.
- **Temporal-Aware Decoding**: Tracks prediction consistency across denoising steps and relaxes thresholds for tokens whose predicted IDs remain stable over consecutive steps.

---

## Main Results

<p align="center">
  <img src="assets/teaser.png" width="90%" alt="STDec Main Results">
</p>

STDec delivers substantial inference speedups across textual reasoning, code generation, and multimodal benchmarks (**LLaDA-8B-Instruct**, **Dream-v0-Instruct-7B**, and **LaViDa-Reason**) while maintaining comparable generation quality. For complete quantitative tables and ablations, please refer to the [paper](https://arxiv.org/abs/2604.06330) and [project page](https://yzchen02.github.io/STDec).

---

## Installation

A single Conda environment supports **LLaDA**, **Dream**, and **LaViDa** (requires a CUDA-capable NVIDIA GPU). Run from the repository root:

```bash
conda create -n stdec python=3.10 -y
conda activate stdec
pip install -r requirements.txt
```

---

## Model Checkpoints

Download all model checkpoints to the fixed local paths expected by the demo and evaluation scripts:

```bash
python scripts/download_models.py
```

To download weights for a single model family, pass `--model llada`, `--model dream`, or `--model lavida` (LaViDa automatically downloads its vision encoder as well):

```text
checkpoints/
├── LLaDA-8B-Instruct/           # GSAI-ML/LLaDA-8B-Instruct
├── Dream-v0-Instruct-7B/        # Dream-org/Dream-v0-Instruct-7B
├── lavida-llada-reason/         # hbXNov/lavida-llada-reason
└── siglip-so400m-patch14-384/   # google/siglip-so400m-patch14-384
```

All scripts resolve these paths automatically—no `.env` editing or manual path configuration is required.

---

## Quick Start (Generation Demo)

We provide standalone scripts at the repository root to directly run and compare generation speed and outputs without launching a full benchmark suite.

### LLaDA-8B-Instruct

```bash
# Run STDec decoding (default)
CUDA_VISIBLE_DEVICES=0 python llada_generate.py

# Compare Baseline vs. STDec side by side (latency, NFE, TPS, TPF, speedup)
CUDA_VISIBLE_DEVICES=0 python llada_generate.py --method compare

# Custom prompt and generation budget
CUDA_VISIBLE_DEVICES=0 python llada_generate.py \
    --prompt "Solve x^2 - 5x + 6 = 0 step by step." \
    --gen-length 256 --steps 256 --block-length 32
```

### Dream-v0-Instruct-7B

```bash
# Run STDec decoding (default)
CUDA_VISIBLE_DEVICES=0 python dream_generate.py

# Compare Baseline vs. STDec side by side
CUDA_VISIBLE_DEVICES=0 python dream_generate.py --method compare

# Custom prompt and generation budget
CUDA_VISIBLE_DEVICES=0 python dream_generate.py \
    --prompt "Write a Python function to check whether a number is prime." \
    --gen-length 256 --steps 256 --block-length 32
```

Both demo scripts automatically load from `checkpoints/` if present and otherwise fall back to the corresponding Hugging Face Hub repo ID (or any path passed via `--model-path`).

---

## Benchmark Evaluation

### Data Preparation

- **Text benchmarks (LLaDA & Dream)**: Place datasets under `data/` following the standard OpenCompass directory structure. GPQA uses `data/gpqa/gpqa_diamond.csv` (Diamond split), and MATH uses the 5,000-problem test split.
- **Vision benchmarks (LaViDa)**: Datasets are loaded automatically via `lmms-eval` task configs (`MathVision`, `MathVista`, `MathVerse`).
  - `mathvision_testmini` uses local rule-based scoring and requires no external API.
  - `mathvista_testmini_format` and `mathverse_testmini_vision_dominant` use an OpenAI-compatible Chat Completions endpoint configured via `OPENAI_API_URL` and `OPENAI_API_KEY` (or `LAVIDA_JUDGE_URL` / `LAVIDA_JUDGE_KEY` at the top of `scripts/eval_lavida.sh`).

### Running Evaluations

Activate the `stdec` environment and run the corresponding script from the repository root:

```bash
bash scripts/eval_llada.sh
bash scripts/eval_dream.sh
bash scripts/eval_lavida.sh
```

Each script runs all baseline benchmarks first and then evaluates STDec with identical checkpoints, datasets, and generation budgets:

| Model | Benchmark | Gen Length | Steps | Block Size | Metric |
| :--- | :--- | :---: | :---: | :---: | :--- |
| LLaDA / Dream | GPQA (Diamond) | 128 | 128 | 64 | Accuracy |
| LLaDA / Dream | GSM8K | 256 | 256 | 32 | Accuracy |
| LLaDA / Dream | HumanEval | 512 | 512 | 32 | Pass@1 |
| LLaDA / Dream | MATH | 512 | 512 | 64 | Accuracy |
| LLaDA / Dream | MBPP | 512 | 512 | 32 | Pass@1 |
| LaViDa-Reason | MathVista / MathVision / MathVerse | 512 | 512 | 512 | Accuracy |

To run a subset of benchmarks or adjust parameters, edit the corresponding command lines in `scripts/eval_*.sh` (comment out unwanted lines with `#`).

---

## Repository Structure

```text
.
├── llada_generate.py      # Standalone LLaDA-8B-Instruct STDec demo
├── dream_generate.py      # Standalone Dream-v0-Instruct-7B STDec demo
├── assets/                # Paper figures used in README
├── models/                # Core STDec implementations (LLaDA, Dream, LaViDa, Gaussian smoothing, metrics)
├── configs/               # OpenCompass task configs for LLaDA and Dream
├── evaluation/            # Reduced OpenCompass and lmms-eval evaluation backends
├── scripts/               # Checkpoint downloader and unified benchmark evaluation scripts
└── requirements.txt       # Shared Python 3.10 runtime dependencies
```

---

## Citation

If you find STDec helpful in your research, please consider citing our paper:

```bibtex
@misc{chen2026stdec,
  title         = {STDec: Spatio-Temporal Stability Guided Decoding for dLLMs},
  author        = {Yuzhe Chen and Jiale Cao and Xuyang Liu and Jin Xie and Aiping Yang and Yanwei Pang},
  year          = {2026},
  eprint        = {2604.06330},
  archivePrefix = {arXiv},
  primaryClass  = {cs.CL},
  url           = {https://arxiv.org/abs/2604.06330}
}
```

---

## Acknowledgements

This codebase is built upon and inspired by [LLaDA](https://github.com/ML-GSAI/LLaDA), [Dream](https://github.com/HKUNLP/Dream), [Fast-dLLM](https://github.com/NVlabs/Fast-dLLM), [LaViDa](https://github.com/jacklishufan/LaViDa), [OpenCompass](https://github.com/open-compass/opencompass), [lmms-eval](https://github.com/EvolvingLMMs-Lab/lmms-eval), and [dKV-Cache](https://github.com/horseee/dKV-Cache). We sincerely thank the authors of these open-source projects.
