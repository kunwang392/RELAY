# RELAY: Selective Self-Distillation with Adaptive Hand-off for Rubric-Based Reinforcement Learning

[**arXiv:2610.17623**](https://arxiv.org/abs/2610.17623) ·
[Paper (PDF)](https://arxiv.org/pdf/2610.17623) ·
[Results](#results) · [Quick start](#quick-start) · [Training](#training) ·
[Evaluation](#evaluation) · [Citation](#citation)

Kunwang Zheng<sup>1,∗</sup>, Xinyu Sun<sup>2,∗</sup>, Yu Cao<sup>3</sup>,
Shuocheng Li<sup>3</sup>, Lei Cheng<sup>3</sup>, Ying Liu<sup>3</sup>,
Qilong Zhang<sup>3</sup>, Jinlong Chen<sup>3</sup>, Hua Yang<sup>3</sup>,
Qianglong Chen<sup>3,†</sup>

<sup>1</sup> University of Science and Technology of China (USTC) ·
<sup>2</sup> Fudan University · <sup>3</sup> Alibaba Group<br>
<sup>∗</sup> Equal contribution · <sup>†</sup> Corresponding author

## Overview

**RELAY combines GRPO with selective on-policy self-distillation for LLM post-training.**
A frozen copy of the initial model sees the rubric as privileged context and
teaches the student on selected responses. When the distillation loss plateaus,
training continues with GRPO alone.

On **RaR-Medicine**, RELAY improves over GRPO by **4.62 points** on Qwen3-1.7B
and **6.02 points** on Qwen3-4B. [See results across five benchmarks](#results).

## How RELAY works

Two answers can earn the same total reward while missing different rubric
criteria. If every answer in a group ties, Group Relative Policy Optimization
(GRPO) gives them all zero advantage. A teacher that sees the individual
criteria can still provide a learning signal for each token.

![RELAY first adds a rubric-aware teacher to GRPO, then switches to GRPO alone once the distillation loss plateaus.](docs/figures/relay_overview.png)

1. **Which responses get a teacher?** During Stage 1, RELAY adds token-level
   supervision to responses with positive advantage and to low-scoring responses
   with near-zero advantage. This [selection rule](roll/utils/grpo_opsd.py)
   leaves the GRPO advantages and loss mask unchanged.
2. **When does the teacher stop?** RELAY tracks the forward KL divergence on
   selected tokens. The [training loop](roll/pipeline/rlvr/rlvr_pipeline.py)
   switches to GRPO alone for Stage 2 once progress slows. The adaptive teacher retirement
   rule triggered between steps 122 and 171 across the four model and domain combinations.

## Quick start

From the repository root, preview the [training configuration](configs/relay.yaml)
with Python 3.10. This runs on a CPU without datasets, model weights, or API keys.

```bash
python -m venv .venv && source .venv/bin/activate
python -m pip install omegaconf==2.3.0
bash run.sh --model 1.7b --domain medicine --print-config
```

Use `--model 4b` or `--domain science` to inspect the other settings.
For training, follow [Installation](#installation), prepare your [data](#data),
and configure a [rubric judge](#judge-endpoint). This official implementation
includes training and evaluation code. Datasets, model weights, checkpoints,
and experiment logs are not bundled.

---

## Results

Each score averages three evaluations with fresh responses judged by GPT-5.1.
The medicine and science columns use separately trained models. Aggregate is
the unweighted mean across all five benchmarks. **Bold** marks the best score
for each model size.

| Model | Method | RaR-Med. | HealthBench | LLMEval-Med | RaR-Sci. | ResearchQA | Aggregate |
|:---|:---|---:|---:|---:|---:|---:|---:|
| Qwen3-1.7B | Base | 34.87 | 21.91 | 54.11 | 47.79 | 43.54 | 40.44 |
| Qwen3-1.7B | + OPSD | 40.20 | 18.79 | 55.71 | 49.25 | 45.31 | 41.85 |
| Qwen3-1.7B | + GRPO | 42.15 | 23.87 | 56.28 | 52.79 | 51.11 | 45.24 |
| Qwen3-1.7B | + CriPO | 42.37 | 27.97 | 54.99 | 55.79 | **60.58** | 48.34 |
| Qwen3-1.7B | **+ RELAY** | **46.77** | **29.31** | **57.51** | **57.00** | 59.73 | **50.06** |
| Qwen3-4B | Base | 48.56 | 33.82 | 63.18 | 62.60 | 51.85 | 52.00 |
| Qwen3-4B | + OPSD | 56.13 | 29.17 | 66.21 | 63.29 | 52.89 | 53.54 |
| Qwen3-4B | + GRPO | 58.41 | 39.53 | 68.01 | 68.36 | 63.19 | 59.50 |
| Qwen3-4B | + CriPO | 59.67 | 41.93 | 67.77 | 66.17 | 63.95 | 59.90 |
| Qwen3-4B | **+ RELAY** | **64.43** | **42.63** | **69.14** | **69.80** | **65.79** | **62.36** |

![Forward KL divergence on selected tokens for Qwen3-1.7B and Qwen3-4B in medicine and science. Vertical lines mark teacher retirement.](docs/figures/fkl_traces.png)

Vertical lines mark the switch to GRPO alone. The detector uses the same
settings in all four runs, calibrated once on Qwen3-1.7B in medicine.

---

## Installation

Training requires Linux, Python 3.10, CUDA 12, and one node with **8 GPUs**
(TP=4, DP=2, BF16). Skip the first line if the quick start environment is active.

```bash
python -m venv .venv && source .venv/bin/activate
python -m pip install --upgrade pip setuptools wheel packaging ninja
python -m pip install torch==2.8.0 torchvision==0.23.0 torchaudio==2.8.0
python -m pip install -r requirements.txt
python -m pip install --no-build-isolation -r requirements-kernels.txt
python -m pip install --no-deps -e ./mcore_adapter -e .
```

---

## Data

Prepare your own parquet files with the columns `id`, `messages`,
`prompt_str`, `tag` (`rubric_opsd_train` for training, `rubric_eval` or
`rar_science_eval` for validation), `rubrics_str`, `rubric_weights`,
`rubric_count`, and `ground_truth`. Rubric headers must match their weights,
e.g. `1. [POSITIVE REQUIREMENT, weight=+5] ...`. Datasets are not downloaded
or redistributed; use the official splits.

---

## Judge endpoint

An OpenAI-compatible rubric judge is required:

```bash
export RUBRIC_JUDGE_API_BASE=http://localhost:8000/v1
export RUBRIC_JUDGE_MODEL=your-judge-model
export RUBRIC_JUDGE_API_KEY=EMPTY  # replace privately if needed
```

---

## Training

```bash
# Train on your files.
bash run.sh --model 1.7b --domain medicine \
  --train-file /path/to/medicine_train.parquet \
  --validation-file /path/to/medicine_validation.parquet \
  --output-dir ./output/medicine_1p7b
```

`--model 4b` and `--domain science` select the other settings; `--model-path`
accepts local weights. Extra `key=value` arguments override the YAML, e.g.
`resume_from_checkpoint=/path/to/checkpoint-149`. Defaults: 400 rollout
iterations of 64 prompts × 8 responses; selection threshold Q30 with EMA
rate 0.1; distillation coefficient 0.01; plateau rule W=20, relative decrease
<0.05, patience 5.

Export Megatron checkpoints to Hugging Face format:

```bash
python mcore_adapter/tools/convert.py \
  --checkpoint_path /path/to/checkpoint_dir --output_path ./exported_model --bf16
```

---

## Evaluation

```bash
export GPT_EVAL_API_KEY=YOUR_PRIVATE_KEY

python evaluate.py run --model-path ./exported_medicine --model-size 1.7b \
  --domain medicine --rar-medicine /path/to/medicine_test.parquet \
  --healthbench /path/to/healthbench_500.parquet \
  --llmeval-med /path/to/llmeval_med.parquet --output-dir ./eval/medicine_1p7b

python evaluate.py run --model-path ./exported_science --model-size 1.7b \
  --domain science --rar-science /path/to/science_test.parquet \
  --researchqa /path/to/researchqa.parquet --output-dir ./eval/science_1p7b

python evaluate.py aggregate ./eval/medicine_1p7b/summary.json \
  ./eval/science_1p7b/summary.json --output ./eval/aggregate_1p7b.json
```

Each benchmark uses three fresh generations with distinct, reproducible seeds,
temperature 0.7, and a 5120-token limit. Summaries report the mean and standard
deviation of the GPT-5.1 scores. The required external test files are 2242 RaR-Medicine,
2292 RaR-Science, the fixed 500-question HealthBench subset, 776 ResearchQA,
and 571 LLMEval-Med rows; counts and IDs are checked. Retry failed judgments
only, without regenerating answers:

```bash
python evaluate.py judge --run-dir ./eval/medicine_1p7b
```

---

## Structure

```
RELAY/
|-- roll/           ROLL runtime: selection, threshold EMA, plateau rule, training loop, rewards
|-- mcore_adapter/  required Megatron model/checkpoint adapter
|-- configs/        flattened RELAY configuration
|-- scripts/        package checks
|-- tests/          CPU tests
|-- docs/figures/   figures used in this README
|-- evaluate.py     final evaluation entry point
|-- train.py        training entry point
`-- run.sh          training launcher
```

---

## Checks

```bash
python -m pip install -r requirements-test.txt
python -m pytest
```

Run `python scripts/check_package.py` to [audit a source bundle](scripts/check_package.py).
In a Git checkout, the audit also flags the `.git` directory and both PNG
figures in this README.

---

## Citation

If you use RELAY, please cite the [arXiv preprint](https://arxiv.org/abs/2610.17623).
The BibTeX entry follows the arXiv record. The [v3 PDF](https://arxiv.org/pdf/2610.17623v3)
uses *Adaptive Teacher Retirement* in place of *Adaptive Hand-off* in the title.

```bibtex
@misc{zheng2026relayselectiveselfdistillationadaptive,
  title         = {{RELAY}: Selective Self-Distillation with Adaptive Hand-off for Rubric-Based Reinforcement Learning},
  author        = {Kunwang Zheng and Xinyu Sun and Yu Cao and Shuocheng Li and Lei Cheng and
                   Ying Liu and Qilong Zhang and Jinlong Chen and Hua Yang and Qianglong Chen},
  year          = {2026},
  eprint        = {2610.17623},
  archivePrefix = {arXiv},
  primaryClass  = {cs.LG},
  url           = {https://arxiv.org/abs/2610.17623}
}
```

---

## License

RELAY is released under the [Apache License 2.0](LICENSE). Upstream ROLL and
adapter attribution is retained in the source files.
