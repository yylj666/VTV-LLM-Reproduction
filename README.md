# VTV-LLM on a single 24 GB GPU

**An unofficial reproduction of visuo-tactile video question answering with Qwen2.5-7B**

[Paper](https://arxiv.org/abs/2505.22566) · [Authors’ implementation](https://github.com/IvanXie416/VTV-LLM/tree/31b9e090adfa880b5f21f121cfb82a8e35f9c566) · [中文实验记录](REPORT.zh-CN.md) · [Training guide](TRAINING.md) · [Generations](evidence/predictions.jsonl)

Can a model describe an unfamiliar surface from touch, or is it relying on common answers? This project adapts the last two stages of VTV-LLM to one RTX 4090 D. It records the training trajectory and compares intact, zeroed and mismatched tactile videos on identical validation questions.

![TFA accuracy across stages and video controls](evidence/controls.svg)

**Key finding.** On the test split, Stage 3 matches 326 of 500 attribute labels but gets all four right on only 14 of 125 questions. On validation, Stage 3 actually scores higher with zeroed pixels than intact video. With zeroed pixels, each stage emits a single repeated sentence across all 50 questions. The ranking changes across small object sets. These results motivate a closer look at answer priors and object coverage.

## Verify the results in seconds

Python 3.11+ with the standard library is enough. Run from the repository root.

```bash
python audit.py
python -m unittest discover -s training -p test_scoring.py -v
```

The [audit](audit.py) checks the object split and QA plans, pairs each intervention with its original target, re-scores 1,600 saved generations and prints per-object test scores. It does not run a language model. The JSONL retains generated text and scoring targets, with paths reduced to filenames. For mismatched trials the filename identifies the **target** question, not the substituted video.

## What was changed

- **Training.** Reused the authors’ frozen video encoder. Trained the projector and full input embedding matrix in both stages, adding rank-128 query/key LoRA in Stage 3. NF4 double quantization, BF16, activation checkpointing and 8-bit AdamW kept peak allocated memory below 18 GiB.
- **Recovery.** Saved the projector, embeddings, added output rows, adapter where applicable, and optimizer/RNG states. A [Stage 3 smoke checkpoint](evidence/recovery-verification-stage3.json) passed restoration checks. A [separate inference probe](spec/stage3-inference-recovery.json) matched the saved logit slice exactly.
- **Evaluation.** Frozen 90/5/5 object split for downstream training, validation and test. Each stage uses 10,000 QA examples and 625 updates. Rule scoring counts ambiguous answers as failures. [Stage 2 was selected on validation](evidence/model-selection.json) before test scoring.

| Split | Stage | TFA attribute | All four | SFD | SOI | OSC |
|---|---|---:|---:|---:|---:|---:|
| Validation, 200 QA | 2 | 59.0% | 10.0% | 56.0% | 70.0% | 10.0% |
| Validation, 200 QA | 3 | 40.5% | 2.0% | 58.0% | 58.0% | 16.0% |
| Test, 500 QA | 2 | 55.2% | 12.8% | 55.2% | 53.6% | 23.2% |
| Test, 500 QA | 3 | 65.2% | 11.2% | 74.4% | 52.8% | 40.0% |

Each task has 50 validation and 125 test questions. TFA covers hardness, protrusion, elasticity and friction. SFD compares surfaces, SOI selects a surface and OSC maps objects to videos. The last three columns score only the final conclusion.

## Scope and limitations

The [paper, §§3–4](https://arxiv.org/pdf/2505.22566) reports five tasks including scenario analysis, 600 test QA and averages over three trials. This single-seed run covers four tasks using a local split. It skips encoder pretraining. Exposure of held-out objects during upstream pretraining is unknown. Repeated questions over five objects cannot establish broad generalization. Labels are discrete descriptions, not calibrated forces. No robot action policy was trained.

## Source and data provenance

The upstream commit has no top-level license file. This repository distributes the adaptation scripts, a [line edit plan](spec/edits.json), experiment indices and results. [prepare.py](prepare.py) reconstructs the two edited modules and QA pools locally from the authors’ pinned checkout. Source videos, checkpoints and third-party code remain with their respective providers. Check the providers’ terms before reuse.

## Citation

Please credit the original research when building on VTV-LLM.

```bibtex
@article{xie2025universal,
  title={Universal Visuo-Tactile Video Understanding for Embodied Interaction},
  author={Xie, Yifan and Li, Mingyang and Li, Shoujie and Li, Xingting and Chen, Guangyu and Ma, Fei and Yu, Fei Richard and Ding, Wenbo},
  journal={arXiv preprint arXiv:2505.22566},
  year={2025}
}
```
