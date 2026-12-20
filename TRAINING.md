# Reconstructing the experiment

Use a fresh checkout. The CPU audit in the [README](README.md) is independent of these steps. The training pipeline targets Linux with Python 3.12 and one CUDA GPU. The original run used PyTorch 2.8.0+cu128, driver 580.76.05 and 24 GB VRAM. Allow sufficient disk for the base model, optimizer states and multiple checkpoints.

## 1. Reconstruct code and QA without a GPU

```bash
git clone https://github.com/IvanXie416/VTV-LLM.git upstream
git -C upstream checkout --detach 31b9e090adfa880b5f21f121cfb82a8e35f9c566
python prepare.py
```

This runs the upstream template generator on stored choices. Each TSV row contains a question key, attribute, direction and the ordered video basenames. Empty fields are intentional. The script checks the two edited source hashes and all four QA files against the [original audit](spec/data-audit.json), including the original CRLF serialization. Generated files stay untracked.

## 2. Install dependencies and obtain assets

```bash
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install torch==2.8.0 torchvision==0.23.0 --index-url https://download.pytorch.org/whl/cu128
python -m pip install -r requirements.txt
```

Download from the publishers under their respective terms.

| Provider | Local layout |
|---|---|
| [Ivan416/VBTS_video](https://huggingface.co/datasets/Ivan416/VBTS_video) | Extract 1,500 MP4s directly into `videos/`. See [filenames and digests](spec/videos.tsv). |
| [Ivan416/VBTS_video_encoder](https://huggingface.co/Ivan416/VBTS_video_encoder) | `models/vbts_encoder/vbts_encoder.pt` |
| [Qwen/Qwen2.5-7B](https://huggingface.co/Qwen/Qwen2.5-7B/tree/d149729398750b98c0af14eb82c78cfe92750796) | Place files listed in [the revision manifest](spec/base-model-reference.json) under `models/Qwen2.5-7B/`. Use the base model. |

```bash
python verify_assets.py
python -m unittest discover -s training -v
```

The verifier writes the base model reference only after checking the required files. Use `--skip-base` for a tactile-only check.

## 3. Train, evaluate and query

```bash
export PYTHONHASHSEED=0
python training/run_pipeline.py
python training/evaluate_selected.py
BUNDLE=$(python -c "import json; print(json.load(open('results/model-selection.json'))['bundle'])")
python training/infer_server.py --bundle "$BUNDLE" --video videos/yogamat_11.mp4
```

The first command after the export launches GPU training, including interrupted smoke runs, two full stages and evaluation. It can incur GPU charges. Results, checkpoints and logs are local. Running the same pipeline again reuses completed phases and attempts to resume from a validated bundle. Use a separate checkout for independent experiments.

The released runner automates the original validation selection step and always fills in Stage 2 comparisons. Stage 3 test generations can be written before selection, but the selection uses only validation TFA. Read `results/metric-summary.json` for Stage 3 and `results/selected-model-metrics.json` for the Stage 2 comparison. The inference example is a training object.

The published CPU audit, source reconstruction, QA digests and tactile files were checked separately. The packaged GPU workflow has not been retrained end to end after packaging. Scores can vary across hardware and kernels.
