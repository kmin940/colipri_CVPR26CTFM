# COLIPRI for CVPR 2026 CT FM Challenge — Task 1 (LP)

Docker submission package for the [CVPR 2026 Foundation Models for 3D CT Challenge](https://www.codabench.org/competitions/12650/)
using [COLIPRI-CRM](https://huggingface.co/microsoft/colipri) (Microsoft Health Futures) as a
frozen 3D CT feature extractor.

Same I/O contract as the Merlin package: the container is dataset-agnostic, any folder of
`.nii.gz` scans is accepted, binary foreground masks are used when present, and one `.h5`
is written per case (dataset key `y_hat`).

The `model.safetensors` checkpoint is **baked into the image** and loaded from disk, so the
container runs with `--network none`.

## Get the image

```bash
bash build_docker.sh
# → colipri_lp:latest (8.8 GB) and ./colipri_lp.tar.gz (5.1 GB)
```

The build stages the COLIPRI package source (`../../src`), the checkpoint
(`../../model.safetensors`) and the extraction scripts into a temporary context.
Override with `IMAGE_NAME=`, `COLIPRI_CHECKPOINT=`, and `SAVE_TAR=0` to skip the tarball.
If the checkpoint is missing:

```bash
hf download microsoft/colipri model.safetensors --local-dir ../..
```

To load a distributed image instead:

```bash
docker load -i colipri_lp.tar.gz
docker images | grep colipri_lp
```

## I/O contract

- **Input** (`-v $PWD/inputs/:/workspace/inputs/`): folder of `*.nii.gz` images (top level
  only; sub-folders are ignored, so `fg_masks/` may live inside the same mount).
- **Mask** (optional, `-e MASKS_DIR=/workspace/inputs/<subdir>`): binary fg_masks with
  filenames matching the images. When set, the `192³` window is centred on the mask's
  bounding box instead of on the image centre, and cases without a matching mask file are
  skipped. An all-zero mask falls back to a centre crop with a warning.
- **Output** (`-v $PWD/outputs/:/workspace/outputs/`): `<case_id>.h5` per case, one dataset
  `y_hat` of shape `(864,)` (max-pooled patch tokens, see below).
- `batch_size=1`, single-image processing (challenge requirement).
- A case that fails to load is logged, skipped and counted; the run continues.

## Run

### AMOS-clf-tr-val (CVPR26 challenge data)

ROI diseases use binary fg_masks; non-ROI diseases run without `MASKS_DIR`.

```bash
# ROI disease (e.g. adrenal_hyperplasia)
docker run --gpus '"device=0"' -m 32G --rm --network none \
    -e MASKS_DIR=/workspace/inputs/fg_masks/adrenal_hyperplasia \
    -v /path/to/amos-clf-tr-val/:/workspace/inputs/ \
    -v $PWD/outputs_amos_roi/:/workspace/outputs/ \
    colipri_lp:latest /bin/bash -c "sh extract_feat_LP.sh"

# Non-ROI disease (e.g. ascites)
docker run --gpus '"device=0"' -m 32G --rm --network none \
    -v /path/to/amos-clf-tr-val/images/:/workspace/inputs/ \
    -v $PWD/outputs_amos_nonroi/:/workspace/outputs/ \
    colipri_lp:latest /bin/bash -c "sh extract_feat_LP.sh"
```

### COVID-CT / LUNA25

No fg_masks → non-ROI mode (centre crop).

```bash
docker run --gpus '"device=0"' -m 32G --rm --network none \
    -v /path/to/COVID-CT/images/:/workspace/inputs/ \
    -v $PWD/outputs_covid/:/workspace/outputs/ \
    colipri_lp:latest /bin/bash -c "sh extract_feat_LP.sh"
```

The container runs as UID 1000 so bind-mounted output folders are writable in the common
case. If your host UID differs, add `--user $(id -u):$(id -g)` — dependencies are installed
system-wide, so any UID works.

### Environment variables read by `extract_feat_LP.sh`

| Variable | Default | Meaning |
|---|---|---|
| `INPUT_DIR` | `/workspace/inputs` | image folder |
| `OUTPUT_DIR` | `/workspace/outputs` | output folder |
| `MASKS_DIR` | *(unset)* | fg_mask folder; enables ROI mode |
| `COLIPRI_CHECKPOINT` | `/opt/app/checkpoints/model.safetensors` | weights |
| `EXTRA_ARGS` | *(unset)* | extra flags forwarded to `extract_feat_LP.py` |

## Features

COLIPRI encodes a `192³` volume into a `24³` grid (13 824 tokens) of 864-d patch tokens.
`y_hat` is the **max over those tokens**, i.e. an 864-d vector.

The encoder's own attention pooler and 1×1 projector belong to the CLIP alignment head. The
paper discards that head for classification probing (App. C.2), trains a new aggregation on
the token sequence, and finds max-pooling the strongest of the five schemes it sweeps for
linear probing — attention pooling stays best for zero-shot, which is not what this package
is for.

Other flags (via `EXTRA_ARGS` or directly): `--antialias`, `--mask_labels 1`,
`--amp` (fp16 encoder), `--skip_existing`.

## Preprocessing

Built from the processor config shipped inside the `colipri` package
(`colipri/configs/processor/image_transform/default.yaml`), so it is identical to the
official pipeline; `transforms.py` only toggles the mask-centred crop and antialiasing.
It implements the paper's TorchIO preprocessing (App. A.2) at the model's working
resolution:

1. Reorientation to **RAS+**.
2. Resampling to **2 mm isotropic** (linear interpolation).
3. Clamping HU to **[-1000, 1000]**.
4. Rescaling to **[-1, 1]** (i.e. dividing HU by 1000).
5. Crop/pad to **192 × 192 × 192**, padding with the image minimum — centred on the image,
   or on the fg_mask bounding box in ROI mode.

Two deliberate deviations from the paper's *storage* pipeline, matching the released config:
the paper preprocesses to 0.5 mm with B-spline interpolation and then builds a Gaussian
pyramid down to 2 mm, and its 0.5/1 mm levels are used for vision-only pre-training only.
Here images go straight to 2 mm with linear interpolation and antialiasing off, as in the
released processor. `--antialias` turns the Gaussian antialiasing filter back on for
downsampled axes if you want to test the pyramid-like variant.

## Run without Docker (Python)

```bash
uv venv --python 3.11 && source .venv/bin/activate
uv pip install /path/to/colipri h5py     # or: uv pip install colipri h5py
uv pip install --index-url https://download.pytorch.org/whl/cu128 torch torchvision

# Non-ROI mode
python extract_feat_LP.py -i /path/to/images -o /path/to/outputs \
    --checkpoint /path/to/model.safetensors --batch_size 4 --num_workers 4

# ROI mode
python extract_feat_LP.py -i /path/to/images --masks_path /path/to/fg_masks/<disease> \
    -o /path/to/outputs --checkpoint /path/to/model.safetensors --batch_size 4 --num_workers 4
```

`--checkpoint` must point at a local `.safetensors` file — there is no Hugging Face
download fallback, so a missing or mistyped path fails loudly instead of silently pulling
different weights. `batch_size` can be larger than 1 outside Docker (the `batch_size=1` constraint is only for
the challenge submission); the encoder needs ~1.6 GB of VRAM per volume.

## Validation

Checks run when this package was written (RTX 4090, driver 570, COVID-CT scans):

- The zero-shot example from the model card reproduces exactly from the local checkpoint:
  `0.0002 / 0.9998` for "No lung nodules present" / "Lung nodules present".
- `transforms.build_transform()` output is bit-identical to
  `colipri.get_processor().process_images(...)` in non-ROI mode.
- Docker vs. host embeddings agree to float tolerance (cosine similarity `1.0000000`,
  max abs diff ~2e-3 on values of order 1, from torch 2.6 vs 2.8 kernels).
- ROI mode shifts the crop as expected; empty masks fall back to a centre crop; corrupt
  inputs are skipped without aborting the run.
- Throughput: 20 COVID-CT scans in 45 s end-to-end at `batch_size=1` (~2.3 s/case,
  including container start-up and model loading), peak ~1.6 GB VRAM.

Note on loading: `colipri.get_model(checkpoint_path=...)` loads through `accelerate` on a
meta-device model, which **silently leaves the weights uninitialised** on some
torch/accelerate combinations (e.g. torch 2.6.0 + accelerate 1.14). `extract_feat_LP.py`
therefore instantiates the model normally and loads the state dict explicitly, erroring out
on any missing tensor instead of emitting features from random weights.

## Files

| File | Role |
|------|------|
| `Dockerfile` | CUDA 12.4 / torch 2.6 image with COLIPRI and the checkpoint pre-baked |
| `extract_feat_LP.py` | Generic single-image feature extractor (Docker entrypoint logic) |
| `extract_feat_LP.sh` | Shell wrapper, env-driven (`INPUT_DIR`, `OUTPUT_DIR`, `MASKS_DIR`, …) |
| `transforms.py` | TorchIO preprocessing built from the official COLIPRI config |
| `requirements.txt` | Pinned Python dependencies (torch comes from the base image) |
| `build_docker.sh` | Stages the context, builds the image and saves `colipri_lp.tar.gz` |

## Downstream LP

For LP head training, val inference and `predictions.zip` generation, use the upstream
challenge repo [`CVPR26-3DCTFMCompetition`](https://github.com/kmin940/CVPR26-3DCTFMCompetition)
(`run_LP.py` → `cvpr26_inference_LP.py` → `cvpr26_organize_eval_metrics_and_predictions.py`).
