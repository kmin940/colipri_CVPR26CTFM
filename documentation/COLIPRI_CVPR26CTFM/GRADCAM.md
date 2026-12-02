# COLIPRI: Grad-CAM of the challenge linear probe

This adds Grad-CAM maps that explain the logit of a linear probe
trained on COLIPRI's frozen 864-d challenge feature. It needs no Docker. It
runs in the Python environment of your submission, which provides the
installed `colipri` package.

| file | what it is |
|---|---|
| `extract_feat_LP.py`, `extract_feat_LP.sh`, `transforms.py` | **your submitted files, unchanged** (this is your own code tree) |
| `gradcam_LP.py` | `extract_feat_LP.py` plus the Grad-CAM changes, each marked `# GRAD-CAM` |
| `gradcam_LP.sh` | `extract_feat_LP.sh`, with `PROBE` / `LAYERS` added and `gradcam_LP.py` called |
| `gradcam_utils.py` | the probe, the hooks, the Grad-CAM formula and the map on the input grid. None of it touches your model's computation |

**To review, mostly read the diff:**

```bash
diff extract_feat_LP.py gradcam_LP.py   # about 50 lines
diff extract_feat_LP.sh gradcam_LP.sh   # 4 lines
```

The diff makes these changes:
- `@torch.no_grad()` is removed from `extract_features`.
- The dataset also returns the torchio affines.
- `--probe` and `--layers` are added.
- In the loop, the input becomes the autograd leaf and hooks watch the layers.
  The logit `w @ embedding + b` is back-propagated, and Grad-CAM is written per
  layer.

`y_hat` is still written to `<case>.h5` as before.

## What it computes

1. **Preprocessing.** It applies `transforms.build_transform(antialias=False)`
   to `tio.Subject(image=tio.ScalarImage(path))`, as in
   `extract_feat_LP.py:95-109`: RAS, then 2 mm resampling, then clamp to
   [-1000, 1000] HU, then rescale to [-1, 1], then a centre `CropOrPad` to
   192³. With `--masks_path` your own dataset switches to ROI mode
   (`build_transform(use_mask=True)`); we have not run that path.
2. **Embedding.** Your own `extract_features` (`extract_feat_LP.py:120-131`):
   `model.encode_image(x).flatten(2).amax(2)`, with its `@torch.no_grad()`
   removed.
3. **Logit.** The logit is `w @ norm(embedding) + b`. The normalisation `norm`
   is read from the probe checkpoint (`raw`, `l2`, `std` or `ln`; the
   challenge probes use `raw`). The model weights are frozen and the input is
   the only autograd leaf.
4. **Grad-CAM.** For each watched layer output `A` of shape [13824 tokens, 864]:
   `cam = ReLU(A @ mean_tokens(dlogit/dA))`. The result is reshaped to the
   24×24×24 patch grid (the Primus `(w h d)` flatten). There are no
   register or CLS tokens.

### Layers

| name | tensor |
|---|---|
| `block0` … `block15` | output of `eva.blocks[i].norm1`, the LayerNormed input of EVA block *i* |
| `final_out` | output of `eva.norm`, the token tensor `encode_image` returns and the probe's amax reads |

The default is `final_out`, the output of the last layer. This is the COLIPRI
map in our figures ("COLIPRI out"). `--layers block15,final_out` adds the input
of the last block ("COLIPRI in").

## Run

From this directory, in your submission's Python environment:

```bash
# the same variables as extract_feat_LP.sh, plus PROBE (and optionally LAYERS)
PROBE=/probes/best_val_loss_XXX.pth INPUT_DIR=/data/cts OUTPUT_DIR=./out bash gradcam_LP.sh

# or directly, with extract_feat_LP.py's own flags
python gradcam_LP.py -i /data/cts -o ./out --probe /probes/best_val_loss_XXX.pth \
    [--layers final_out] [--checkpoint $COLIPRI_CHECKPOINT] [--masks_path /data/masks]
```

`--batch_size` must be 1, and `--amp` is refused because the Grad-CAM pass is
fp32, as in the submission.

## Outputs (`<case>` = input file name without `.nii.gz`)

| file | content |
|---|---|
| `<case>.h5` | `y_hat`, as written by `extract_feat_LP.py` |
| `<case>_gradcam.npz` | `cam_<layer>` (ReLU, un-normalised) and `cam_signed_<layer>` (before ReLU), each [24,24,24] in the model's RAS+ token order. Also `logit`, `prob`, `embedding`, `token_grid`, `patch_size`, `model_input_affine`, `input_affine`, `input_shape`, `native_token_axis`, `native_token_index_{0,1,2}` (token index for every input-array index; -1 = outside the crop) and `meta_json` |
| `<case>_gradcam_<layer>.nii.gz` | the map on the input's own grid and affine: nearest token, divided by the layer's 3-D maximum, 0 outside the field of view |
| `<case>_coverage.nii.gz` | 1 inside the 192³ (384 mm) crop, 0 outside |

## Please verify: our judgement calls

1. **Layer choice.** We use `norm1` outputs, the standard ViT Grad-CAM site,
   and `eva.norm` as the "output" site. Note that `norm1` receives gradient
   only through block *i*'s attention branch, because the residual stream
   bypasses it (timm `EvaBlock.forward`). Is `eva.norm` the right "last layer"
   for your model?
2. **Pooling.** We use the channel-wise `amax` over all 13824 tokens, as in
   `extract_feat_LP.py:129-131`. Because of it, `dlogit/d final_out` is non-zero
   only at each channel's argmax token (at most 864 tokens). The `final_out`
   map is therefore dense activations weighted by a sparse, peak-driven
   gradient.
3. **Spacing and crop.** We use 2 mm (`colipri/configs/config.yaml:7`) and the
   default centre `CropOrPad(192³)`. These are the settings `extract_feat_LP.sh`
   runs with: no override, no `--masks_path`, no `--antialias`. The model
   therefore sees only a 384 mm cube at the centre of the scan. Were the
   challenge probes trained on features from this same non-ROI path?
4. **Precision.** We use fp32 with no autocast, as in the submission
   (`extract_feat_LP.sh` passes no `--amp`). PyTorch's default cuDNN TF32
   setting is left as is.
5. **Native mapping.** Each native voxel takes its nearest token, using the
   affines torchio records through reorientation, resampling and crop/pad.
   There is no interpolation. A voxel centre that lies exactly on a token
   boundary goes to the token on the higher input-index side (the same rule
   in all three scripts; see the top-level README).
6. **Grad-CAM weighting.** `alpha` is the gradient averaged over all tokens
   (Selvaraju et al.). This assumes channels are spatially stationary, which
   is weaker for a ViT than for a CNN.

## Reproduction check

We checked this script on one CT-RATE hidden-test scan with the cardiomegaly
probe. It ran in the Python environment of your submission, and we compared it
with the dump our figure pipeline drew the "COLIPRI out" column from:

- The logit was identical (5.126339; the difference was 0).
- The un-normalised `final_out` token map had the same peak (difference 0).
- The native NIfTI map agreed to ≤ 8e-6 on every axial slice but one, and the
  coverage masks matched voxel for voxel. The exception is the one slice whose
  centre lies exactly on a token boundary (token coordinate 12.5). By the tie
  rule above, that slice takes the next token; our figure pipeline's rounding
  sent it the other way.

An earlier check on an autoPET scan with a lymphoma probe covered all 17
layers. The token-grid maps agreed to ≤ 2e-6 of each map's peak.

The run took about 7 s on one GPU, from start to finish. The test mounted
this code tree on its own (read-only), so it needs nothing beyond your installed
packages.
