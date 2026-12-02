"""Helpers for gradcam_LP.py (COLIPRI): probe, hooks, Grad-CAM, and the map on the input grid.

Nothing here touches the model's computation. ``gradcam_LP.py`` is the team's
``extract_feat_LP.py`` with a small diff; everything Grad-CAM-specific that is
not about the model lives here.
"""

from __future__ import annotations

from pathlib import Path

import nibabel as nib
import numpy as np
import torch

PROBE_NORMS = ("raw", "l2", "std", "ln")
TIE_NUDGE = 1e-4  # input voxels; see native_token_mapping


# ----------------------------------------------------------------------- probe
def load_probe(path: str, device: torch.device) -> dict:
    """CVPR26 LP checkpoint: ``{'state_dict': {'clfs.<name>.weight': [1, C], '.bias': [1]}, 'norm': ...}``."""
    ckpt = torch.load(path, map_location="cpu", weights_only=False)
    state = ckpt["state_dict"] if isinstance(ckpt, dict) and "state_dict" in ckpt else ckpt
    weights = [k for k in state if k.endswith(".weight")]
    biases = [k for k in state if k.endswith(".bias")]
    if len(weights) != 1 or len(biases) != 1:
        raise ValueError(f"expected exactly one weight/bias in {path}, got {list(state)}")
    norm = ckpt.get("norm", "raw") if isinstance(ckpt, dict) else "raw"
    if norm not in PROBE_NORMS:
        raise ValueError(f"unknown probe norm {norm!r}")
    mean, std = (ckpt.get("feat_mean"), ckpt.get("feat_std")) if isinstance(ckpt, dict) else (None, None)
    if norm == "std" and (mean is None or std is None):
        raise ValueError(f"{path}: norm='std' but no feat_mean/feat_std in the checkpoint")

    def as_t(v):
        return None if v is None else torch.as_tensor(v, dtype=torch.float32).reshape(-1).to(device)

    return {"weight": state[weights[0]].reshape(-1).float().to(device),
            "bias": state[biases[0]].reshape(-1).float().to(device),
            "norm": norm, "mean": as_t(mean), "std": as_t(std), "path": str(path)}


def probe_logit(probe: dict, embedding: torch.Tensor) -> torch.Tensor:
    """``w @ norm(x) + b``, differentiable in ``x`` (the normalisation is not folded)."""
    x = embedding.reshape(-1).float()
    norm = probe["norm"]
    if norm == "l2":
        x = x / x.norm()
    elif norm == "std":
        x = (x - probe["mean"]) / probe["std"]
    elif norm == "ln":
        x = (x - x.mean()) / x.std(unbiased=False)
    if x.numel() != probe["weight"].numel():
        raise ValueError(f"embedding is {x.numel()}-d, probe expects {probe['weight'].numel()}-d")
    return probe["weight"] @ x + probe["bias"][0]


# ------------------------------------------------------------------ Grad-CAM
class Watch:
    """Forward hooks on ``{name: module}`` that keep each output and its gradient."""

    def __init__(self, modules: dict):
        self.modules = modules
        self.outputs: dict[str, torch.Tensor] = {}
        self.fires = {name: 0 for name in modules}
        self.handles = []

    def __enter__(self):
        if any(getattr(m, "grad_checkpointing", False) for m in self.modules.values()):
            raise RuntimeError("gradient checkpointing would fire hooks twice; disable it")
        for name, module in self.modules.items():
            self.handles.append(module.register_forward_hook(self._hook(name)))
        return self

    def _hook(self, name):
        def hook(_module, _inputs, output):
            self.fires[name] += 1
            output.retain_grad()
            self.outputs[name] = output
        return hook

    def __exit__(self, *exc):
        for h in self.handles:
            h.remove()

    def activations_and_grads(self) -> dict[str, tuple[torch.Tensor, torch.Tensor]]:
        bad = {n: c for n, c in self.fires.items() if c != 1}
        if bad:
            raise RuntimeError(f"watched layers fired {bad} times; expected once each")
        return {n: (t.detach(), t.grad.detach()) for n, t in self.outputs.items()}


def grad_cam(a: torch.Tensor, g: torch.Tensor) -> tuple[np.ndarray, np.ndarray]:
    """Grad-CAM over tokens: a, g [N, C] -> (ReLU map [N], signed map [N])."""
    signed = (a.float() @ g.float().mean(dim=0)).cpu().numpy().astype(np.float32)
    return np.maximum(signed, 0.0), signed


# ---------------------------------------------------- token -> input voxels
def native_token_mapping(input_affine, input_shape, model_affine, token_grid, patch):
    """Nearest token for every index of every input array axis (-1 = not covered).

    Every step of the team's chain (reorient, resample, crop/pad) keeps the
    voxel axes parallel to the input's, so input voxel -> model-input voxel is a
    signed axis permutation plus offset (from the affines torchio records).
    Token t covers model-input voxels [patch*t, patch*t + patch) and its centre
    is ``patch*t + (patch-1)/2``; a native voxel takes the nearest centre.
    A voxel centre EXACTLY on a token boundary (native and token spacings
    commensurate) is a tie; it goes to the token on the HIGHER input-index
    side: the index is nudged by TIE_NUDGE before rounding, so this rule, not
    float noise, decides. Same rule in all three folders of this repository.
    """
    m = np.linalg.inv(model_affine) @ input_affine  # input voxel -> model-input voxel
    rot = m[:3, :3]
    token_axis_of = [int(np.argmax(np.abs(rot[:, j]))) for j in range(3)]
    if sorted(token_axis_of) != [0, 1, 2]:
        raise RuntimeError(f"input and model grids are not axis-aligned:\n{rot}")
    for j, a in enumerate(token_axis_of):
        if np.abs(np.delete(rot[:, j], a)).max() > 1e-6 * abs(rot[a, j]):
            raise RuntimeError(f"input axis {j} is oblique to the model grid:\n{rot}")
    index = []
    for j, a in enumerate(token_axis_of):
        n = np.arange(input_shape[j], dtype=np.float64) + TIE_NUDGE
        coord = (rot[a, j] * n + m[a, 3] - (patch[a] - 1) / 2.0) / patch[a]
        tok = np.floor(coord + 0.5).astype(np.int64)
        tok[(tok < 0) | (tok >= token_grid[a])] = -1
        index.append(tok)
    return token_axis_of, index


def to_native(cam, token_axis_of, index):
    """Token map -> input array (nearest token, 0 outside); returns (volume, covered)."""
    grid = np.transpose(cam, token_axis_of)
    vol = grid[np.ix_(*[np.where(i < 0, 0, i) for i in index])]
    covered = ((index[0] >= 0)[:, None, None] & (index[1] >= 0)[None, :, None]
               & (index[2] >= 0)[None, None, :])
    return np.where(covered, vol, 0.0).astype(np.float32), covered


def save_outputs(out_dir, case, input_path, input_affine, model_affine, token_grid, patch,
                 cams: dict, logit: float, embedding: np.ndarray) -> float:
    """Write <case>_gradcam.npz, <case>_gradcam_<layer>.nii.gz, <case>_coverage.nii.gz.

    ``input_affine`` is torchio's affine of the input (what the model saw);
    the NIfTIs are written with the input file's own header. Returns coverage.
    """
    out_dir = Path(out_dir)
    nii = nib.load(input_path)
    shape = tuple(int(v) for v in nii.shape[:3])
    gap = float(np.abs(nii.affine - input_affine).max())
    if gap > 1e-3:
        print(f"[warn] nibabel and torchio affines differ by {gap:.3g}; using torchio's")
    axes, index = native_token_mapping(input_affine, shape, model_affine, token_grid, patch)
    covered = None
    for name, (cam, signed) in cams.items():
        peak = float(cam.max())
        if peak <= 0:
            print(f"[warn] {name}: map is all zero after ReLU (see cam_signed_{name})")
        vol, covered = to_native(cam / peak if peak > 0 else cam, axes, index)
        nib.save(nib.Nifti1Image(vol, nii.affine, nii.header), out_dir / f"{case}_gradcam_{name}.nii.gz")
    nib.save(nib.Nifti1Image(covered.astype(np.uint8), nii.affine, nii.header),
             out_dir / f"{case}_coverage.nii.gz")
    payload = {"logit": np.float64(logit), "prob": np.float64(1 / (1 + np.exp(-logit))),
               "embedding": embedding.astype(np.float32), "token_grid": np.asarray(token_grid),
               "patch_size": np.asarray(patch), "model_input_affine": np.asarray(model_affine),
               "input_affine": np.asarray(nii.affine, np.float64), "input_shape": np.asarray(shape),
               "native_token_axis": np.asarray(axes), "layers": np.asarray(list(cams))}
    for j in range(3):
        payload[f"native_token_index_{j}"] = index[j]
    for name, (cam, signed) in cams.items():
        payload[f"cam_{name}"] = cam
        payload[f"cam_signed_{name}"] = signed
    np.savez_compressed(out_dir / f"{case}_gradcam.npz", **payload)
    return float(covered.mean())
