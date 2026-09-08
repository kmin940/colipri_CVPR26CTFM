"""Generic COLIPRI LP feature extractor (Docker entrypoint).

Reads .nii.gz files from --imgs_path, optionally pairs them with binary
fg_masks in --masks_path, and writes one .h5 per case to --out_path with the
dataset key 'y_hat'.

The image encoder is loaded from a local .safetensors checkpoint (baked into
the Docker image); no network access is required at run time.
"""

from __future__ import annotations

import argparse
import os
import traceback
from pathlib import Path

import h5py
import numpy as np
import torch
import torchio as tio
from torch.utils.data import DataLoader
from torch.utils.data import Dataset
from transforms import MASK_NAME
from transforms import build_transform
from transforms import get_defaults

SUFFIXES = (".nii.gz", ".nii")
DEFAULT_CHECKPOINT = os.environ.get(
    "COLIPRI_CHECKPOINT", "/opt/app/checkpoints/model.safetensors"
)


def get_case_id(filename: str) -> str:
    for suffix in SUFFIXES:
        if filename.endswith(suffix):
            return filename[: -len(suffix)]
    return Path(filename).stem


def build_datalist(imgs_path: str, masks_path: str | None) -> list[dict[str, str]]:
    """List cases, keeping only those with a matching mask when in ROI mode."""
    filenames = sorted(f for f in os.listdir(imgs_path) if f.endswith(SUFFIXES))
    datalist = []
    for filename in filenames:
        item = {
            "image": os.path.join(imgs_path, filename),
            "case_id": get_case_id(filename),
        }
        if masks_path is not None:
            mask_path = os.path.join(masks_path, filename)
            if not os.path.exists(mask_path):
                continue
            item["mask"] = mask_path
        datalist.append(item)
    return datalist


class CTDataset(Dataset):
    """Loads and preprocesses one CT (and optionally its foreground mask)."""

    def __init__(
        self,
        datalist: list[dict[str, str]],
        *,
        antialias: bool = False,
        mask_labels: list[int] | None = None,
        input_size: tuple[int, int, int] | None = None,
    ):
        self.datalist = datalist
        self.mask_labels = mask_labels
        # Read from the COLIPRI config so the placeholder returned for a failed
        # case always matches the encoder's expected input shape.
        self.input_size = tuple(input_size or get_defaults()["input_size"])  # type: ignore[arg-type]
        self.transform = build_transform(antialias=antialias)
        self.transform_roi = build_transform(
            use_mask=True, antialias=antialias, mask_labels=mask_labels
        )

    def __len__(self) -> int:
        return len(self.datalist)

    def _has_foreground(self, mask: tio.LabelMap) -> bool:
        data = mask.data
        if self.mask_labels is None:
            return bool((data != 0).any())
        return bool(
            torch.isin(data, torch.tensor(self.mask_labels, dtype=data.dtype)).any()
        )

    def __getitem__(self, index: int) -> dict:
        item = self.datalist[index]
        case_id = item["case_id"]
        try:
            image = tio.ScalarImage(item["image"])
            mask_path = item.get("mask")
            if mask_path is None:
                subject = tio.Subject(image=image)
                transform = self.transform
            else:
                mask = tio.LabelMap(mask_path)
                if self._has_foreground(mask):
                    subject = tio.Subject(**{"image": image, MASK_NAME: mask})
                    transform = self.transform_roi
                else:
                    print(f"[warn] {case_id}: empty mask, falling back to centre crop")
                    subject = tio.Subject(image=image)
                    transform = self.transform
            tensor = transform(subject)["image"].data.float()  # type: ignore[index]
        except Exception:
            print(f"[error] {case_id}: preprocessing failed\n{traceback.format_exc()}")
            return {
                "case_id": case_id,
                "image": torch.zeros(1, *self.input_size),
                "ok": False,
            }
        return {"case_id": case_id, "image": tensor, "ok": True}


@torch.no_grad()
def extract_features(model, images: torch.Tensor) -> torch.Tensor:
    """Max-pool the patch tokens into one embedding vector per image.

    The encoder's own attention pooler and projector belong to the CLIP
    alignment head, which the paper discards for classification probing
    (App. C.2); max-pooling the raw token sequence was its strongest
    aggregation scheme for linear probing.
    """
    tokens = model.encode_image(images)  # (batch, 864, 24, 24, 24)
    tokens = tokens.flatten(start_dim=2)  # (batch, 864, 13824)
    return tokens.amax(dim=2)  # (batch, 864)


def load_model(checkpoint_path: str | None, device: torch.device):
    """Build the image encoder and load its weights from a local checkpoint.

    ``colipri.get_model(checkpoint_path)`` loads through ``accelerate`` on a
    meta-device model, which silently no-ops (leaving randomly initialised
    weights) on some torch/accelerate combinations. We therefore instantiate
    the model normally and load the state dict explicitly, so that a partial
    or mismatched checkpoint is a hard error rather than garbage features.
    """
    from safetensors.torch import load_file

    from colipri import get_model

    model = get_model(pretrained=False, image_only=True)
    weights = load_file(checkpoint_path)
    expected = set(model.state_dict())
    missing = sorted(expected - set(weights))
    if missing:
        msg = (
            f"Checkpoint is missing {len(missing)} image-encoder tensors,"
            f" e.g. {missing[:5]}"
        )
        raise RuntimeError(msg)
    unused = sorted(set(weights) - expected)
    unexpected = [key for key in unused if not key.startswith("text_encoder.")]
    if unexpected:
        msg = (
            f"Checkpoint has {len(unexpected)} unexpected tensors,"
            f" e.g. {unexpected[:5]}"
        )
        raise RuntimeError(msg)
    model.load_state_dict({key: weights[key] for key in expected}, strict=True)
    print(
        f"Loaded {len(expected)} tensors ({len(unused)} text-encoder tensors ignored)"
    )

    on_meta = [name for name, tensor in model.state_dict().items() if tensor.is_meta]
    if on_meta:
        msg = f"{len(on_meta)} tensors are still on the meta device, e.g. {on_meta[:5]}"
        raise RuntimeError(msg)
    return model.eval().to(device)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("-i", "--imgs_path", default="/workspace/inputs")
    ap.add_argument("-o", "--out_path", default="/workspace/outputs")
    ap.add_argument(
        "--masks_path", default="", help="Binary fg_mask dir; enables ROI crop when set"
    )
    ap.add_argument("--batch_size", type=int, default=1)
    ap.add_argument("--num_workers", type=int, default=0)
    ap.add_argument("--checkpoint", default=DEFAULT_CHECKPOINT)
    ap.add_argument(
        "--antialias",
        action="store_true",
        help="Gaussian antialiasing along downsampled axes when resampling",
    )
    ap.add_argument(
        "--mask_labels",
        default="",
        help="Comma-separated mask labels as foreground (default: any non-zero)",
    )
    ap.add_argument("--amp", action="store_true", help="Run the encoder in float16")
    ap.add_argument("--skip_existing", action="store_true")
    args = ap.parse_args()

    masks_path = args.masks_path or None
    mask_labels = (
        [int(v) for v in args.mask_labels.split(",")] if args.mask_labels else None
    )
    os.makedirs(args.out_path, exist_ok=True)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = load_model(args.checkpoint, device)

    datalist = build_datalist(args.imgs_path, masks_path)
    if args.skip_existing:
        datalist = [
            item
            for item in datalist
            if not os.path.exists(os.path.join(args.out_path, f"{item['case_id']}.h5"))
        ]
    print(
        f"Found {len(datalist)} cases (masks={'on' if masks_path else 'off'}, "
        f"pooling=max, device={device})"
    )

    dataloader = DataLoader(
        CTDataset(datalist, antialias=args.antialias, mask_labels=mask_labels),
        batch_size=args.batch_size,
        shuffle=False,
        num_workers=args.num_workers,
        pin_memory=False,
    )

    num_saved = 0
    num_failed = 0
    autocast = torch.autocast(
        "cuda", dtype=torch.float16, enabled=args.amp and device.type == "cuda"
    )
    for batch in dataloader:
        images = batch["image"].to(device, non_blocking=True)
        with autocast:
            embeddings = extract_features(model, images)
        embeddings = embeddings.float().cpu().numpy()
        for case_id, embedding, ok in zip(
            batch["case_id"], embeddings, batch["ok"], strict=True
        ):
            if not ok:
                num_failed += 1
                print(f"[skip] {case_id}: not saved")
                continue
            out_file = os.path.join(args.out_path, f"{case_id}.h5")
            with h5py.File(out_file, "w") as hf:
                hf.create_dataset("y_hat", data=embedding.astype(np.float32))
            num_saved += 1
            print(f"Saved {out_file} (shape={embedding.shape})")
        if device.type == "cuda":
            torch.cuda.empty_cache()

    print(f"Done: {num_saved} saved, {num_failed} failed")


if __name__ == "__main__":
    main()
