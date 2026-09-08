"""TorchIO preprocessing for COLIPRI feature extraction.

The pipeline is built from the official processor config shipped inside the
``colipri`` package (``colipri/configs/processor/image_transform/default.yaml``)
so that it stays byte-for-byte identical to the one COLIPRI was trained and
evaluated with:

1. Reorientation to RAS+.
2. Resampling to 2 mm isotropic spacing.
3. Clamping Hounsfield units to [-1000, 1000].
4. Rescaling [-1000, 1000] -> [-1, 1] (i.e. dividing HU by 1000).
5. Cropping/padding to 192 x 192 x 192 (padding with the image minimum).

The only two knobs exposed here are the ones needed for the challenge:

* ``mask_name`` switches the final crop from image-centred (non-ROI mode) to
  centred on the bounding box of a binary foreground mask (ROI mode).
* ``antialias`` enables TorchIO's Gaussian antialiasing filter along
  downsampled axes, as described in the paper's preprocessing section. The
  released config has it disabled, so it is off by default here too.
"""

from __future__ import annotations

from collections.abc import Sequence

import torchio as tio
from hydra.utils import instantiate
from omegaconf import OmegaConf

from colipri.checkpoint import load_processor_config

MASK_NAME = "mask"


def get_defaults() -> dict[str, object]:
    """Return the input size, spacing and orientation used by COLIPRI."""
    config = load_processor_config()
    resample = config.image_transform.transforms.resample
    crop_or_pad = config.image_transform.transforms.crop_or_pad
    orientation = config.image_transform.transforms.to_orientation.orientation
    return {
        "input_size": tuple(
            OmegaConf.to_container(crop_or_pad.target_shape, resolve=True)  # type: ignore[arg-type]
        ),
        "spacing": resample.target,
        "orientation": orientation,
    }


def build_transform(
    *,
    use_mask: bool = False,
    antialias: bool = False,
    mask_labels: Sequence[int] | None = None,
) -> tio.Transform:
    """Build the COLIPRI preprocessing transform.

    Args:
        use_mask: Centre the final crop on the foreground mask (ROI mode)
            instead of on the image centre (non-ROI mode).
        antialias: Apply a Gaussian antialiasing filter along downsampled axes
            when resampling.
        mask_labels: Labels of the mask to treat as foreground. ``None`` means
            any non-zero voxel.

    Returns:
        A TorchIO transform that maps a :class:`torchio.Subject` to a
        preprocessed subject whose ``image`` is a 1 x 160 x 160 x 160 tensor.
    """
    config = load_processor_config().image_transform
    config.transforms.resample.antialias = antialias
    if use_mask:
        config.transforms.crop_or_pad.mask_name = MASK_NAME
        if mask_labels is not None:
            config.transforms.crop_or_pad.labels = list(mask_labels)
    transform = instantiate(config)
    assert isinstance(transform, tio.Transform)
    return transform


__all__ = ["MASK_NAME", "build_transform", "get_defaults"]
