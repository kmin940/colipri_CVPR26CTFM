from __future__ import annotations

from pathlib import Path

import torch
import torchio as tio
from hydra.utils import instantiate
from omegaconf import DictConfig
from omegaconf import OmegaConf
from transformers import BertTokenizer
from transformers.tokenization_utils_base import BatchEncoding

from .checkpoint import load_processor_config
from .types import TypeImage
from .types import TypeImages
from .types import TypeImagesTensor
from .types import TypePath
from .types import TypeStringOrStrings
from .types import TypeTextAttentionMask
from .types import TypeTextTokenIds

PROCESSOR_TARGET = "colipri.processor.Processor"


def get_processor(
    *,
    config: TypePath | DictConfig | None = None,
    image_only: bool = False,
    **kwargs,
) -> Processor:
    """Create a :class:`Processor` instance.

    Args:
        config: Optional custom config. Can be a path to a YAML file or a
            ``DictConfig``. If the config is a transform-only config (e.g., as
            exported by estereo), it is automatically wrapped into a full
            processor config using the default tokenizer. When ``None``, the
            built-in default config is used.
        image_only: If ``True``, the tokenizer is disabled.
        **kwargs: Hydra-style dot-list overrides applied on top of the config.

    Returns:
        A configured :class:`Processor` instance.
    """
    overrides = [f"{key}={value}" for key, value in kwargs.items()]

    if config is None:
        config = load_processor_config(overrides=overrides or None)
    else:
        if isinstance(config, (str, Path)):
            config = OmegaConf.load(config)
        assert isinstance(config, DictConfig)

        # If the config is a transform (not a full Processor config), wrap it
        # into a complete processor config using the default tokenizer.
        is_full_processor_config = config.get("_target_") == PROCESSOR_TARGET
        if not is_full_processor_config:
            default_config = load_processor_config()
            default_config.image_transform = config
            config = default_config

        if overrides:
            config = OmegaConf.merge(config, OmegaConf.from_dotlist(overrides))
            assert isinstance(config, DictConfig)

    if image_only:
        config.tokenizer = None
    return instantiate(config)


class Processor:
    def __init__(
        self,
        image_transform: tio.Transform,
        tokenizer: BertTokenizer,
    ):
        self._image_transform = image_transform
        self._text_tokenizer = tokenizer

    def __repr__(self) -> str:
        lines = [
            f"{self.__class__.__name__}(",
            f"  image_transform={self._image_transform},",
            f"  text_tokenizer={self._text_tokenizer},",
            ")",
        ]
        return "\n".join(lines)

    def process_images(
        self,
        inputs: TypePath | TypeImage | list[TypePath | TypeImage],
    ) -> TypeImages:
        if not isinstance(inputs, list):
            inputs = [inputs]
        images = []
        for image_or_path in inputs:
            is_image = isinstance(image_or_path, tio.ScalarImage)
            if is_image:
                image = image_or_path
            else:
                path = image_or_path
                image = tio.ScalarImage(path)
            images.append(image)
        images = [self._image_transform(image) for image in images]
        return images

    def to_images_batch(
        self,
        images: TypeImages,
    ) -> TypeImagesTensor:
        if not isinstance(images, list):
            msg = f"Expected images to be a list, got {type(images)}"
            raise TypeError(msg)
        images_tensor = torch.stack([image.data for image in images])
        return images_tensor

    def process_text(
        self,
        text: TypeStringOrStrings,
        **kwargs,
    ) -> tuple[TypeTextTokenIds, TypeTextAttentionMask]:
        encodings: BatchEncoding = self._text_tokenizer(
            text,
            max_length=512,  # TODO
            padding="max_length",
            truncation=True,
            return_tensors="pt",
            **kwargs,
        )
        token_ids: TypeTextTokenIds = encodings["input_ids"]  # type: ignore[reportAssignmentType]
        attention_mask: TypeTextAttentionMask = encodings["attention_mask"]  # type: ignore[reportAssignmentType]
        return token_ids, attention_mask
