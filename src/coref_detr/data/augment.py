# ------------------------------------------------------------------------
# CoRef-DETR
# Copyright (c) 2026 The CoRef-DETR Authors. All Rights Reserved.
# Licensed under the Apache License, Version 2.0 [see LICENSE for details]
# Modified from RF-DETR (datasets/kornia_transforms.py; training/module_data.py:
# RFDETRDataModule.on_after_batch_transfer): the transforms of AUGMENTATION only, no keypoints, the training-step
# augmentation as one module.
# ------------------------------------------------------------------------
# RF-DETR
# Copyright (c) 2025 Roboflow. All Rights Reserved.
# Licensed under the Apache License, Version 2.0 [see LICENSE for details]
# ------------------------------------------------------------------------
"""Augmentation of a training batch on its device with Kornia, then ImageNet normalisation.

The batch arrives from ``CocoInstances(train=True)``: images in [0, 1] at R x R, and per image the instance boxes (xyxy,
pixels), masks and labels. ``BatchAugmentation`` applies AUGMENTATION to images, boxes and masks together, clamps the
boxes to the image, drops instances whose box has no width or height, normalises the images, and converts the boxes to
normalised (cx, cy, w, h), the form the criterion reads.
"""
from __future__ import annotations

import torch
from torch import Tensor, nn

IMAGENET_MEAN = (0.485, 0.456, 0.406)
IMAGENET_STD = (0.229, 0.224, 0.225)

# the underwater augmentation, in the order applied (names and parameters in Albumentations' terms)
AUGMENTATION = {
    "HorizontalFlip": {"p": 0.5},
    "Rotate": {"limit": 10, "p": 0.25},
    "Affine": {"scale": [0.9, 1.1], "translate_percent": [-0.05, 0.05], "rotate": [-8, 8], "shear": [-3, 3], "p": 0.35},
    "ColorJitter": {"brightness": 0.12, "contrast": 0.18, "saturation": 0.18, "hue": 0.04, "p": 0.45},
    "RandomBrightnessContrast": {"brightness_limit": 0.12, "contrast_limit": 0.16, "p": 0.35},
    "GaussianBlur": {"blur_limit": 3, "p": 0.15},
    "GaussNoise": {"std_range": [0.01, 0.04], "p": 0.2},
}

_MASK_THRESHOLD = 0.5            # Kornia resamples the "mask" key with nearest neighbours; values are already 0 or 1


def _require_kornia():
    try:
        import kornia.augmentation as K
    except ImportError as e:
        raise ImportError("training needs kornia: pip install -e .") from e
    return K


def _make(name: str, p: dict):
    """One Kornia augmentation from its Albumentations-style name and parameters."""
    K = _require_kornia()
    if name == "HorizontalFlip":
        return K.RandomHorizontalFlip(p=p.get("p", 0.5))
    if name == "Rotate":
        limit = p.get("limit", 15)
        degrees = tuple(limit) if isinstance(limit, (list, tuple)) else (-limit, limit)
        return K.RandomRotation(degrees=degrees, p=p.get("p", 0.5))
    if name == "Affine":
        t = p.get("translate_percent")
        translate = (max(abs(t[0]), abs(t[1])),) * 2 if isinstance(t, (list, tuple)) and len(t) == 2 else t
        return K.RandomAffine(degrees=p.get("rotate", (-15, 15)), translate=translate, scale=p.get("scale"),
                              shear=p.get("shear"), p=p.get("p", 0.5))
    if name == "ColorJitter":
        return K.ColorJiggle(brightness=p.get("brightness", 0.0), contrast=p.get("contrast", 0.0),
                             saturation=p.get("saturation", 0.0), hue=p.get("hue", 0.0), p=p.get("p", 0.5))
    if name == "RandomBrightnessContrast":
        return K.ColorJiggle(brightness=p.get("brightness_limit", 0.2), contrast=p.get("contrast_limit", 0.2),
                             p=p.get("p", 0.5))
    if name == "GaussianBlur":
        k = p.get("blur_limit", 3)
        k = max(3, k + 1 if k % 2 == 0 else k)
        return K.RandomGaussianBlur(kernel_size=(k, k), sigma=(0.1, 2.0), p=p.get("p", 0.5))
    if name == "GaussNoise":
        # Kornia draws noise with one standard deviation: the upper end of std_range
        return K.RandomGaussianNoise(std=p.get("std_range", (0.01, 0.05))[1], p=p.get("p", 0.5))
    raise ValueError(f"unknown augmentation {name!r}")


class BatchAugmentation(nn.Module):
    """AUGMENTATION (or ``config``) on images, boxes and masks together, then ImageNet normalisation."""

    def __init__(self, config: dict | None = None):
        super().__init__()
        K = _require_kornia()
        config = AUGMENTATION if config is None else config
        self.pipeline = K.AugmentationSequential(*[_make(n, p) for n, p in config.items()],
                                                 data_keys=["input", "bbox_xyxy", "mask"])
        self.normalize = K.Normalize(mean=IMAGENET_MEAN, std=IMAGENET_STD)

    def forward(self, images: Tensor, targets: list[dict]) -> tuple[Tensor, list[dict]]:
        B, _, H, W = images.shape
        boxes, valid = collate_boxes(targets, images.device)
        masks = collate_masks(targets, images.device, valid.shape[1], H, W)
        images, boxes, masks = self.pipeline(images, boxes, masks)
        images = self.normalize(images)
        targets = unpack(boxes, valid, targets, H, W, masks)
        scale = torch.tensor([W, H, W, H], dtype=torch.float32, device=images.device)
        for t in targets:
            b = t["boxes"]
            t["boxes"] = torch.stack([(b[:, 0] + b[:, 2]) / 2, (b[:, 1] + b[:, 3]) / 2,
                                      b[:, 2] - b[:, 0], b[:, 3] - b[:, 1]], -1) / scale
        return images, targets


def collate_boxes(targets: list[dict], device) -> tuple[Tensor, Tensor]:
    """Per-image xyxy boxes zero-padded to [B, N_max, 4], and the [B, N_max] mask of real entries."""
    n_max = max((t["boxes"].shape[0] for t in targets), default=0)
    boxes = torch.zeros(len(targets), n_max, 4, device=device)
    valid = torch.zeros(len(targets), n_max, dtype=torch.bool, device=device)
    for i, t in enumerate(targets):
        n = t["boxes"].shape[0]
        if n:
            boxes[i, :n] = t["boxes"]
            valid[i, :n] = True
    return boxes, valid


def collate_masks(targets: list[dict], device, n_max: int, H: int, W: int) -> Tensor:
    """Per-image instance masks zero-padded to [B, N_max, H, W] (float32)."""
    masks = torch.zeros(len(targets), n_max, H, W, dtype=torch.float32, device=device)
    for i, t in enumerate(targets):
        n = min(t["masks"].shape[0], n_max)
        if n:
            masks[i, :n] = t["masks"][:n].to(dtype=torch.float32, device=device)
    return masks


def unpack(boxes: Tensor, valid: Tensor, targets: list[dict], H: int, W: int, masks: Tensor) -> list[dict]:
    """Back to per-image targets: boxes clamped to the image, instances whose box has no width or height dropped with
    their label and mask, masks thresholded."""
    out = []
    for i, t in enumerate(targets):
        t = dict(t)
        n = t["boxes"].shape[0]
        if n == 0 or valid.shape[1] == 0:
            out.append(t)
            continue
        b = boxes[i, :n].clone()
        b[:, 0::2] = b[:, 0::2].clamp(0, W)
        b[:, 1::2] = b[:, 1::2].clamp(0, H)
        keep = valid[i, :n] & (b[:, 2] > b[:, 0]) & (b[:, 3] > b[:, 1])
        t["boxes"], t["labels"] = b[keep], t["labels"][keep]
        t["masks"] = masks[i, :n][keep] > _MASK_THRESHOLD
        out.append(t)
    return out
