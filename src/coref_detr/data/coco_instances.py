# ------------------------------------------------------------------------
# CoRef-DETR
# Copyright (c) 2026 The CoRef-DETR Authors. All Rights Reserved.
# Licensed under the Apache License, Version 2.0 [see LICENSE for details]
# Modified from RF-DETR (datasets/coco.py: ConvertCoco, convert_coco_poly_to_mask, _build_train_resize_config,
# make_coco_transforms_square_div_64; datasets/transforms.py: AlbumentationsWrapper): the square-resize transforms
# written directly with Albumentations, the one-time size cap added.
# ------------------------------------------------------------------------
# RF-DETR
# Copyright (c) 2025 Roboflow. All Rights Reserved.
# Licensed under the Apache License, Version 2.0 [see LICENSE for details]
# ------------------------------------------------------------------------
"""COCO-format instance segmentation data for training and validation.

Training data pass through four steps (1 and 2 here, 3 and 4 in ``augment.BatchAugmentation`` on the batch's device):
  1. images whose longer side exceeds the detector's frame R are downscaled once to that side (Lanczos; JPEG files are
     re-encoded at quality 75) with their boxes and polygons; crowd annotations are dropped, and so are instances whose
     box has no width or height inside the image;
  2. resize with Albumentations, one of two branches with probability 0.5: resize to R x R; or resize the shorter side
     to 400, 500 or 600 px, crop a random square with side in [384, 600] px, and resize it to R x R; boxes are clipped
     to the image and instances whose box leaves it are dropped;
  3. augmentation with Kornia (``augment.AUGMENTATION``): horizontal flip (0.5), rotation +-10 deg (0.25), affine
     (rotation +-8 deg, translation 0.05, scale 0.9-1.1, shear +-3 deg; 0.35), colour jitter (brightness 0.12,
     contrast 0.18, saturation 0.18, hue 0.04; 0.45), colour jitter (brightness 0.12, contrast 0.16; 0.35), Gaussian
     blur (kernel 3, sigma 0.1-2; 0.15), Gaussian noise (std 0.04; 0.2);
  4. ImageNet normalisation.
Validation: resize to R x R with Albumentations, then ImageNet normalisation.
"""
from __future__ import annotations

import inspect
import io
import json
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import Dataset

from .augment import IMAGENET_MEAN, IMAGENET_STD


def load_coco(path) -> dict:
    return json.loads(Path(path).read_text())


def _require_albumentations():
    try:
        import albumentations as A
    except ImportError as e:
        raise ImportError("training needs albumentations: pip install -e .") from e
    return A


def resize_transform(frame: int, train: bool):
    """Albumentations resize to frame x frame: for training, one of the two branches (module docstring, step 2), for
    validation a plain resize; boxes (pascal_voc) are clipped to the image and carried with their labels and indices."""
    A = _require_albumentations()
    if train:
        size = {"size": (frame, frame)} if "size" in inspect.signature(A.RandomSizedCrop.__init__).parameters \
            else {"height": frame, "width": frame}
        crop = A.Sequential([A.SmallestMaxSize(max_size=[400, 500, 600]),
                             A.OneOf([A.RandomSizedCrop(min_max_height=(384, 600), **size)], p=1.0)], p=1.0)
        resize = A.OneOf([A.Resize(height=frame, width=frame), crop], p=1.0)
    else:
        resize = A.Resize(height=frame, width=frame)
    return A.Compose([resize], bbox_params=A.BboxParams(format="pascal_voc", label_fields=["category_ids", "idxs"],
                                                        min_visibility=0.0, clip=True))


class CocoInstances(Dataset):
    """split_dir holds the images and ``_annotations.coco.json``. frame: the detector's input side R (576 or 384); the
    images are capped to the same side before any resize. Training samples are returned in [0, 1], before step 3;
    validation samples are normalised."""

    def __init__(self, split_dir, frame: int, train: bool, cap: int | None = None):
        self.dir = Path(split_dir)
        self.coco = load_coco(self.dir / "_annotations.coco.json")
        self.frame, self.train, self.cap = frame, train, cap or frame
        cats = sorted(c["id"] for c in self.coco["categories"])
        self.cat_index = {c: i for i, c in enumerate(cats)}
        self.categories = sorted(self.coco["categories"], key=lambda c: c["id"])
        self.anns = {}
        for a in self.coco["annotations"]:
            if not a.get("iscrowd", 0):
                self.anns.setdefault(a["image_id"], []).append(a)
        self.images = self.coco["images"]
        self.resize = resize_transform(frame, train)

    @property
    def num_classes(self) -> int:
        return len(self.cat_index)

    def __len__(self) -> int:
        return len(self.images)

    def capped_size(self, idx: int) -> tuple[int, int]:
        """(H, W) of image idx after the one-time cap of its longer side."""
        info = self.images[idx]
        W, H = int(info["width"]), int(info["height"])
        scale = min(1.0, float(self.cap) / float(max(W, H)))
        return max(1, int(round(H * scale))), max(1, int(round(W * scale)))

    # ------------------------------------------------------------------------------------------------- loading
    def _load(self, idx: int):
        """The capped image (PIL, RGB) and every non-crowd instance: xyxy boxes clamped to the image, masks, labels."""
        from PIL import Image
        from pycocotools import mask as mu
        info = self.images[idx]
        path = self.dir / info["file_name"]
        pil = Image.open(path).convert("RGB")
        W, H = pil.size
        scale = min(1.0, float(self.cap) / float(max(W, H)))
        nw, nh = max(1, int(round(W * scale))), max(1, int(round(H * scale)))
        sx, sy = nw / W, nh / H
        if scale < 1.0:
            pil = pil.resize((nw, nh), Image.Resampling.LANCZOS)
            if path.suffix.lower() in (".jpg", ".jpeg"):            # downscaled JPEG files are stored at quality 75
                buf = io.BytesIO()
                pil.save(buf, "JPEG", quality=75)
                pil = Image.open(io.BytesIO(buf.getvalue())).convert("RGB")
        boxes, masks, labels = [], [], []
        for a in self.anns.get(info["id"], []):
            x, y, w, h = a["bbox"]
            boxes.append([x * sx, y * sy, w * sx, h * sy])
            seg = a.get("segmentation")
            if not seg:
                m = np.zeros((nh, nw), dtype=np.uint8)
            elif isinstance(seg, list):
                polys = [[v * (sx if k % 2 == 0 else sy) for k, v in enumerate(p)] for p in seg]
                m = mu.decode(mu.frPyObjects(polys, nh, nw)).any(axis=2).astype(np.uint8)
            else:
                rle = mu.frPyObjects(seg, H, W) if isinstance(seg.get("counts"), list) else seg
                m = mu.decode(rle)
                if (nh, nw) != m.shape:
                    m = np.asarray(Image.fromarray(m).resize((nw, nh), Image.Resampling.NEAREST))
            masks.append(torch.from_numpy(np.ascontiguousarray(m)).bool())
            labels.append(self.cat_index[a["category_id"]])
        boxes = torch.tensor(boxes, dtype=torch.float32).reshape(-1, 4)
        boxes[:, 2:] += boxes[:, :2]
        boxes[:, 0::2] = boxes[:, 0::2].clamp(0, nw)
        boxes[:, 1::2] = boxes[:, 1::2].clamp(0, nh)
        masks = torch.stack(masks) if masks else torch.zeros((0, nh, nw), dtype=torch.bool)
        return pil, boxes, masks, torch.tensor(labels, dtype=torch.int64), info

    def __getitem__(self, idx: int):
        import torchvision.transforms.v2.functional as F2
        pil, boxes, masks, labels, info = self._load(idx)
        keep = (boxes[:, 2] > boxes[:, 0]) & (boxes[:, 3] > boxes[:, 1])
        boxes, masks, labels = boxes[keep], masks[keep], labels[keep]
        kw = {"image": np.asarray(pil), "bboxes": boxes.numpy(), "category_ids": labels.tolist(),
              "idxs": list(range(len(labels)))}
        if len(labels):
            kw["masks"] = [m for m in masks.numpy().astype(np.uint8)]
        out = self.resize(**kw)
        R = self.frame
        kept = [int(i) for i in out["idxs"]]
        boxes = torch.as_tensor(np.asarray(out["bboxes"], dtype=np.float32)).reshape(-1, 4)
        labels = torch.tensor(out["category_ids"], dtype=torch.int64)
        masks = (torch.as_tensor(np.stack([out["masks"][i] for i in kept]), dtype=torch.bool) if kept
                 else torch.zeros((0, R, R), dtype=torch.bool))
        img = F2.to_dtype(F2.to_image(out["image"]), torch.float32, scale=True)
        target = {"labels": labels, "boxes": boxes, "masks": masks, "image_id": torch.tensor(info["id"]),
                  "orig_size": torch.tensor([info["height"], info["width"]]), "size": torch.tensor([R, R])}
        if self.train:
            return img, target                     # boxes xyxy in pixels; BatchAugmentation finishes the sample
        img = F2.normalize(img, list(IMAGENET_MEAN), list(IMAGENET_STD))
        b = target["boxes"]
        target["boxes"] = torch.stack([(b[:, 0] + b[:, 2]) / 2, (b[:, 1] + b[:, 3]) / 2,
                                       b[:, 2] - b[:, 0], b[:, 3] - b[:, 1]], -1) / R
        return img, target


def collate(batch):
    return torch.stack([b[0] for b in batch]), [b[1] for b in batch]
