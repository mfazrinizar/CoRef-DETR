import json

import numpy as np
import pytest
import torch

pytest.importorskip("albumentations")
pytest.importorskip("kornia")

from coref_detr.data import AUGMENTATION, BatchAugmentation, CocoInstances, collate  # noqa: E402


def _split(tmp_path, W=800, H=600):
    """One JPEG with two square instances (polygons and boxes) and a crowd annotation."""
    from PIL import Image
    rng = np.random.default_rng(0)
    Image.fromarray((rng.random((H, W, 3)) * 255).astype(np.uint8)).save(tmp_path / "a.jpg", quality=95)

    def square(x, y, s):
        return {"bbox": [x, y, s, s], "segmentation": [[x, y, x + s, y, x + s, y + s, x, y + s]], "area": s * s}

    anns = [{"id": 1, "image_id": 1, "category_id": 1, "iscrowd": 0, **square(100, 100, 200)},
            {"id": 2, "image_id": 1, "category_id": 2, "iscrowd": 0, **square(500, 300, 120)},
            {"id": 3, "image_id": 1, "category_id": 1, "iscrowd": 1, **square(0, 0, 50)}]
    coco = {"images": [{"id": 1, "file_name": "a.jpg", "width": W, "height": H}], "annotations": anns,
            "categories": [{"id": 1, "name": "fish"}, {"id": 2, "name": "coral"}]}
    (tmp_path / "_annotations.coco.json").write_text(json.dumps(coco))
    return tmp_path


def test_cap_scales_boxes_and_masks_and_drops_crowd(tmp_path):
    ds = CocoInstances(_split(tmp_path), frame=576, train=False)
    _, boxes, masks, labels, _ = ds._load(0)
    assert ds.capped_size(0) == (432, 576)
    assert labels.tolist() == [0, 1] and masks.shape == (2, 432, 576)
    assert torch.allclose(boxes[0], torch.tensor([72.0, 72.0, 216.0, 216.0]))


def test_validation_sample_is_resized_and_normalised(tmp_path):
    img, t = CocoInstances(_split(tmp_path), frame=384, train=False)[0]
    assert img.shape == (3, 384, 384) and float(img.min()) < 0
    assert t["masks"].shape == (2, 384, 384)
    assert float(t["boxes"].max()) <= 1.0                                   # normalised cx, cy, w, h


def test_training_sample_keeps_boxes_masks_and_labels_together(tmp_path):
    ds = CocoInstances(_split(tmp_path), frame=384, train=True)
    for _ in range(20):                                                     # both resize branches
        img, t = ds[0]
        assert img.shape == (3, 384, 384) and 0.0 <= float(img.min()) and float(img.max()) <= 1.0
        n = len(t["labels"])
        assert t["boxes"].shape == (n, 4) and t["masks"].shape == (n, 384, 384)
        for b, m in zip(t["boxes"], t["masks"]):                           # each box encloses its own mask
            ys, xs = torch.nonzero(m, as_tuple=True)
            if len(xs):
                assert float(xs.min()) >= float(b[0]) - 1 and float(xs.max()) <= float(b[2]) + 1
                assert float(ys.min()) >= float(b[1]) - 1 and float(ys.max()) <= float(b[3]) + 1


def test_batch_augmentation_outputs_normalised_images_and_cxcywh_boxes(tmp_path):
    torch.manual_seed(0)
    ds = CocoInstances(_split(tmp_path), frame=384, train=True)
    images, targets = collate([ds[0], ds[0]])
    aug = BatchAugmentation()
    out, tt = aug(images, targets)
    assert out.shape == images.shape and float(out.min()) < 0
    for t in tt:
        n = len(t["labels"])
        assert t["boxes"].shape == (n, 4) and t["masks"].shape == (n, 384, 384) and t["masks"].dtype == torch.bool
        assert float(t["boxes"].min()) >= 0.0 and float(t["boxes"].max()) <= 1.0


def test_augmentation_matches_its_configuration():
    import kornia.augmentation as K
    aug = BatchAugmentation()
    kinds = [type(m).__name__ for m in aug.pipeline.children()]
    assert kinds == ["RandomHorizontalFlip", "RandomRotation", "RandomAffine", "ColorJiggle", "ColorJiggle",
                     "RandomGaussianBlur", "RandomGaussianNoise"]
    noise = [m for m in aug.pipeline.children() if isinstance(m, K.RandomGaussianNoise)][0]
    assert noise.flags["std"] == AUGMENTATION["GaussNoise"]["std_range"][1]
