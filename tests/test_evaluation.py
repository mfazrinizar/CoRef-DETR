import json

import numpy as np
from pycocotools import mask as mu

from coref_detr.evaluation import evaluate


def _rle(H, W, y0, y1, x0, x1):
    m = np.zeros((H, W), np.uint8)
    m[y0:y1, x0:x1] = 1
    r = mu.encode(np.asfortranarray(m))
    r["counts"] = r["counts"].decode("ascii")
    return r


def _gt(tmp_path, H=200, W=200):
    anns = [(1, 0, 4, 0, 4), (2, 10, 70, 10, 70), (3, 60, 200, 60, 200)]   # small, medium, large: 16, 3600, 19600 px
    gt = {"images": [{"id": 1, "width": W, "height": H, "file_name": "a.jpg"}],
          "categories": [{"id": 1, "name": "fish"}],
          "annotations": [{"id": i, "image_id": 1, "category_id": 1, "iscrowd": 0, "area": (y1 - y0) * (x1 - x0),
                           "bbox": [x0, y0, x1 - x0, y1 - y0], "segmentation": _rle(H, W, y0, y1, x0, x1)}
                          for i, y0, y1, x0, x1 in anns]}
    p = tmp_path / "gt.json"
    p.write_text(json.dumps(gt))
    return p, gt


def test_usis_strata_survive_an_empty_mask(tmp_path):
    p, gt = _gt(tmp_path)
    dets = [{"image_id": 1, "category_id": 1, "segmentation": a["segmentation"], "score": 0.9}
            for a in gt["annotations"]]
    dets.append({"image_id": 1, "category_id": 1, "segmentation": _rle(200, 200, 0, 0, 0, 0), "score": 0.1})
    m = evaluate(p, dets, "usis")
    assert abs(m["AP"] - 100.0) < 1e-6
    assert all(abs(m[k] - 100.0) < 1e-6 for k in ("APs", "APm", "APl"))


def test_strata_read_the_mask_area_not_the_box(tmp_path):
    p, gt = _gt(tmp_path)
    dets = [{"image_id": 1, "category_id": 1, "segmentation": a["segmentation"], "score": 0.5}
            for a in gt["annotations"]]
    fp = {"image_id": 1, "category_id": 1, "segmentation": _rle(200, 200, 190, 194, 0, 4), "score": 0.9}   # small
    for protocol in ("coco", "usis"):
        plain = evaluate(p, dets + [fp], protocol)
        boxed = evaluate(p, dets + [{**fp, "bbox": [0, 0, 180, 180]}], protocol)   # its box would be large
        assert plain == boxed
        assert abs(plain["APs"] - 50.0) < 1e-6 and abs(plain["APm"] - 100.0) < 1e-6 and abs(plain["APl"] - 100.0) < 1e-6
