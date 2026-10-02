# ------------------------------------------------------------------------
# CoRef-DETR
# Copyright (c) 2026 The CoRef-DETR Authors. All Rights Reserved.
# Licensed under the Apache License, Version 2.0 [see LICENSE for details]
# Modified from RF-DETR (models/__init__.py): exports the CoRef-DETR detector, criterion and pretrained-weight builders.
# ------------------------------------------------------------------------
# RF-DETR
# Copyright (c) 2025 Roboflow. All Rights Reserved.
# Licensed under the Apache License, Version 2.0 [see LICENSE for details]
# ------------------------------------------------------------------------
# Copied from LW-DETR (https://github.com/Atten4Vis/LW-DETR)
# Copyright (c) 2024 Baidu. All Rights Reserved.
# ------------------------------------------------------------------------
# Copied from Conditional DETR (https://github.com/Atten4Vis/ConditionalDETR)
# Copyright (c) 2021 Microsoft. All Rights Reserved.
# ------------------------------------------------------------------------
# Copied from DETR (https://github.com/facebookresearch/detr)
# Copyright (c) Facebook, Inc. and its affiliates. All Rights Reserved.
# ------------------------------------------------------------------------
"""The CoRef-DETR detectors: RF-DETR-Seg Small ports in plain PyTorch.

- ``build_detector(arch, num_classes, group_detr=13, proposal_iou_threshold=None, drop_path=0.0)`` for ``arch`` in
  ``ARCHS``: "baseline" (384 frame, PE 32, 2 x 2 windows), "coref" (DGC: 576 frame, the encoder on the antialiased
  384 resample with global attention, PE 32) and "coref_hr" (576 frame, PE 48, 2 x 2 windows).
- ``build_criterion(num_classes, group_detr=13)``: the RF-DETR-Seg training criterion.
- ``load_pretrained(model, path_or_state_dict)``: initialisation from the COCO-pretrained RF-DETR-Seg Small weights.
- ``clean_rfdetr_state_dict(state_dict)``: an RF-DETR checkpoint of these detectors, loadable with strict=True.
"""
from .criterion import SetCriterion, build_criterion
from .lwdetr import ARCHS, LWDETR, build_detector, clean_rfdetr_state_dict
from .matcher import HungarianMatcher
from .misc import MLP, NestedTensor, nested_tensor_from_tensor_list
from .weights import PRETRAINED_MD5, PRETRAINED_URL, load_pretrained

__all__ = [
    "ARCHS",
    "HungarianMatcher",
    "LWDETR",
    "MLP",
    "NestedTensor",
    "PRETRAINED_MD5",
    "PRETRAINED_URL",
    "SetCriterion",
    "build_criterion",
    "build_detector",
    "clean_rfdetr_state_dict",
    "load_pretrained",
    "nested_tensor_from_tensor_list",
]
