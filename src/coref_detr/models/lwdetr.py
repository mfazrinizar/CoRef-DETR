# ------------------------------------------------------------------------
# CoRef-DETR
# Copyright (c) 2026 The CoRef-DETR Authors. All Rights Reserved.
# Licensed under the Apache License, Version 2.0 [see LICENSE for details]
# Modified from RF-DETR (models/lwdetr.py; defaults from config.py and models/_defaults.py): keypoint/extension paths removed; RF-DETR-Seg Small presets and build_detector added.
# ------------------------------------------------------------------------
# RF-DETR
# Copyright (c) 2025 Roboflow. All Rights Reserved.
# Licensed under the Apache License, Version 2.0 [see LICENSE for details]
# ------------------------------------------------------------------------
# Copied and modified from LW-DETR (https://github.com/Atten4Vis/LW-DETR)
# Copyright (c) 2024 Baidu. All Rights Reserved.
# ------------------------------------------------------------------------
# Modified from Conditional DETR (https://github.com/Atten4Vis/ConditionalDETR)
# Copyright (c) 2021 Microsoft. All Rights Reserved.
# ------------------------------------------------------------------------
# Modified from DETR (https://github.com/facebookresearch/detr)
# Copyright (c) Facebook, Inc. and its affiliates. All Rights Reserved.
# ------------------------------------------------------------------------
# Modified from Deformable DETR (https://github.com/fundamentalvision/Deformable-DETR)
# Copyright (c) 2020 SenseTime. All Rights Reserved.
# ------------------------------------------------------------------------
# RF-DETR
# Copyright (c) 2025 Roboflow. All Rights Reserved.
# Licensed under the Apache License, Version 2.0 [see LICENSE for details]
# ------------------------------------------------------------------------
# RF-DETR
# Copyright (c) 2025 Roboflow. All Rights Reserved.
# Licensed under the Apache License, Version 2.0 [see LICENSE for details]
# ------------------------------------------------------------------------
"""LW-DETR model (RF-DETR-Seg) and the builder of the three CoRef-DETR detectors."""
from __future__ import annotations

import copy
import math

import torch
from torch import nn

from .backbone import build_backbone
from .misc import MLP, NestedTensor, nested_tensor_from_tensor_list
from .segmentation import SegmentationHead
from .transformer import Transformer

# ---------------------------------------------------------------------------------------------------------------------
# RF-DETR-Seg Small (config.py: RFDETRSegSmallConfig <- RFDETRBaseConfig <- ModelConfig; models/_defaults.py:
# MODEL_DEFAULTS). Every architectural default the detectors use, in one place.
ENCODER = "dinov2_windowed_small"      # DINOv2-S (hidden 384, 12 blocks, 6 heads)
OUT_FEATURE_INDEXES = (3, 6, 9, 12)    # 1-based blocks whose LayerNorm-ed outputs feed the projector
PATCH_SIZE = 12
PROJECTOR_SCALE = ("P4",)              # one level: concat 4 x 384 -> C2f(3 blocks, LN) -> LN -> 256
LAYER_NORM = True                      # projector norm
HIDDEN_DIM = 256
POSITION_EMBEDDING = "sine"            # normalised sine encoding of the feature map
SA_NHEADS = 8
CA_NHEADS = 16
DEC_N_POINTS = 2
DEC_LAYERS = 4
NUM_QUERIES = 100
DIM_FEEDFORWARD = 2048
DROPOUT = 0.0
DECODER_NORM = "LN"
TWO_STAGE = True
BBOX_REPARAM = True
LITE_REFPOINT_REFINE = True
AUX_LOSS = True
GROUP_DETR = 13
SEGMENTATION_HEAD = True
MASK_DOWNSAMPLE_RATIO = 4              # mask logits at stride 4 of the input frame

# The three detectors. frame: the model's input side (boxes, decoder and mask head work in this frame);
# encoder_input: the side the DINOv2 encoder sees (None = the frame itself).
ARCHS: dict[str, dict] = {
    "baseline": {"frame": 384, "positional_encoding_size": 32, "num_windows": 2, "encoder_input": None},
    "coref": {"frame": 576, "positional_encoding_size": 32, "num_windows": 1, "encoder_input": 384},  # DGC
    "coref_hr": {"frame": 576, "positional_encoding_size": 48, "num_windows": 2, "encoder_input": None},
}


def _resize_linear(linear: nn.Linear, num_classes: int) -> nn.Linear:
    """Return a new :class:`~torch.nn.Linear` resized to *num_classes* outputs.

    Tiles the existing weight rows when *num_classes* is larger than the current output size, or truncates them when
    smaller.  The returned module has ``out_features == num_classes``.
    """
    base = linear.weight.shape[0]
    num_repeats = int(math.ceil(num_classes / base))
    new_weight = linear.weight.detach().repeat(num_repeats, 1)[:num_classes]
    new_bias = linear.bias.detach().repeat(num_repeats)[:num_classes] if linear.bias is not None else None
    new_linear = nn.Linear(linear.in_features, num_classes, bias=new_bias is not None)
    # Copy resized weights/bias into the new layer while preserving requires_grad flags.
    with torch.no_grad():
        new_linear.weight.copy_(new_weight)
        if new_bias is not None and new_linear.bias is not None:
            new_linear.bias.copy_(new_bias)
    new_linear.weight.requires_grad = linear.weight.requires_grad
    if linear.bias is not None and new_linear.bias is not None:
        new_linear.bias.requires_grad = linear.bias.requires_grad
    return new_linear


class LWDETR(nn.Module):
    """This is the Group DETR v3 module that performs object detection (and, with a segmentation head, instance
    segmentation)."""

    def __init__(
        self,
        backbone: nn.Module,
        transformer: Transformer,
        segmentation_head: SegmentationHead | None,
        num_classes: int,
        num_queries: int,
        aux_loss: bool = False,
        group_detr: int = 1,
        two_stage: bool = False,
        lite_refpoint_refine: bool = False,
        bbox_reparam: bool = False,
    ) -> None:
        """Initializes the model.

        Parameters:
            backbone: torch module of the backbone to be used. See backbone.py
            transformer: torch module of the transformer architecture. See transformer.py
            num_classes: number of class-head outputs (object categories + 1)
            num_queries: number of object queries per group, ie detection slots.
            aux_loss: True if the outputs of every decoder layer are returned (``aux_outputs``).
            group_detr: Number of query groups used in training (Group DETR); inference uses one group.
            lite_refpoint_refine: the decoder keeps the initial reference boxes in every layer.
        """
        super().__init__()
        self.num_queries = num_queries
        self.transformer = transformer
        hidden_dim = transformer.d_model
        self.class_embed = nn.Linear(hidden_dim, num_classes)
        self.bbox_embed = MLP(hidden_dim, hidden_dim, 4, 3)
        self.segmentation_head = segmentation_head
        query_dim = 4
        self.refpoint_embed = nn.Embedding(num_queries * group_detr, query_dim)
        self.query_feat = nn.Embedding(num_queries * group_detr, hidden_dim)
        nn.init.constant_(self.refpoint_embed.weight.data, 0)

        self.backbone = backbone
        self.aux_loss = aux_loss
        self.group_detr = group_detr
        self.inference_group_index = 0
        # RF-DETR also returns the encoder-proposal outputs in eval mode (they enter its logged validation loss);
        # here they are computed in training only unless this flag is set.
        self.enc_outputs_in_eval = False

        # iter update
        self.lite_refpoint_refine = lite_refpoint_refine
        if not self.lite_refpoint_refine:
            self.transformer.decoder.bbox_embed = self.bbox_embed
        else:
            self.transformer.decoder.bbox_embed = None

        self.bbox_reparam = bbox_reparam

        # init prior_prob setting for focal loss
        prior_prob = 0.01
        bias_value = -math.log((1 - prior_prob) / prior_prob)
        self.class_embed.bias.data = torch.ones(num_classes) * bias_value

        # init bbox_mebed
        nn.init.constant_(self.bbox_embed.layers[-1].weight.data, 0)
        nn.init.constant_(self.bbox_embed.layers[-1].bias.data, 0)

        # two_stage
        self.two_stage = two_stage
        if self.two_stage:
            self.transformer.enc_out_bbox_embed = nn.ModuleList(
                [copy.deepcopy(self.bbox_embed) for _ in range(group_detr)]
            )
            self.transformer.enc_out_class_embed = nn.ModuleList(
                [copy.deepcopy(self.class_embed) for _ in range(group_detr)]
            )

    def set_inference_group(self, group_index: int) -> None:
        """Select the Group-DETR query group used in eval mode (default 0). Training always uses every group."""
        if isinstance(group_index, bool) or not isinstance(group_index, int):
            raise TypeError(f"group_index must be an integer, got {type(group_index).__name__}")
        if not 0 <= group_index < self.group_detr:
            raise ValueError(f"group_index must be in [0, {self.group_detr}), got {group_index}")
        self.inference_group_index = group_index
        self.transformer.inference_group_index = group_index

    def reinitialize_detection_head(self, num_classes: int) -> None:
        """Resize the class head (and the encoder class heads) to *num_classes* outputs (including background) by
        tiling or truncating the current rows."""
        self.class_embed = _resize_linear(self.class_embed, num_classes)

        if self.two_stage:
            self.transformer.enc_out_class_embed = nn.ModuleList(
                [_resize_linear(m, num_classes) for m in self.transformer.enc_out_class_embed]
            )

    def forward(self, samples: NestedTensor | torch.Tensor | list[torch.Tensor], targets=None) -> dict:
        """The forward expects a NestedTensor (or a [B, 3, H, W] batch / list of [3, H, W] images), which consists of:

           - samples.tensor: batched images, of shape [batch_size x 3 x H x W]
           - samples.mask: a binary mask of shape [batch_size x H x W], containing 1 on padded pixels

        It returns a dict with the following elements:
           - "pred_logits": the classification logits (including no-object) for all queries.
                            Shape= [batch_size x num_queries x num_classes]
           - "pred_boxes": The normalized boxes coordinates for all queries, represented as
                           (center_x, center_y, width, height). These values are normalized in [0, 1], relative to the
                           size of each individual image (disregarding possible padding).
           - "pred_masks": mask logits [batch_size x num_queries x H/4 x W/4] in eval mode; in training the factors
                           {"spatial_features", "query_features", "bias"} of the logits (point-sampled by the losses).
           - "aux_outputs": with aux_loss, a list (one per earlier decoder layer) of dicts with the three keys above.
           - "enc_outputs": two-stage encoder proposals {"pred_logits", "pred_boxes", "pred_masks"} (training only,
                            unless ``enc_outputs_in_eval``).
        In training every query group is returned (num_queries * group_detr queries); in eval one group.
        """
        if isinstance(samples, (list, torch.Tensor)):
            samples = nested_tensor_from_tensor_list(samples)
        features, poss = self.backbone(samples)
        segmentation_feature = features[0]

        srcs = []
        masks = []
        for feat in features:
            src, mask = feat.decompose()
            srcs.append(src)
            masks.append(mask)
            assert mask is not None

        if self.training:
            refpoint_embed_weight = self.refpoint_embed.weight
            query_feat_weight = self.query_feat.weight
        else:
            # only use one group in inference
            self.set_inference_group(self.inference_group_index)
            start = self.inference_group_index * self.num_queries
            refpoint_embed_weight = self.refpoint_embed.weight[start : start + self.num_queries]
            query_feat_weight = self.query_feat.weight[start : start + self.num_queries]

        if self.segmentation_head is not None:
            seg_head_fwd = self.segmentation_head.sparse_forward if self.training else self.segmentation_head.forward

        hs, ref_unsigmoid, hs_enc, ref_enc = self.transformer(
            srcs, masks, poss, refpoint_embed_weight, query_feat_weight
        )

        if self.bbox_reparam:
            outputs_coord_delta = self.bbox_embed(hs)
            outputs_coord_cxcy = outputs_coord_delta[..., :2] * ref_unsigmoid[..., 2:] + ref_unsigmoid[..., :2]
            outputs_coord_wh = outputs_coord_delta[..., 2:].exp() * ref_unsigmoid[..., 2:]
            outputs_coord = torch.concat([outputs_coord_cxcy, outputs_coord_wh], dim=-1)
        else:
            outputs_coord = (self.bbox_embed(hs) + ref_unsigmoid).sigmoid()

        outputs_class = self.class_embed(hs)

        outputs_masks = None
        if self.segmentation_head is not None:
            outputs_masks = seg_head_fwd(segmentation_feature.tensors, hs, samples.tensors.shape[-2:])

        out = {"pred_logits": outputs_class[-1], "pred_boxes": outputs_coord[-1]}
        if outputs_masks is not None:
            out["pred_masks"] = outputs_masks[-1]
        if self.aux_loss:
            out["aux_outputs"] = self._set_aux_loss(outputs_class, outputs_coord, outputs_masks)

        if self.two_stage and (self.training or self.enc_outputs_in_eval):
            group_indices = self.transformer.active_group_indices()
            hs_enc_list = hs_enc.chunk(len(group_indices), dim=1)
            cls_enc = []
            for g_idx, hs_enc_group in zip(group_indices, hs_enc_list, strict=True):
                cls_enc.append(self.transformer.enc_out_class_embed[g_idx](hs_enc_group))
            cls_enc = torch.cat(cls_enc, dim=1)

            out["enc_outputs"] = {"pred_logits": cls_enc, "pred_boxes": ref_enc}
            if self.segmentation_head is not None:
                out["enc_outputs"]["pred_masks"] = seg_head_fwd(
                    segmentation_feature.tensors,
                    [hs_enc],
                    samples.tensors.shape[-2:],
                    skip_blocks=True,
                )[0]

        return out

    def forward_export(self, tensors: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor | None]:
        """The export path (RF-DETR's ``forward_export``), for an ONNX graph of the whole detector: a plain image batch
        with no padding mask, the inference query group, the decoder's last layer only, and the box, class and mask
        heads on that layer. Returns (boxes, class logits, mask logits), equal to the eager forward's ``pred_boxes``,
        ``pred_logits`` and ``pred_masks`` in eval mode with the native top-k proposals."""
        features, poss = self.backbone.forward_export(tensors)
        srcs = [feat.tensors for feat in features]
        self.set_inference_group(self.inference_group_index)
        start = self.inference_group_index * self.num_queries
        refpoint_embed_weight = self.refpoint_embed.weight[start : start + self.num_queries]
        query_feat_weight = self.query_feat.weight[start : start + self.num_queries]

        hs, ref_unsigmoid, _, _ = self.transformer(
            srcs, None, poss, refpoint_embed_weight, query_feat_weight, last_layer_only=True
        )
        if self.bbox_reparam:
            outputs_coord_delta = self.bbox_embed(hs)
            outputs_coord_cxcy = outputs_coord_delta[..., :2] * ref_unsigmoid[..., 2:] + ref_unsigmoid[..., :2]
            outputs_coord_wh = outputs_coord_delta[..., 2:].exp() * ref_unsigmoid[..., 2:]
            outputs_coord = torch.concat([outputs_coord_cxcy, outputs_coord_wh], dim=-1)
        else:
            outputs_coord = (self.bbox_embed(hs) + ref_unsigmoid).sigmoid()
        outputs_class = self.class_embed(hs)
        outputs_masks = None
        if self.segmentation_head is not None:
            outputs_masks = self.segmentation_head.forward_export(srcs[0], hs, tensors.shape[-2:])
        return outputs_coord, outputs_class, outputs_masks

    @torch.jit.unused
    def _set_aux_loss(
        self,
        outputs_class: torch.Tensor,
        outputs_coord: torch.Tensor,
        outputs_masks: list | None,
    ) -> list[dict]:
        # this is a workaround to make torchscript happy, as torchscript
        # doesn't support dictionary with non-homogeneous values, such
        # as a dict having both a Tensor and a list.
        names = ["pred_logits", "pred_boxes"]
        values = [outputs_class[:-1], outputs_coord[:-1]]
        if outputs_masks is not None:
            names.append("pred_masks")
            values.append(outputs_masks[:-1])
        return [{name: value for name, value in zip(names, layer_values)} for layer_values in zip(*values)]

    def _get_backbone_encoder_layers(self) -> nn.ModuleList | None:
        """The DINOv2 blocks (backbone[0].encoder.encoder.encoder.layer)."""
        enc = self.backbone[0].encoder
        if hasattr(enc, "encoder") and hasattr(enc.encoder, "encoder") and hasattr(enc.encoder.encoder, "layer"):
            return enc.encoder.encoder.layer
        return None

    def update_drop_path(self, drop_path_rate: float, vit_encoder_num_layers: int) -> None:
        """Linear drop-path schedule over the encoder blocks: 0 for the first block, ``drop_path_rate`` for the last.
        (A block built with rate 0 has no DropPath module and keeps rate 0.)"""
        layers = self._get_backbone_encoder_layers()
        if layers is None:
            return
        n = min(vit_encoder_num_layers, len(layers))
        dp_rates = [x.item() for x in torch.linspace(0, drop_path_rate, n)]
        for i in range(n):
            if hasattr(layers[i], "drop_path") and hasattr(layers[i].drop_path, "drop_prob"):
                layers[i].drop_path.drop_prob = dp_rates[i]

    def update_dropout(self, drop_rate: float) -> None:
        for module in self.transformer.modules():
            if isinstance(module, nn.Dropout):
                module.p = drop_rate


def build_detector(
    arch: str,
    num_classes: int,
    group_detr: int = GROUP_DETR,
    proposal_iou_threshold: float | None = None,
    drop_path: float = 0.0,
) -> LWDETR:
    """One of the three RF-DETR-Seg Small detectors (``ARCHS``): "baseline", "coref" (DGC) or "coref_hr".

    Args:
        arch: key of ``ARCHS``.
        num_classes: number of object categories C; the class head has C + 1 outputs.
        group_detr: query groups in training (13); inference uses group 0 (the first ``NUM_QUERIES`` queries).
        proposal_iou_threshold: tau of the eval-mode proposal selection (P); None = native top-k. It can be changed
            later through ``model.transformer.proposal_iou_threshold``.
        drop_path: maximum stochastic-depth rate of the encoder (linear over the blocks, 0 for the first).
    """
    if arch not in ARCHS:
        raise ValueError(f"unknown detector {arch!r}; expected one of {sorted(ARCHS)}")
    preset = ARCHS[arch]
    # the `num_classes` naming here is somewhat misleading.
    # it indeed corresponds to `max_obj_id + 1`, where max_obj_id
    # is the maximum id for a class in your dataset. For example,
    # COCO has a max_obj_id of 90, so we pass `num_classes` to be 91.
    # As another example, for a dataset that has a single class with id 1,
    # you should pass `num_classes` to be 2 (max_obj_id + 1).
    # For more details on this, check the following discussion
    # https://github.com/facebookresearch/detr/issues/108#issuecomment-650269223
    # (RF-DETR passes args.num_classes + 1, as here: the class head has C + 1 outputs.)
    backbone = build_backbone(
        encoder=ENCODER,
        out_channels=HIDDEN_DIM,
        out_feature_indexes=OUT_FEATURE_INDEXES,
        projector_scale=PROJECTOR_SCALE,
        hidden_dim=HIDDEN_DIM,
        position_embedding=POSITION_EMBEDDING,
        layer_norm=LAYER_NORM,
        patch_size=PATCH_SIZE,
        num_windows=preset["num_windows"],
        positional_encoding_size=preset["positional_encoding_size"],
        drop_path=drop_path,
        encoder_input_side=preset["encoder_input"],
    )
    transformer = Transformer(
        d_model=HIDDEN_DIM,
        sa_nhead=SA_NHEADS,
        ca_nhead=CA_NHEADS,
        num_queries=NUM_QUERIES,
        dropout=DROPOUT,
        dim_feedforward=DIM_FEEDFORWARD,
        num_decoder_layers=DEC_LAYERS,
        return_intermediate_dec=True,
        group_detr=group_detr,
        two_stage=TWO_STAGE,
        num_feature_levels=len(PROJECTOR_SCALE),
        dec_n_points=DEC_N_POINTS,
        lite_refpoint_refine=LITE_REFPOINT_REFINE,
        decoder_norm_type=DECODER_NORM,
        bbox_reparam=BBOX_REPARAM,
        proposal_iou_threshold=proposal_iou_threshold,
    )
    segmentation_head = (
        SegmentationHead(HIDDEN_DIM, DEC_LAYERS, downsample_ratio=MASK_DOWNSAMPLE_RATIO) if SEGMENTATION_HEAD else None
    )
    model = LWDETR(
        backbone,
        transformer,
        segmentation_head,
        num_classes=num_classes + 1,
        num_queries=NUM_QUERIES,
        aux_loss=AUX_LOSS,
        group_detr=group_detr,
        two_stage=TWO_STAGE,
        lite_refpoint_refine=LITE_REFPOINT_REFINE,
        bbox_reparam=BBOX_REPARAM,
    )
    model.arch = arch
    model.frame = preset["frame"]
    return model


def clean_rfdetr_state_dict(state_dict: dict) -> dict:
    """An RF-DETR(-Seg) checkpoint state dict of the three detectors without the keys this model does not have: the
    keypoint mask buffer ``_kp_active_mask`` (empty: no keypoints) and the inert ``uw_sis_aqua_atd.*`` module of the
    baseline / coref_hr training runs. Any other unknown key is kept (strict loading then reports it)."""
    out = {}
    for k, v in state_dict.items():
        if k == "_kp_active_mask":
            if v.numel():
                raise ValueError("the checkpoint has a non-empty keypoint schema (_kp_active_mask)")
            continue
        if k.startswith("uw_sis_aqua_atd."):
            continue
        out[k] = v
    return out
