# -*- coding: utf-8 -*-
"""
DINOv2 semantic segmentation on carbonate thin sections (Stage A of the SAM 2 + DINO plan).

A frozen DINOv2 ViT with a light head on its patch tokens. Everything else (data, stratified
K-fold CV, augmentation flags, class weights, metrics, per-class IoU logging, tiled eval,
prediction panels, wandb) is swin_training_pipeline_221.py: this script swaps in the model and
then runs that pipeline's main(), so results are directly comparable to the Swin/UPerNet runs.
All of that pipeline's flags work here.

Heads:
  linear   1x1 conv on the last layer's patch tokens (DINOv2's standard linear probe).
  linear4  1x1 conv on the last 4 layers' patch tokens concatenated (DINOv2's "+ms" probe;
           usually a few mIoU points better at negligible cost). Default.
Patch size is 14, so logits come out at 1/14 resolution and are bilinearly upsampled.

Example (Lightning):
    python code/model_training_pipeline/dino_semantic_pipeline_221.py \
      --dino base --head linear4 \
      --img_dir ~/petro_data/labeled/img --mask_dir ~/petro_data/labeled/masks_machine \
      --ignore_artifacts --epochs 30 --batch_size 8 --lr 1e-3 \
      --output_dir ~/petro_data/model_outputs/dino_v2b_linear4
"""

from __future__ import annotations

import argparse
import sys
from types import SimpleNamespace

import torch
import torch.nn as nn
import torch.nn.functional as F

import swin_training_pipeline_221 as base

DINO_MODELS = {
    "small": "facebook/dinov2-small",
    "base": "facebook/dinov2-base",
    "large": "facebook/dinov2-large",
}
PATCH = 14


class DinoSemanticSegmentation(nn.Module):
    """Mimics the bits of UperNetForSemanticSegmentation the Swin pipeline uses:
    forward(pixel_values, labels=None) -> object with .logits (and .loss when labels are
    given), a .backbone attribute, and .config.num_labels."""

    def __init__(self, model_id: str, num_classes: int, ignore_index: int, head: str, unfreeze_last: int):
        super().__init__()
        from transformers import Dinov2Model

        self.backbone = Dinov2Model.from_pretrained(model_id)
        self.config = SimpleNamespace(num_labels=num_classes)
        self.ignore_index = ignore_index
        self.n_layers = 4 if head == "linear4" else 1
        dim = self.backbone.config.hidden_size * self.n_layers
        self.head = nn.Sequential(nn.BatchNorm2d(dim), nn.Conv2d(dim, num_classes, kernel_size=1))

        for p in self.backbone.parameters():
            p.requires_grad = False
        if unfreeze_last > 0:
            for blk in self.backbone.encoder.layer[-unfreeze_last:]:
                for p in blk.parameters():
                    p.requires_grad = True
            for p in self.backbone.layernorm.parameters():
                p.requires_grad = True
        self.frozen = unfreeze_last == 0

    def train(self, mode: bool = True):
        super().train(mode)
        if self.frozen:
            self.backbone.eval()  # fully frozen: keep dropout etc. off
        return self

    def _features(self, x: torch.Tensor) -> torch.Tensor:
        out = self.backbone(pixel_values=x, output_hidden_states=True)
        h, w = x.shape[-2] // PATCH, x.shape[-1] // PATCH
        feats = []
        for hs in out.hidden_states[-self.n_layers:]:
            hs = self.backbone.layernorm(hs)[:, 1:, :]  # drop CLS
            feats.append(hs.transpose(1, 2).reshape(hs.shape[0], -1, h, w))
        return torch.cat(feats, dim=1)

    def forward(self, pixel_values: torch.Tensor, labels: torch.Tensor | None = None):
        H, W = pixel_values.shape[-2:]
        # Pad to a multiple of the patch size so no border pixels are dropped.
        ph, pw = (-H) % PATCH, (-W) % PATCH
        x = F.pad(pixel_values, (0, pw, 0, ph), mode="reflect") if (ph or pw) else pixel_values
        if self.frozen:
            with torch.no_grad():
                feats = self._features(x)
        else:
            feats = self._features(x)
        logits = self.head(feats)
        logits = F.interpolate(logits, size=x.shape[-2:], mode="bilinear", align_corners=False)[..., :H, :W]
        loss = None
        if labels is not None:
            loss = F.cross_entropy(logits, labels, ignore_index=self.ignore_index)
        return SimpleNamespace(logits=logits, loss=loss)


def main() -> None:
    p = argparse.ArgumentParser(add_help=False)
    p.add_argument("--dino", choices=sorted(DINO_MODELS), default="base")
    p.add_argument("--head", choices=["linear", "linear4"], default="linear4")
    p.add_argument("--unfreeze_last", type=int, default=0,
                   help="Fine-tune the last N transformer blocks (0 = frozen backbone).")
    dino_args, rest = p.parse_known_args()
    model_id = DINO_MODELS[dino_args.dino]

    def get_model(num_classes, ignore_index=base.IGNORE_INDEX, backbone_id=None, out_indices=None):
        model = DinoSemanticSegmentation(model_id, num_classes, ignore_index, dino_args.head,
                                         dino_args.unfreeze_last)
        n_train = sum(p.numel() for p in model.parameters() if p.requires_grad)
        print(f"[dino] {model_id} | head={dino_args.head} | unfreeze_last={dino_args.unfreeze_last} | "
              f"trainable params={n_train / 1e6:.2f}M")
        return model

    def no_ssl_checkpoint(model, checkpoint_path):
        raise SystemExit("--backbone_checkpoint is for Swin SSL checkpoints; not supported with DINOv2.")

    base.get_model_semantic_segmentation = get_model
    base.load_ssl_backbone_checkpoint = no_ssl_checkpoint
    sys.argv = [sys.argv[0]] + rest + ["--backbone_id", model_id]
    base.main()


if __name__ == "__main__":
    main()
