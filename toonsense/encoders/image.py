"""Frozen pretrained image encoders.

  clip_b32     CLIP ViT-B/32   projected image embedding (512)
  clip_b16     CLIP ViT-B/16   projected image embedding (512)
  clip_l14     CLIP ViT-L/14   projected image embedding (768)
  dinov2_base  DINOv2 ViT-B/14 [CLS] ++ mean(patch tokens) (1536) - standard DINOv2 linear-probe feature
  resnet50     ResNet-50 (torchvision IMAGENET1K_V2) global-average-pooled (2048)

Preprocessing is identical for train/val/test and for every encoder family:
  load RGB (alpha -> white) -> pad to square (white, NO centre crop, so border text survives)
  -> bicubic resize to the encoder's input size -> normalise with the encoder's own mean/std.
Only mean/std/size are taken from each model's processor config; its resize/crop is bypassed.
"""
from __future__ import annotations

import gc

import numpy as np

from ..image_prep import square_resize

IMAGE_ENCODERS: dict[str, dict] = {
    "clip_b32": {"model_id": "openai/clip-vit-base-patch32", "family": "clip"},
    "clip_b16": {"model_id": "openai/clip-vit-base-patch16", "family": "clip"},
    "clip_l14": {"model_id": "openai/clip-vit-large-patch14", "family": "clip"},
    "dinov2_base": {"model_id": "facebook/dinov2-base", "family": "dinov2"},
    "resnet50": {"model_id": "torchvision/resnet50/IMAGENET1K_V2", "family": "torchvision"},
}

IMAGENET_MEAN = [0.485, 0.456, 0.406]
IMAGENET_STD = [0.229, 0.224, 0.225]


class ImageEncoder:
    modality = "image"

    def __init__(self, name: str, spec: dict):
        self.name, self.spec = name, spec
        self.model_id, self.family = spec["model_id"], spec["family"]
        self.model = None
        self.size, self.mean, self.std = 224, IMAGENET_MEAN, IMAGENET_STD

    def load(self):
        import torch

        self.device = "cuda" if torch.cuda.is_available() else "cpu"
        if self.family == "torchvision":
            from torchvision.models import ResNet50_Weights, resnet50

            m = resnet50(weights=ResNet50_Weights.IMAGENET1K_V2)
            m.fc = torch.nn.Identity()
            self.model = m
        else:
            from transformers import AutoImageProcessor

            proc = AutoImageProcessor.from_pretrained(self.model_id)
            self.mean, self.std = list(proc.image_mean), list(proc.image_std)
            crop = getattr(proc, "crop_size", None) or {}
            self.size = int(crop.get("height", 224)) if isinstance(crop, dict) else 224
            if self.family == "clip":
                from transformers import CLIPVisionModelWithProjection

                self.model = CLIPVisionModelWithProjection.from_pretrained(self.model_id)
            else:
                from transformers import AutoModel

                self.model = AutoModel.from_pretrained(self.model_id)
        self.model = self.model.to(self.device).eval()
        for p in self.model.parameters():
            p.requires_grad_(False)
        return self

    def preprocess(self, images) -> "torch.Tensor":  # noqa: F821
        import torch

        arrs = [np.asarray(square_resize(im, self.size), dtype=np.float32) / 255.0 for im in images]
        x = torch.from_numpy(np.stack(arrs)).permute(0, 3, 1, 2)
        mean = torch.tensor(self.mean).view(1, 3, 1, 1)
        std = torch.tensor(self.std).view(1, 3, 1, 1)
        return ((x - mean) / std).to(self.device)

    def forward_features(self, x):
        """Feature tensor from preprocessed pixels (kept separate so explainability can reuse it)."""
        import torch

        if self.family == "torchvision":
            return self.model(x)
        out = self.model(pixel_values=x)
        if self.family == "clip":
            return out.image_embeds
        h = out.last_hidden_state  # dinov2
        return torch.cat([h[:, 0], h[:, 1:].mean(1)], dim=-1)

    def forward_with_activations(self, x):
        """(features, src, to_grid) for Grad-CAM. Call with gradients enabled.

        `src` is the activation tensor that lies ON the path to `features` (so it receives a gradient
        after backward; call src.retain_grad() first); `to_grid(t)` maps src - or its .grad - to
        [B, C, g, g]. Reshaping src *before* backward would create a side branch with no gradient.
        ViTs: tokens entering the LAST block (hidden_states[-2]); the last block's own output patch
        tokens do not influence the [CLS]-based embedding, so their gradients would be zero.
        ResNet: output of layer4.
        """
        import torch

        if self.family == "torchvision":
            m = self.model
            h = m.maxpool(m.relu(m.bn1(m.conv1(x))))
            act = m.layer4(m.layer3(m.layer2(m.layer1(h))))
            return torch.flatten(m.avgpool(act), 1), act, (lambda t: t)
        out = self.model(pixel_values=x, output_hidden_states=True)
        if self.family == "clip":
            feats = out.image_embeds
        else:
            h = out.last_hidden_state
            feats = torch.cat([h[:, 0], h[:, 1:].mean(1)], dim=-1)
        src = out.hidden_states[-2]

        def to_grid(t):
            tok = t[:, 1:]
            g = int(round(tok.shape[1] ** 0.5))
            return tok[:, : g * g].transpose(1, 2).reshape(tok.shape[0], tok.shape[2], g, g)

        return feats, src, to_grid

    def encode(self, images) -> np.ndarray:
        import torch

        with torch.inference_mode():
            return self.forward_features(self.preprocess(images)).float().cpu().numpy()

    def meta(self) -> dict:
        cfg = getattr(self.model, "config", None)
        return {
            "name": self.name, "modality": "image", "model_id": self.model_id, "family": self.family,
            "revision": getattr(cfg, "_commit_hash", None),
            "input_size": self.size, "mean": self.mean, "std": self.std,
            "preprocessing": "RGB(alpha->white) -> pad-to-square(white) -> bicubic resize -> normalise; no centre crop",
            "n_params_m": round(sum(p.numel() for p in self.model.parameters()) / 1e6, 1) if self.model else None,
        }

    def unload(self):
        self.model = None
        gc.collect()


def build_image_encoder(name: str) -> ImageEncoder:
    if name not in IMAGE_ENCODERS:
        raise KeyError(f"unknown image encoder {name}; options: {list(IMAGE_ENCODERS)}")
    return ImageEncoder(name, IMAGE_ENCODERS[name])
