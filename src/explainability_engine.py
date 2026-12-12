"""Heatmaps explaining each model's prediction (FR-3).

ResNet50 and Swin-T use Grad-CAM. ViT-B/16 uses attention rollout (Abnar & Zuidema, 2020).
Swin's attention is computed inside shifted local windows, so there is no global
token-to-token matrix to roll out; Grad-CAM on its last stage is the standard choice.
"""
import matplotlib
import numpy as np
import torch
import torch.nn as nn
from PIL import Image


class ExplainabilityEngine:
    """Produces a heatmap for one model's prediction and overlays it on the X-ray."""

    def __init__(self, model: nn.Module, model_type: str, colormap: str = "jet", alpha: float = 0.5):
        if model_type not in {"cnn", "vit", "swin"}:
            raise ValueError(f"Unknown model type: {model_type}")
        self.model = model
        self.model_type = model_type
        self.colormap = matplotlib.colormaps[colormap]
        self.alpha = alpha
        if model_type == "vit":
            # timm's fused attention kernel never materialises the attention matrix; turn it off so we can hook it.
            for block in model.blocks:
                block.attn.fused_attn = False

    def explain(self, tensor: torch.Tensor, class_idx: int) -> np.ndarray:
        """Heatmap in [0, 1] using the method that suits this model type."""
        if self.model_type == "vit":
            return self.compute_attention_rollout(tensor)
        return self.compute_gradcam(tensor, class_idx)

    def compute_gradcam(self, tensor: torch.Tensor, class_idx: int) -> np.ndarray:
        """Grad-CAM on the last stage (ResNet50 layer4, Swin-T layers[-1]); a 7x7 map in [0, 1]."""
        layer = self.model.layer4 if self.model_type == "cnn" else self.model.layers[-1]
        captured = {}
        handle = layer.register_forward_hook(lambda _m, _i, out: captured.update(act=out))
        try:
            with torch.enable_grad():
                logits = self.model(tensor)
                activations = captured["act"]
                # autograd.grad instead of backward() so parameter .grad buffers stay untouched.
                (gradients,) = torch.autograd.grad(logits[0, class_idx], activations)
        finally:
            handle.remove()

        if self.model_type == "swin":
            # timm Swin stages output channels-last [B, H, W, C].
            activations = activations.permute(0, 3, 1, 2)
            gradients = gradients.permute(0, 3, 1, 2)

        weights = gradients.mean(dim=(2, 3), keepdim=True)
        cam = torch.relu((weights * activations).sum(dim=1))[0]
        return _normalize(cam.detach().cpu().numpy())

    def compute_attention_rollout(self, tensor: torch.Tensor) -> np.ndarray:
        """Attention flow from the [CLS] token to each patch across all ViT blocks; a 14x14 map in [0, 1]."""
        attentions = []
        handles = [
            block.attn.attn_drop.register_forward_hook(lambda _m, _i, out: attentions.append(out.detach()))
            for block in self.model.blocks
        ]
        try:
            with torch.no_grad():
                self.model(tensor)
        finally:
            for handle in handles:
                handle.remove()

        tokens = attentions[0].shape[-1]
        identity = torch.eye(tokens)
        rollout = identity
        for attn in attentions:
            # Average heads, add the residual path, re-normalise rows.
            a = 0.5 * attn[0].mean(dim=0).cpu() + 0.5 * identity
            a = a / a.sum(dim=-1, keepdim=True)
            rollout = a @ rollout

        prefix = getattr(self.model, "num_prefix_tokens", 1)
        cls_to_patches = rollout[0, prefix:]
        side = int(cls_to_patches.numel() ** 0.5)
        return _normalize(cls_to_patches.reshape(side, side).numpy())

    def overlay_heatmap(self, heatmap: np.ndarray, original_image: Image.Image) -> Image.Image:
        """Resize the heatmap to the image, colour it and blend it in at `alpha` opacity."""
        size = original_image.size
        resized = np.asarray(Image.fromarray(heatmap.astype(np.float32), mode="F").resize(size, Image.BILINEAR))
        colored = (self.colormap(np.clip(resized, 0, 1))[..., :3] * 255).astype(np.float32)
        base = np.asarray(original_image.convert("RGB"), dtype=np.float32)
        blended = (1 - self.alpha) * base + self.alpha * colored
        return Image.fromarray(blended.astype(np.uint8))


def _normalize(cam: np.ndarray) -> np.ndarray:
    cam = cam - cam.min()
    peak = cam.max()
    return cam / peak if peak > 0 else cam
