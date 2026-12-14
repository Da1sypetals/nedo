"""Batched training-free NeDO forward pass for B independent 4-node ABD proxy tetrahedra."""
from __future__ import annotations

import math

import torch

from ..nn.network import LearnedOptimizer, soft_clip
from ..state import History


class ABDOptimizer:
    """Zero-retraining batched NeDO inference for B ABD bodies (each a K_4 proxy tetrahedron).

    Shares the exact pretrained LearnedOptimizer weights trained on cloth.
    Each body b in {0..B-1} independently normalizes its gradient RMS and maintains its
    own adaptive log_scale[b] (shape (B, 1, 3)), matching the multi-object strategy in
    Appendix B of the NeDO paper. Because every node of a K_4 graph with self-loops is
    adjacent to all 4 nodes of its body, graph mean aggregation reduces to an exact
    dense mean over dim=1 with zero sparse gather overhead.
    """

    def __init__(self, network: LearnedOptimizer, *, min_log_scale: float = math.log(1e-5)):
        self.network = network
        self.min_log_scale = min_log_scale

    @torch.no_grad()
    def __call__(
        self,
        *,
        gradient: torch.Tensor,   # (B, 4, 3) float32
        history: History,         # last_gradient (B, 4, 3), last_update (B, 4, 3), log_scale (B, 1, 3)
        pinned: torch.Tensor,     # (B,) bool
    ) -> tuple[torch.Tensor, History]:
        # Mask pinned bodies (all 4 nodes of a pinned body have zero gradient/update).
        mask = pinned[:, None, None]  # (B, 1, 1)
        raw_gradient = gradient.detach().masked_fill(mask, 0.0)

        # Per-body free-node RMS matching nedo.nn.network.free_rms exactly.
        peak = raw_gradient.abs().amax(dim=(1, 2), keepdim=True)  # (B, 1, 1)
        scaled = raw_gradient / torch.where(peak > 0, peak, torch.ones_like(peak))
        # Each unpinned body has 4 free nodes * 3 coords = 12 entries.
        mean_square = scaled.square().sum(dim=(1, 2), keepdim=True) / 12.0
        tiny = torch.finfo(raw_gradient.dtype).tiny
        gradient_rms = (peak * mean_square.clamp_min(tiny).sqrt()).clamp_min(tiny)

        update_scale = history.log_scale.exp().clamp_min(tiny)  # (B, 1, 3)
        features = torch.cat(
            (
                soft_clip(raw_gradient / gradient_rms),
                soft_clip(history.last_gradient.masked_fill(mask, 0.0) / gradient_rms),
                soft_clip(history.last_update.masked_fill(mask, 0.0) / update_scale),
            ),
            dim=-1,
        )  # (B, 4, 9)

        net = self.network
        dtype = net.input_encoder[0].weight.dtype
        hidden = net.input_encoder(features.to(dtype))  # (B, 4, width)
        for block in net.blocks:
            # Exact K_4 + self-loop mean aggregation across the 4 proxy nodes of each body.
            mean = block.norm1(hidden).mean(dim=1, keepdim=True).expand_as(hidden)
            hidden = hidden + block.projection(mean)
            hidden = hidden + block.mlp(block.norm2(hidden))
        normalized = net.output_norm(hidden)
        direction = torch.tanh(net.direction_head(normalized)).to(raw_gradient.dtype)  # (B, 4, 3)

        controller = net.scale_controller(normalized.mean(dim=1, keepdim=True)).to(history.log_scale.dtype)
        log_scale = (history.log_scale + controller).clamp_min(self.min_log_scale)
        update = (log_scale.exp() * direction).masked_fill(mask, 0.0)
        return update, History(raw_gradient, update, log_scale)
