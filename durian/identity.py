"""Identity tokens for the denoiser: an ArcFace embedding refined with the CLIP embedding of the same face."""
import torch
import torch.nn.functional as F
from einops import rearrange
from torch import nn


class PerceiverLayer(nn.Module):
    def __init__(self, dim=768, heads=12, dim_head=64):
        super().__init__()
        self.heads = heads
        self.context_norm = nn.LayerNorm(dim)
        self.norm = nn.LayerNorm(dim)
        self.to_q = nn.Linear(dim, heads * dim_head, bias=False)
        self.to_kv = nn.Linear(dim, 2 * heads * dim_head, bias=False)
        self.to_out = nn.Linear(heads * dim_head, dim, bias=False)
        self.ff = nn.Sequential(nn.LayerNorm(dim), nn.Linear(dim, 4 * dim, bias=False), nn.GELU(),
                                nn.Linear(4 * dim, dim, bias=False))

    def forward(self, x, context):
        h = self.norm(x)
        k, v = self.to_kv(torch.cat([self.context_norm(context), h], dim=1)).chunk(2, dim=-1)
        q, k, v = (rearrange(t, "b n (h c) -> b h n c", h=self.heads) for t in (self.to_q(h), k, v))
        x = x + self.to_out(rearrange(F.scaled_dot_product_attention(q, k, v), "b h n c -> b n (h c)"))
        return x + self.ff(x)


class IdentityEncoder(nn.Module):
    def __init__(self, dim=768, tokens=4, depth=4):
        super().__init__()
        self.tokens = tokens
        self.arcface_proj = nn.Sequential(nn.Linear(512, 1024), nn.GELU(), nn.Linear(1024, dim * tokens))
        self.arcface_norm = nn.LayerNorm(dim)
        self.clip_proj = nn.Linear(dim, dim)
        self.layers = nn.ModuleList(PerceiverLayer(dim) for _ in range(depth))
        self.proj_out = nn.Linear(dim, dim)
        self.norm_out = nn.LayerNorm(dim)

    def forward(self, arcface, clip):
        """arcface: (1, 512); clip: (1, 1, 768). Returns (1, tokens, 768)."""
        x = self.arcface_norm(rearrange(self.arcface_proj(arcface), "b (n c) -> b n c", n=self.tokens))
        context = self.clip_proj(clip)
        for layer in self.layers:
            x = layer(x, context)
        return self.norm_out(self.proj_out(x))
