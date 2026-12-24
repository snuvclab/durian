"""The Stable Diffusion 1.5 UNet behind Durian's two ReferenceNets and its video denoiser.

A ReferenceNet records the input of every self-attention layer. The denoiser appends those records to the keys
and values of its own self-attention, and attends along time with motion modules.
"""
import math
from functools import lru_cache

import torch
import torch.nn.functional as F
from einops import rearrange
from torch import nn

CHANNELS = (320, 640, 1280, 1280)


class Attention(nn.Module):
    def __init__(self, dim, context_dim=None, heads=8):
        super().__init__()
        self.heads = heads
        self.to_q = nn.Linear(dim, dim, bias=False)
        self.to_k = nn.Linear(context_dim or dim, dim, bias=False)
        self.to_v = nn.Linear(context_dim or dim, dim, bias=False)
        self.to_out = nn.Linear(dim, dim)

    def forward(self, x, context=None):
        context = x if context is None else context
        q, k, v = (rearrange(t, "b n (h c) -> b h n c", h=self.heads)
                   for t in (self.to_q(x), self.to_k(context), self.to_v(context)))
        return self.to_out(rearrange(F.scaled_dot_product_attention(q, k, v), "b h n c -> b n (h c)"))


class FeedForward(nn.Module):
    def __init__(self, dim):
        super().__init__()
        self.proj_in = nn.Linear(dim, 8 * dim)
        self.proj_out = nn.Linear(4 * dim, dim)

    def forward(self, x):
        x, gate = self.proj_in(x).chunk(2, dim=-1)
        return self.proj_out(x * F.gelu(gate))


class SpatialTransformer(nn.Module):
    """Self-attention, cross-attention (with a context) and feed-forward over the pixels of each image."""

    def __init__(self, dim, context_dim=None):
        super().__init__()
        self.norm = nn.GroupNorm(32, dim, eps=1e-6)
        self.proj_in = nn.Conv2d(dim, dim, 1)
        self.norm1 = nn.LayerNorm(dim)
        self.attn1 = Attention(dim)
        if context_dim:
            self.norm2 = nn.LayerNorm(dim)
            self.attn2 = Attention(dim, context_dim)
        self.norm3 = nn.LayerNorm(dim)
        self.ff = FeedForward(dim)
        self.proj_out = nn.Conv2d(dim, dim, 1)

    def forward(self, image, context=None, records=None, references=None):
        x = rearrange(self.proj_in(self.norm(image)), "b c h w -> b (h w) c")
        h = self.norm1(x)
        if records is not None:
            records.append(h)
        if references is None:
            x = x + self.attn1(h)
        else:  # the unconditional half of the batch sees no references
            uncond, cond = h.chunk(2)
            reference = next(references).expand(len(cond), -1, -1)
            x = x + torch.cat([self.attn1(uncond), self.attn1(cond, torch.cat([cond, reference], dim=1))])
        if context is not None:
            x = x + self.attn2(self.norm2(x), context)
        x = x + self.ff(self.norm3(x))
        return image + self.proj_out(rearrange(x, "b (h w) c -> b c h w", h=image.shape[2]))


@lru_cache
def frame_positions(frames, dim):
    angles = torch.arange(frames)[:, None] * torch.exp(torch.arange(0, dim, 2) * (-math.log(10000.0) / dim))
    return torch.stack([angles.sin(), angles.cos()], dim=-1).flatten(1)


class MotionModule(nn.Module):
    """Two self-attention layers and a feed-forward along the frames of every pixel."""

    def __init__(self, dim):
        super().__init__()
        self.norm = nn.GroupNorm(32, dim, eps=1e-6)
        self.proj_in = nn.Linear(dim, dim)
        self.norms = nn.ModuleList(nn.LayerNorm(dim) for _ in range(2))
        self.attentions = nn.ModuleList(Attention(dim) for _ in range(2))
        self.ff_norm = nn.LayerNorm(dim)
        self.ff = FeedForward(dim)
        self.proj_out = nn.Linear(dim, dim)

    def forward(self, image, frames):
        height = image.shape[2]
        x = self.proj_in(rearrange(self.norm(image), "bf c h w -> bf (h w) c"))
        x = rearrange(x, "(b f) n c -> (b n) f c", f=frames)
        positions = frame_positions(frames, x.shape[-1]).to(x)
        for norm, attention in zip(self.norms, self.attentions):
            x = x + attention(norm(x) + positions)
        x = self.proj_out(x + self.ff(self.ff_norm(x)))
        return image + rearrange(x, "(b h w) f c -> (b f) c h w", h=height, w=image.shape[3])


class ResnetBlock(nn.Module):
    def __init__(self, dim_in, dim):
        super().__init__()
        self.norm1 = nn.GroupNorm(32, dim_in)
        self.conv1 = nn.Conv2d(dim_in, dim, 3, padding=1)
        self.time_proj = nn.Linear(1280, dim)
        self.norm2 = nn.GroupNorm(32, dim)
        self.conv2 = nn.Conv2d(dim, dim, 3, padding=1)
        self.shortcut = nn.Conv2d(dim_in, dim, 1) if dim_in != dim else nn.Identity()

    def forward(self, x, time):
        h = self.conv1(F.silu(self.norm1(x))) + self.time_proj(F.silu(time))[..., None, None]
        return self.shortcut(x) + self.conv2(F.silu(self.norm2(h)))


class Stage(nn.Module):
    """One block of the UNet: rows of ResNet block, spatial transformer and motion module."""

    def __init__(self, dims_in, dim, attention, motion, resample=None):
        super().__init__()
        self.resnets = nn.ModuleList(ResnetBlock(d, dim) for d in dims_in)
        self.attentions = nn.ModuleList(SpatialTransformer(dim, 768) for _ in dims_in if attention)
        self.motions = nn.ModuleList(MotionModule(dim) for _ in dims_in if motion)
        self.resample = resample

    def row(self, i, x, time, frames, **attention):
        x = self.resnets[i](x, time)
        if self.attentions:
            x = self.attentions[i](x, **attention)
        if self.motions:
            x = self.motions[i](x, frames)
        return x


class UNet(nn.Module):
    """`out_channels=None` makes a ReferenceNet: it returns its records instead of a prediction."""

    def __init__(self, in_channels, out_channels=None, motion=False):
        super().__init__()
        self.conv_in = nn.Conv2d(in_channels, CHANNELS[0], 3, padding=1)
        self.time_embedding = nn.Sequential(nn.Linear(CHANNELS[0], 1280), nn.SiLU(), nn.Linear(1280, 1280))
        last = len(CHANNELS) - 1

        self.down = nn.ModuleList()
        dim_in, skips = CHANNELS[0], [CHANNELS[0]]
        for i, dim in enumerate(CHANNELS):
            downsample = nn.Conv2d(dim, dim, 3, stride=2, padding=1) if i < last else None
            self.down.append(Stage([dim_in, dim], dim, i < last, motion, downsample))
            skips += [dim] * (3 if downsample else 2)
            dim_in = dim

        self.mid = Stage([dim_in], dim_in, True, motion)
        self.mid_resnet = ResnetBlock(dim_in, dim_in)

        self.up = nn.ModuleList()
        for i, dim in enumerate(reversed(CHANNELS)):
            dims_in = [d + skips.pop() for d in (dim_in, dim, dim)]
            upsample = nn.Conv2d(dim, dim, 3, padding=1) if i < last else None
            self.up.append(Stage(dims_in, dim, i > 0, motion, upsample))
            dim_in = dim

        if out_channels:
            self.norm_out = nn.GroupNorm(32, dim_in)
            self.conv_out = nn.Conv2d(dim_in, out_channels, 3, padding=1)
        self.is_reference = out_channels is None

    def embed_time(self, timestep):
        half = CHANNELS[0] // 2
        frequencies = torch.exp(-math.log(10000) * torch.arange(half, device=timestep.device) / half)
        angles = timestep.float() * frequencies
        return self.time_embedding(torch.cat([angles.cos(), angles.sin()])[None].to(self.conv_in.weight.dtype))

    def forward(self, x, timestep, context, frames=1, pose=None, references=None):
        """x: (batch * frames, channels, height, width); context: (batch, tokens, 768); pose: features added after
        the first convolution; references: one tensor (1, tokens, channels) per self-attention layer."""
        records = [] if self.is_reference else None
        args = dict(time=self.embed_time(timestep), frames=frames, context=context.repeat_interleave(frames, dim=0),
                    records=records, references=None if references is None else iter(references))
        x = self.conv_in(x)
        if pose is not None:
            x = x + pose

        skips = [x]
        for stage in self.down:
            for i in range(len(stage.resnets)):
                x = stage.row(i, x, **args)
                skips.append(x)
            if stage.resample:
                x = stage.resample(x)
                skips.append(x)

        x = self.mid_resnet(self.mid.row(0, x, **args), args["time"])

        for stage in self.up:
            for i in range(len(stage.resnets)):
                x = stage.row(i, torch.cat([x, skips.pop()], dim=1), **args)
            if stage.resample:
                x = stage.resample(F.interpolate(x, scale_factor=2.0, mode="nearest"))

        return records if self.is_reference else self.conv_out(F.silu(self.norm_out(x)))


class PoseEncoder(nn.Module):
    """Turns drawn keypoints (batch, 3, 512, 512) into features for the denoiser's first layer."""

    def __init__(self, dims=(16, 32, 96, 256)):
        super().__init__()
        self.conv_in = nn.Conv2d(3, dims[0], 3, padding=1)
        self.convs = nn.ModuleList()
        for a, b in zip(dims, dims[1:]):
            self.convs += [nn.Conv2d(a, a, 3, padding=1), nn.Conv2d(a, b, 3, padding=1, stride=2)]
        self.attention = SpatialTransformer(dims[-1])
        self.conv_out = nn.Conv2d(dims[-1], CHANNELS[0], 3, padding=1)

    def forward(self, x):
        x = F.silu(self.conv_in(x))
        for conv in self.convs:
            x = F.silu(conv(x))
        return self.conv_out(self.attention(x))
