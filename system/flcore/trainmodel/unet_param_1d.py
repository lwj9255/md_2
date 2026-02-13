# system/flcore/trainmodel/unet_param_1d.py
# -*- coding: utf-8 -*-
"""
FedMD 扩散去噪网络：1D U-Net（面向“模型参数向量”而不是图像）
--------------------------------------------------------------------
为什么用 1D U-Net？
- FedMD 的扩散对象是联邦模型参数 θ（展平后维度 P），而不是图像像素。
- 联邦模型可能是 CNN / MLR / ResNet18 等，但只要服务端/客户端对参数使用一致的“展平顺序”
  （建议统一用 torch.nn.utils.parameters_to_vector），就能得到同一意义的 1D 向量输入。
- 本实现对输入长度 P 不做固定假设：只要 forward 时给 [B, P] 或 [B, 1, P]，即可工作。
- 通过“自动 padding 到 2^L 的倍数 + 输出裁剪回原长度”，适配任意 P（避免下采样/上采样长度对不齐）。

输入输出约定
- x: [B, P] 或 [B, 1, P]（P 为模型参数展平长度）
- t: [B] 或标量（扩散步，整数 or float 都可；建议传 int tensor）
- 输出: 与输入同形状（默认返回 [B, P]）

注意事项
- 对非常大的 P（例如 ResNet18 展平参数）1D 卷积依然可能很吃显存/时间。
  这是“参数空间建模”的固有限制；后续可以结合“分块/只共享块策略”减负（你后续章节会做）。
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import List, Tuple, Union

import math
import torch
import torch.nn as nn
import torch.nn.functional as F


class SinusoidalTimeEmbedding(nn.Module):
    """
    将时间步 t 映射为正弦/余弦位置编码（扩散模型常用）
    输入 t: [B]（float 或 int）
    输出: [B, dim]
    """
    def __init__(self, dim: int):
        super().__init__()
        assert dim > 0
        self.dim = dim

    def forward(self, t: torch.Tensor) -> torch.Tensor:
        if not torch.is_floating_point(t):
            t = t.float()
        t = t.view(-1)  # [B]

        half = self.dim // 2
        freqs = torch.exp(
            -math.log(10000.0)
            * torch.arange(0, half, device=t.device, dtype=t.dtype)
            / max(half - 1, 1)
        )  # [half]

        args = t[:, None] * freqs[None, :]
        emb = torch.cat([torch.sin(args), torch.cos(args)], dim=-1)  # [B, 2*half]

        if self.dim % 2 == 1:
            emb = F.pad(emb, (0, 1), value=0.0)
        return emb


class TimeMLP(nn.Module):
    def __init__(self, time_dim: int, out_dim: int):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(time_dim, out_dim),
            nn.SiLU(),
            nn.Linear(out_dim, out_dim),
        )

    def forward(self, t_emb: torch.Tensor) -> torch.Tensor:
        return self.net(t_emb)


def _pad_to_multiple_1d(x: torch.Tensor, multiple: int) -> Tuple[torch.Tensor, int]:
    assert x.dim() == 3
    orig_len = x.shape[-1]
    if multiple <= 1:
        return x, orig_len

    target_len = int(math.ceil(orig_len / multiple) * multiple)
    pad_len = target_len - orig_len
    if pad_len > 0:
        x = F.pad(x, (0, pad_len), value=0.0)
    return x, orig_len


def _center_crop_1d(x: torch.Tensor, target_len: int) -> torch.Tensor:
    L = x.shape[-1]
    if L == target_len:
        return x
    if L < target_len:
        return F.pad(x, (0, target_len - L), value=0.0)
    start = (L - target_len) // 2
    return x[..., start:start + target_len]


def _match_length_for_concat(a: torch.Tensor, b: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
    la = a.shape[-1]
    lb = b.shape[-1]
    if la == lb:
        return a, b
    target = min(la, lb)
    return _center_crop_1d(a, target), _center_crop_1d(b, target)


def _group_norm(num_channels: int) -> nn.GroupNorm:
    for g in (8, 4, 2, 1):
        if num_channels % g == 0:
            return nn.GroupNorm(g, num_channels)
    return nn.GroupNorm(1, num_channels)


class ResBlock1D(nn.Module):
    def __init__(self, in_ch: int, out_ch: int, time_dim: int, dropout: float = 0.0):
        super().__init__()
        self.norm1 = _group_norm(in_ch)
        self.conv1 = nn.Conv1d(in_ch, out_ch, kernel_size=3, padding=1)

        self.time_proj = nn.Linear(time_dim, out_ch)

        self.norm2 = _group_norm(out_ch)
        self.dropout = nn.Dropout(dropout) if dropout > 0 else nn.Identity()
        self.conv2 = nn.Conv1d(out_ch, out_ch, kernel_size=3, padding=1)

        self.skip = nn.Conv1d(in_ch, out_ch, kernel_size=1) if in_ch != out_ch else nn.Identity()

    def forward(self, x: torch.Tensor, t_feat: torch.Tensor) -> torch.Tensor:
        h = self.conv1(F.silu(self.norm1(x)))
        t_add = self.time_proj(t_feat).unsqueeze(-1)
        h = h + t_add
        h = self.conv2(self.dropout(F.silu(self.norm2(h))))
        return h + self.skip(x)


class Downsample1D(nn.Module):
    def __init__(self, ch: int):
        super().__init__()
        self.op = nn.Conv1d(ch, ch, kernel_size=4, stride=2, padding=1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.op(x)


class Upsample1D(nn.Module):
    def __init__(self, ch: int):
        super().__init__()
        self.op = nn.ConvTranspose1d(ch, ch, kernel_size=4, stride=2, padding=1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.op(x)


@dataclass
class UNet1DConfig:
    base_channels: int = 64
    channel_mults: Tuple[int, ...] = (1, 2, 4)
    num_res_blocks: int = 2
    dropout: float = 0.0
    time_dim: int = 256
    in_channels: int = 1
    out_channels: int = 1


class ParamUNet1D(nn.Module):
    def __init__(self, cfg: UNet1DConfig):
        super().__init__()
        self.cfg = cfg

        self.time_emb = SinusoidalTimeEmbedding(cfg.time_dim)
        self.time_mlp = TimeMLP(cfg.time_dim, cfg.time_dim)

        base = int(cfg.base_channels)
        chs = [base * int(m) for m in cfg.channel_mults]
        if len(chs) == 0:
            raise ValueError("channel_mults must not be empty")

        self.in_conv = nn.Conv1d(cfg.in_channels, chs[0], kernel_size=3, padding=1)

        self.down_blocks = nn.ModuleList()
        self.downsamples = nn.ModuleList()

        in_ch = chs[0]
        for level, out_ch in enumerate(chs):
            blocks = nn.ModuleList()
            for _ in range(cfg.num_res_blocks):
                blocks.append(ResBlock1D(in_ch, out_ch, cfg.time_dim, dropout=cfg.dropout))
                in_ch = out_ch
            self.down_blocks.append(blocks)

            if level != len(chs) - 1:
                self.downsamples.append(Downsample1D(in_ch))

        self.mid_blocks = nn.ModuleList([
            ResBlock1D(in_ch, in_ch, cfg.time_dim, dropout=cfg.dropout),
            ResBlock1D(in_ch, in_ch, cfg.time_dim, dropout=cfg.dropout),
        ])

        self.up_blocks = nn.ModuleList()
        self.upsamples = nn.ModuleList()

        for level in reversed(range(len(chs))):
            out_ch = chs[level]
            blocks = nn.ModuleList()

            blocks.append(ResBlock1D(in_ch + out_ch, out_ch, cfg.time_dim, dropout=cfg.dropout))
            in_ch = out_ch

            for _ in range(cfg.num_res_blocks - 1):
                blocks.append(ResBlock1D(in_ch, out_ch, cfg.time_dim, dropout=cfg.dropout))
                in_ch = out_ch

            self.up_blocks.append(blocks)

            if level != 0:
                self.upsamples.append(Upsample1D(in_ch))

        self.out_norm = _group_norm(in_ch)
        self.out_conv = nn.Conv1d(in_ch, cfg.out_channels, kernel_size=3, padding=1)

        self._multiple = 2 ** max(len(chs) - 1, 0)

    def forward(self, x: torch.Tensor, t: Union[torch.Tensor, int, float]) -> torch.Tensor:
        if x.dim() == 2:
            x = x.unsqueeze(1)
        assert x.dim() == 3, f"Expected x as [B,P] or [B,1,P], got {tuple(x.shape)}"

        B, C, _ = x.shape
        assert C == self.cfg.in_channels, f"in_channels mismatch: expect {self.cfg.in_channels}, got {C}"

        x, orig_len = _pad_to_multiple_1d(x, self._multiple)

        if not torch.is_tensor(t):
            t = torch.tensor([t], device=x.device)
        t = t.to(device=x.device)
        if t.numel() == 1:
            t = t.expand(B)
        t_emb = self.time_mlp(self.time_emb(t))

        h = self.in_conv(x)
        skips: List[torch.Tensor] = []

        for level, blocks in enumerate(self.down_blocks):
            for blk in blocks:
                h = blk(h, t_emb)
            skips.append(h)

            if level < len(self.downsamples):
                h = self.downsamples[level](h)

        for blk in self.mid_blocks:
            h = blk(h, t_emb)

        upsample_idx = 0
        for blocks in self.up_blocks:
            skip = skips.pop()
            h, skip = _match_length_for_concat(h, skip)
            h = torch.cat([h, skip], dim=1)

            for blk in blocks:
                h = blk(h, t_emb)

            if upsample_idx < len(self.upsamples):
                h = self.upsamples[upsample_idx](h)
                upsample_idx += 1

        out = self.out_conv(F.silu(self.out_norm(h)))
        out = _center_crop_1d(out, orig_len)
        out = out.squeeze(1)
        return out


def _parse_channel_mults(mults_str: str) -> Tuple[int, ...]:
    parts = [p.strip() for p in str(mults_str).split(",")]
    mults = []
    for p in parts:
        if p == "":
            continue
        try:
            mults.append(int(p))
        except Exception:
            continue
    if len(mults) == 0:
        mults = [1, 2, 4]
    return tuple(mults)


def build_param_unet_from_args(args) -> ParamUNet1D:
    base_ch = int(getattr(args, "fedmd_unet_hidden_dim", 128))
    channel_mults = _parse_channel_mults(getattr(args, "fedmd_unet_channel_mults", "1,2,4"))
    num_res_blocks = int(getattr(args, "fedmd_unet_num_res_blocks", 2))
    time_dim = int(getattr(args, "fedmd_unet_time_dim", 256))
    dropout = float(getattr(args, "fedmd_unet_dropout", 0.0))

    base_ch = max(4, base_ch)
    num_res_blocks = max(1, num_res_blocks)
    time_dim = max(32, time_dim)
    dropout = max(0.0, dropout)

    cfg = UNet1DConfig(
        base_channels=base_ch,
        channel_mults=channel_mults,
        num_res_blocks=num_res_blocks,
        dropout=dropout,
        time_dim=time_dim,
        in_channels=1,
        out_channels=1,
    )
    return ParamUNet1D(cfg)
