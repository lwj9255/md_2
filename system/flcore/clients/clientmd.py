# system/flcore/clients/clientmd.py
# -*- coding: utf-8 -*-
"""
FedMD 客户端实现：本地训练 + DIS(扩散不合格分数) + 动态二值掩码生成

端侧职责（按 servermd 约定）：
1) 以服务器下发的 θ_i^t 初始化做本地训练，得到 θ_{i,local}^t
2) 计算坐标级 DIS：漂移 Δθ、瞬时分数 rho_inst，再做 EMA 平滑得到 rho_ema
3) 依据 r_para^t 生成 Top-K 保护掩码 M_i^t（1=保护/不扩散，0=共享/可扩散）
4) 服务端读取 self.model（训练后参数）与 self.mask（CPU uint8 掩码向量）

修正：掩码比例日程使得
- 第 1 轮严格为 r_min
- 第 T 轮严格为 r_max （当 T>1）
"""

import time
import random
from typing import Optional

import torch
from torch.nn.utils import parameters_to_vector

from flcore.clients.clientbase import Client


class ClientMD(Client):
    def __init__(self, args, id, train_samples, test_samples, **kwargs):
        super().__init__(args, id, train_samples, test_samples, **kwargs)

        self.dis_ema_gamma: float = float(getattr(args, "fedmd_ema_gamma", 0.3))
        self.mask_ratio_min: float = float(getattr(args, "fedmd_mask_ratio_min", 0.0))
        self.mask_ratio_max: float = float(getattr(args, "fedmd_mask_ratio_max", 1.0))
        self.global_rounds: int = int(getattr(args, "global_rounds", 1))

        self.rho_ema: Optional[torch.Tensor] = None
        self.mask: Optional[torch.Tensor] = None

        self.model.to(self.device)

    @staticmethod
    def _clamp_ratio(x: float) -> float:
        if x < 0.0:
            return 0.0
        if x > 1.0:
            return 1.0
        return x

    def _get_r_para(self, round_idx: Optional[int]) -> float:
        """
        掩码比例日程（严格对齐“越往后比例越大”且端点对齐）：

        若 T>1：
        r_para^t = r_min + (r_max-r_min) * (t-1)/(T-1),  t=1..T

        若 T<=1：返回 r_max
        """
        r_min = self._clamp_ratio(self.mask_ratio_min)
        r_max = self._clamp_ratio(self.mask_ratio_max)

        if r_max < r_min:
            r_min, r_max = r_max, r_min

        T = int(self.global_rounds)
        if T <= 1:
            return r_max

        t = 1 if round_idx is None else int(round_idx)
        if t < 1:
            t = 1
        if t > T:
            t = T

        frac = float(t - 1) / float(T - 1)
        return r_min + (r_max - r_min) * frac

    @staticmethod
    def _topk_mask_exact(scores: torch.Tensor, k: int) -> torch.Tensor:
        P = scores.numel()
        if k <= 0:
            return torch.zeros(P, dtype=torch.uint8, device=scores.device)
        if k >= P:
            return torch.ones(P, dtype=torch.uint8, device=scores.device)

        kth_value = torch.kthvalue(scores, P - k + 1).values

        gt = scores > kth_value
        mask = gt.to(dtype=torch.uint8)
        cnt = int(gt.sum().item())

        need = k - cnt
        if need > 0:
            eq_idx = (scores == kth_value).nonzero(as_tuple=False).view(-1)
            if eq_idx.numel() > 0:
                eq_idx = torch.sort(eq_idx).values
                choose = eq_idx[:need]
                mask[choose] = 1

        return mask

    def _ensure_rho_state(self, P: int, device: torch.device, dtype: torch.dtype) -> None:
        if self.rho_ema is None or self.rho_ema.numel() != P:
            self.rho_ema = torch.zeros(P, device=device, dtype=dtype)

    def train(self, round_idx: Optional[int] = None):
        start_time = time.time()

        with torch.no_grad():
            theta_before = parameters_to_vector(self.model.parameters()).detach().cpu()

        self.model.train()
        trainloader = self.load_train_data()

        for epoch in range(self.local_epochs):
            if self.train_slow:
                time.sleep(0.05 * random.random())

            for x, y in trainloader:
                if isinstance(x, list):
                    x_in = x[0].to(self.device)
                else:
                    x_in = x.to(self.device)
                y = y.to(self.device)

                out = self.model(x_in)
                loss = self.loss(out, y)

                self.optimizer.zero_grad()
                loss.backward()
                self.optimizer.step()

            if self.learning_rate_decay:
                self.learning_rate_scheduler.step()

        with torch.no_grad():
            theta_after = parameters_to_vector(self.model.parameters()).detach().cpu()

        drift = (theta_after - theta_before).abs()
        rho_inst = (theta_after * drift).abs()

        self._ensure_rho_state(P=rho_inst.numel(), device=rho_inst.device, dtype=rho_inst.dtype)

        g = float(self.dis_ema_gamma)
        if g < 0.0:
            g = 0.0
        if g > 1.0:
            g = 1.0
        self.rho_ema = g * rho_inst + (1.0 - g) * self.rho_ema

        P = self.rho_ema.numel()
        r_para = self._get_r_para(round_idx=round_idx)
        k = int(r_para * P)

        mask = self._topk_mask_exact(self.rho_ema, k)
        self.mask = mask.detach().cpu()

        self.train_time_cost["num_rounds"] += 1
        self.train_time_cost["total_cost"] += time.time() - start_time

        return self.model

    def get_mask(self) -> Optional[torch.Tensor]:
        return self.mask

    def get_rho_ema_stats(self):
        if self.rho_ema is None:
            return None
        with torch.no_grad():
            x = self.rho_ema
            return {
                "mean": float(x.mean().item()),
                "std": float(x.std().item()),
                "max": float(x.max().item()),
                "min": float(x.min().item()),
            }
