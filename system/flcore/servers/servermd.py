# system/flcore/servers/servermd.py
# -*- coding: utf-8 -*-

import random
import time
from typing import List, Optional, Tuple

import numpy as np
import torch
import torch.cuda.amp as amp
from torch.nn.utils import parameters_to_vector, vector_to_parameters

from flcore.servers.serverbase import Server
from flcore.clients.clientmd import ClientMD
from flcore.trainmodel.unet_param_1d import build_param_unet_from_args


class FedMD(Server):
    def __init__(self, args, times):
        super().__init__(args, times)

        self._dev = torch.device(self.device) if not isinstance(self.device, torch.device) else self.device

        # AMP：保留框架，但默认对 denoiser 关闭 autocast（更稳）
        self._use_amp = (self._dev.type == "cuda")
        self._use_amp_denoiser = False
        self.scaler = amp.GradScaler(enabled=(self._use_amp and self._use_amp_denoiser))

        # ---------- FedMD 超参 ----------
        self.forward_steps: int = int(getattr(args, "fedmd_forward_steps", 250))   # S
        self.reverse_steps: int = int(getattr(args, "fedmd_reverse_steps", 25))    # K
        self.beta_start: float = float(getattr(args, "fedmd_beta_start", 1e-4))
        self.beta_end: float = float(getattr(args, "fedmd_beta_end", 2e-2))
        self.beta_schedule: str = str(getattr(args, "fedmd_beta_schedule", "linear"))

        self.diffusion_lr: float = float(getattr(args, "fedmd_diffusion_lr", 1e-4))
        self.server_train_iters: int = int(getattr(args, "fedmd_train_iters", 25))
        self.diffusion_batch_size: int = int(getattr(args, "fedmd_train_batch_size", 10))
        self.denoise_parallel: bool = bool(getattr(args, "fedmd_denoise_parallel", True))

        # 进度输出频率
        self._denoise_log_splits: int = 20

        # 数值稳定性护栏（不额外占用 parser 参数）
        self._clip_grad_norm: float = 1.0
        self._shared_delta_norm_ratio: float = 0.5   # ||Δ_shared|| <= ratio * ||θ_local_shared||
        self._shared_clamp_k: float = 6.0            # clamp 到 mean±k*std（shared 维度）
        self._shared_rescale: bool = True            # 共享维度做 mean/std 匹配

        # 合法性
        if self.forward_steps <= 0:
            raise ValueError("fedmd_forward_steps must be > 0")
        if self.reverse_steps <= 0:
            raise ValueError("fedmd_reverse_steps must be > 0")
        if self.reverse_steps > self.forward_steps:
            raise ValueError(f"Require fedmd_reverse_steps <= fedmd_forward_steps, got K={self.reverse_steps}, S={self.forward_steps}")

        self.enable_diffusion: bool = (self.server_train_iters > 0 and self.reverse_steps > 0)

        # ---------- 构建客户端 ----------
        self.set_slow_clients()
        self.set_clients(ClientMD)

        # ---------- 个性化参数缓存 ----------
        self._P: Optional[int] = None
        self.personal_vecs: List[torch.Tensor] = []
        self._init_personal_vectors_from_global()

        # ---------- 上传缓存 ----------
        self.uploaded_masks: List[torch.Tensor] = []  # CPU uint8/bool [P]

        # ---------- 扩散模块 ----------
        self.denoiser = None
        self.denoiser_opt = None

        self.betas = None
        self.alphas = None
        self.alpha_bars = None
        self.sqrt_alpha_bars = None
        self.sqrt_one_minus_alpha_bars = None

        if self.enable_diffusion:
            self._init_diffusion_components()
            self._print(
                f"[FedMD] Diffusion enabled: S={self.forward_steps}, K={self.reverse_steps}, "
                f"train_iters={self.server_train_iters}, train_bs={self.diffusion_batch_size}, "
                f"AMP_denoiser={self._use_amp_denoiser}"
            )
        else:
            self._print("[FedMD] Diffusion disabled (train_iters<=0 or reverse_steps<=0). Running Step2 fallback.")

    # ---------------------------------------------------------------------
    # 工具
    # ---------------------------------------------------------------------
    def _print(self, msg: str):
        print(msg, flush=True)

    def _cuda_mem_str(self) -> str:
        if self._dev.type != "cuda":
            return ""
        alloc = torch.cuda.memory_allocated() / (1024 ** 3)
        reserved = torch.cuda.memory_reserved() / (1024 ** 3)
        return f" | cuda_mem alloc={alloc:.2f}GB reserved={reserved:.2f}GB"

    @staticmethod
    def _is_finite(x: torch.Tensor) -> bool:
        return bool(torch.isfinite(x).all().item())

    # ---------------------------------------------------------------------
    # 初始化：个性化参数缓存
    # ---------------------------------------------------------------------
    def _init_personal_vectors_from_global(self):
        self.global_model.to(self._dev)
        with torch.no_grad():
            gvec = parameters_to_vector(self.global_model.parameters()).detach().cpu()
        self._P = int(gvec.numel())
        self.personal_vecs = [gvec.clone() for _ in range(self.num_clients)]
        self._print(f"[FedMD] Init personal vectors: P={self._P}")

    # ---------------------------------------------------------------------
    # 扩散模块初始化
    # ---------------------------------------------------------------------
    def _init_diffusion_components(self):
        self.denoiser = build_param_unet_from_args(self.args).to(self._dev)
        self.denoiser_opt = torch.optim.Adam(self.denoiser.parameters(), lr=self.diffusion_lr)

        betas = self._make_beta_schedule(
            schedule=self.beta_schedule,
            beta_start=self.beta_start,
            beta_end=self.beta_end,
            timesteps=self.forward_steps,
            device=self._dev,
        )  # [S]
        betas = torch.cat([torch.zeros(1, device=self._dev, dtype=betas.dtype), betas], dim=0)  # [S+1]

        alphas = 1.0 - betas
        alpha_bars = torch.cumprod(alphas, dim=0)

        self.betas = betas
        self.alphas = alphas
        self.alpha_bars = alpha_bars
        self.sqrt_alpha_bars = torch.sqrt(alpha_bars.clamp(min=1e-12))
        self.sqrt_one_minus_alpha_bars = torch.sqrt((1.0 - alpha_bars).clamp(min=0.0))

    @staticmethod
    def _make_beta_schedule(schedule: str, beta_start: float, beta_end: float, timesteps: int, device: torch.device):
        schedule = schedule.lower()
        if timesteps <= 0:
            raise ValueError("timesteps must be > 0")

        if schedule == "linear":
            return torch.linspace(beta_start, beta_end, timesteps, device=device, dtype=torch.float32)

        if schedule == "cosine":
            s = 0.008
            t = torch.linspace(0, 1, timesteps + 1, device=device, dtype=torch.float32)
            f = torch.cos((t + s) / (1 + s) * np.pi / 2) ** 2
            alpha_bar = f / f[0]
            betas = 1 - (alpha_bar[1:] / alpha_bar[:-1]).clamp(min=1e-8, max=1.0)
            return betas.clamp(min=beta_start, max=beta_end)

        raise ValueError(f"Unknown beta_schedule: {schedule}")

    # ---------------------------------------------------------------------
    # 参数向量 <-> 模型参数
    # ---------------------------------------------------------------------
    def _model_to_vec(self, model: torch.nn.Module) -> torch.Tensor:
        return parameters_to_vector(model.parameters()).detach()

    def _vec_to_client_model(self, client: ClientMD, vec_cpu: torch.Tensor):
        vec = vec_cpu.to(client.device)
        with torch.no_grad():
            vector_to_parameters(vec, client.model.parameters())

    def _safe_vec_from_model(self, model: torch.nn.Module) -> Tuple[Optional[torch.Tensor], bool]:
        """
        返回 (vec, is_finite). vec 在当前 device 上。
        """
        v = self._model_to_vec(model)
        ok = self._is_finite(v)
        return (v, ok)

    # ---------------------------------------------------------------------
    # 下发：按客户端下发 θ_i^t
    # ---------------------------------------------------------------------
    def send_models(self):
        assert len(self.selected_clients) > 0
        for client in self.selected_clients:
            start_time = time.time()
            self._vec_to_client_model(client, self.personal_vecs[client.id])
            client.send_time_cost["num_rounds"] += 1
            client.send_time_cost["total_cost"] += 2 * (time.time() - start_time)

    # ---------------------------------------------------------------------
    # 回收：收模型 + mask（加入非有限数过滤与回退）
    # ---------------------------------------------------------------------
    def receive_models(self):
        assert len(self.selected_clients) > 0

        active_clients = random.sample(
            self.selected_clients,
            int((1 - self.client_drop_rate) * self.current_num_join_clients),
        )

        self.uploaded_ids = []
        self.uploaded_models = []
        self.uploaded_masks = []

        for client in active_clients:
            try:
                client_time_cost = (
                    client.train_time_cost["total_cost"] / client.train_time_cost["num_rounds"]
                    + client.send_time_cost["total_cost"] / client.send_time_cost["num_rounds"]
                )
            except ZeroDivisionError:
                client_time_cost = 0

            if client_time_cost > self.time_threthold:
                continue

            # 关键：先检查上传模型是否 finite；不 finite 则丢弃并把该 client 恢复为缓存参数
            vec, ok = self._safe_vec_from_model(client.model)
            if not ok:
                self._print(f"[FedMD][Receive] client {client.id} model has NaN/Inf. Drop this upload and rollback to cache.")
                self._vec_to_client_model(client, self.personal_vecs[client.id])
                continue

            self.uploaded_ids.append(client.id)
            self.uploaded_models.append(client.model)

            m = getattr(client, "mask", None)
            if m is None:
                m = torch.ones(self._P, dtype=torch.uint8)
            self.uploaded_masks.append(m.detach().cpu())

    # ---------------------------------------------------------------------
    # denoiser loss（micro-batch=1）
    # ---------------------------------------------------------------------
    def _denoiser_loss_one(self, theta_local: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
        assert self.denoiser is not None

        theta_local = theta_local.float()
        mask = mask.float()

        if not self._is_finite(theta_local):
            return torch.zeros((), device=self._dev, dtype=torch.float32)

        shared = (1.0 - mask).clamp(0.0, 1.0)
        if float(shared.sum().item()) == 0.0:
            return torch.zeros((), device=self._dev, dtype=torch.float32)

        s = torch.randint(low=1, high=self.forward_steps + 1, size=(1,), device=self._dev, dtype=torch.long)
        eps = torch.randn_like(theta_local)

        sqrt_ab = self.sqrt_alpha_bars[s].view(1).float()
        sqrt_omb = self.sqrt_one_minus_alpha_bars[s].view(1).float()
        z = sqrt_ab * theta_local + sqrt_omb * (shared * eps)

        if not self._is_finite(z):
            return torch.zeros((), device=self._dev, dtype=torch.float32)

        z_tilde = shared * z

        with amp.autocast(enabled=(self._use_amp and self._use_amp_denoiser)):
            eps_hat = self.denoiser(z_tilde.view(1, -1), s).view(-1)

        if not self._is_finite(eps_hat):
            return torch.zeros((), device=self._dev, dtype=torch.float32)

        diff = shared * (eps - eps_hat.float())
        loss = (diff * diff).mean()

        if not torch.isfinite(loss).all():
            return torch.zeros((), device=self._dev, dtype=torch.float32)

        return loss

    # ---------------------------------------------------------------------
    # 扩散训练：无放回采样 + 梯度裁剪 + NaN 防护
    # ---------------------------------------------------------------------
    def _train_denoiser(self):
        if (not self.enable_diffusion) or (len(self.uploaded_models) == 0):
            return

        # 训练池（只收 finite 的 vec）
        pool_vecs_cpu = []
        pool_masks_cpu = []
        for model, mask_cpu in zip(self.uploaded_models, self.uploaded_masks):
            v = self._model_to_vec(model).detach()
            if not self._is_finite(v):
                continue
            pool_vecs_cpu.append(v.cpu())
            pool_masks_cpu.append(mask_cpu.detach().cpu().float())

        n = len(pool_vecs_cpu)
        if n == 0:
            self._print("[FedMD][DenoiseTrain] all uploads invalid (NaN/Inf). Skip denoiser training.")
            return

        logical_bs = max(1, min(self.diffusion_batch_size, n))
        log_every = max(1, self.server_train_iters // max(self._denoise_log_splits, 1))

        self.denoiser.train()
        t0 = time.time()
        self._print(f"[FedMD][DenoiseTrain] start: iters={self.server_train_iters}, logical_bs={logical_bs}{self._cuda_mem_str()}")

        for it in range(1, self.server_train_iters + 1):
            self.denoiser_opt.zero_grad(set_to_none=True)

            # 每个 iter 内无放回
            if logical_bs >= n:
                idxs = torch.arange(n, device="cpu")
            else:
                idxs = torch.randperm(n, device="cpu")[:logical_bs]

            # ---------------- batch-parallel / legacy switch ----------------
            if self.denoise_parallel:
                # 1) assemble batch on CPU then move once (faster than many .to calls)
                theta_batch = torch.stack([pool_vecs_cpu[int(i)] for i in idxs], dim=0).to(self._dev).float()  # [B,P]
                mask_batch = torch.stack([pool_masks_cpu[int(i)] for i in idxs], dim=0).to(self._dev).float()  # [B,P]

                # 2) build shared gate and filter invalid rows (no shared dims / non-finite)
                shared = (1.0 - mask_batch).clamp(0.0, 1.0)  # [B,P]
                shared_sum = shared.sum(dim=1)  # [B]
                finite_row = torch.isfinite(theta_batch).all(dim=1)
                valid_row = (shared_sum > 0) & finite_row

                valid_cnt = int(valid_row.sum().item())
                skipped_cnt = int(idxs.numel()) - valid_cnt

                if valid_cnt == 0:
                    if it % log_every == 0 or it == 1 or it == self.server_train_iters:
                        elapsed = time.time() - t0
                        self._print(
                            f"[FedMD][DenoiseTrain] iter {it}/{self.server_train_iters} "
                            f"({it * 100 // self.server_train_iters}%) | all skipped "
                            f"| elapsed={elapsed:.1f}s{self._cuda_mem_str()}"
                        )
                    continue

                theta_batch = theta_batch[valid_row]  # [Bv,P]
                shared = shared[valid_row]  # [Bv,P]
                Bv = theta_batch.shape[0]

                # 3) sample timesteps and noise (vectorized)
                s = torch.randint(low=1, high=self.forward_steps + 1, size=(Bv,), device=self._dev,
                                  dtype=torch.long)  # [Bv]
                eps = torch.randn_like(theta_batch)  # [Bv,P]

                sqrt_ab = self.sqrt_alpha_bars[s].view(Bv, 1).float()
                sqrt_omb = self.sqrt_one_minus_alpha_bars[s].view(Bv, 1).float()

                z = sqrt_ab * theta_batch + sqrt_omb * (shared * eps)  # [Bv,P]
                z_tilde = shared * z  # [Bv,P]

                # 4) forward once (batch parallel)
                with amp.autocast(enabled=(self._use_amp and self._use_amp_denoiser)):
                    eps_hat = self.denoiser(z_tilde, s)  # expect [Bv,P]

                if not torch.isfinite(eps_hat).all():
                    if it % log_every == 0 or it == 1 or it == self.server_train_iters:
                        elapsed = time.time() - t0
                        self._print(
                            f"[FedMD][DenoiseTrain] iter {it}/{self.server_train_iters} "
                            f"({it * 100 // self.server_train_iters}%) | eps_hat non-finite -> skip "
                            f"| elapsed={elapsed:.1f}s{self._cuda_mem_str()}"
                        )
                    continue

                diff = shared * (eps - eps_hat.float())
                loss = (diff * diff).mean()

                if not torch.isfinite(loss).all():
                    if it % log_every == 0 or it == 1 or it == self.server_train_iters:
                        elapsed = time.time() - t0
                        self._print(
                            f"[FedMD][DenoiseTrain] iter {it}/{self.server_train_iters} "
                            f"({it * 100 // self.server_train_iters}%) | loss non-finite -> skip "
                            f"| elapsed={elapsed:.1f}s{self._cuda_mem_str()}"
                        )
                    continue

                loss.backward()

                torch.nn.utils.clip_grad_norm_(self.denoiser.parameters(), max_norm=self._clip_grad_norm)
                self.denoiser_opt.step()

                if it % log_every == 0 or it == 1 or it == self.server_train_iters:
                    elapsed = time.time() - t0
                    self._print(
                        f"[FedMD][DenoiseTrain] iter {it}/{self.server_train_iters} "
                        f"({it * 100 // self.server_train_iters}%) | avg_loss={float(loss.item()):.6f} "
                        f"| valid={valid_cnt}/{idxs.numel()} skipped={skipped_cnt} "
                        f"| elapsed={elapsed:.1f}s{self._cuda_mem_str()}"
                    )

            else:
                # -------- legacy micro-batch path (keep your old code here unchanged) --------
                valid_cnt = 0
                skipped_cnt = 0
                loss_sum = 0.0

                for j in range(idxs.numel()):
                    idx = int(idxs[j].item())

                    theta_local = pool_vecs_cpu[idx].to(self._dev).float()
                    mask = pool_masks_cpu[idx].to(self._dev).float()

                    loss = self._denoiser_loss_one(theta_local, mask)

                    if float(loss.item()) == 0.0:
                        skipped_cnt += 1
                        continue

                    valid_cnt += 1
                    loss_sum += float(loss.detach().item())

                    (loss / float(idxs.numel())).backward()

                if valid_cnt == 0:
                    if it % log_every == 0 or it == 1 or it == self.server_train_iters:
                        elapsed = time.time() - t0
                        self._print(
                            f"[FedMD][DenoiseTrain] iter {it}/{self.server_train_iters} "
                            f"({it * 100 // self.server_train_iters}%) | all skipped "
                            f"| elapsed={elapsed:.1f}s{self._cuda_mem_str()}"
                        )
                    continue

                torch.nn.utils.clip_grad_norm_(self.denoiser.parameters(), max_norm=self._clip_grad_norm)
                self.denoiser_opt.step()

                if it % log_every == 0 or it == 1 or it == self.server_train_iters:
                    elapsed = time.time() - t0
                    avg_loss = loss_sum / max(valid_cnt, 1)
                    self._print(
                        f"[FedMD][DenoiseTrain] iter {it}/{self.server_train_iters} "
                        f"({it * 100 // self.server_train_iters}%) | avg_loss={avg_loss:.6f} "
                        f"| valid={valid_cnt}/{idxs.numel()} skipped={skipped_cnt} "
                        f"| elapsed={elapsed:.1f}s{self._cuda_mem_str()}"
                    )
            # -----------------------------------------------------------------

        self._print(f"[FedMD][DenoiseTrain] done | elapsed={time.time()-t0:.1f}s{self._cuda_mem_str()}")

    # ---------------------------------------------------------------------
    # DDIM 时间表：长度 K+1，确保执行 K 次 update
    # ---------------------------------------------------------------------
    def _make_ddim_timesteps(self, s_start: int) -> torch.Tensor:
        K = self.reverse_steps
        if K <= 1:
            return torch.tensor([s_start, 0], device=self._dev, dtype=torch.long)

        tau = torch.linspace(float(s_start), 0.0, steps=K + 1, device=self._dev).floor().long()
        tau[0] = s_start
        tau[-1] = 0
        return tau

    @torch.no_grad()
    def _ddim_generate(self, theta_local: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
        assert self.denoiser is not None

        theta_local = theta_local.float()
        mask = mask.float()

        if not self._is_finite(theta_local):
            return theta_local.clone()

        shared = (1.0 - mask).clamp(0.0, 1.0)
        if float(shared.sum().item()) == 0.0:
            return theta_local.clone()

        s_start = int(self.forward_steps)

        eps0 = torch.randn_like(theta_local)
        sqrt_ab = self.sqrt_alpha_bars[s_start].float()
        sqrt_omb = self.sqrt_one_minus_alpha_bars[s_start].float()
        z = sqrt_ab * theta_local + sqrt_omb * (shared * eps0)

        if not self._is_finite(z):
            return theta_local.clone()

        tau = self._make_ddim_timesteps(s_start)
        self.denoiser.eval()

        for k in range(tau.numel() - 1):
            t = int(tau[k].item())
            t_next = int(tau[k + 1].item())

            z_tilde = shared * z

            with amp.autocast(enabled=(self._use_amp and self._use_amp_denoiser)):
                eps_hat = self.denoiser(z_tilde.view(1, -1), torch.tensor([t], device=self._dev)).view(-1)

            if not self._is_finite(eps_hat):
                return theta_local.clone()

            delta = shared * eps_hat.float()

            sqrt_ab_t = self.sqrt_alpha_bars[t].float()
            sqrt_omb_t = self.sqrt_one_minus_alpha_bars[t].float()
            theta0 = (z - sqrt_omb_t * delta) / (sqrt_ab_t + 1e-12)
            if not self._is_finite(theta0):
                return theta_local.clone()

            sqrt_ab_next = self.sqrt_alpha_bars[t_next].float()
            sqrt_omb_next = self.sqrt_one_minus_alpha_bars[t_next].float()
            z = sqrt_ab_next * theta0 + sqrt_omb_next * delta
            if not self._is_finite(z):
                return theta_local.clone()

        return z

    @staticmethod
    def _fuse(theta_local: torch.Tensor, theta_global: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
        return mask * theta_local + (1.0 - mask) * theta_global

    def _sync_all_clients_from_cache(self):
        for c in self.clients:
            self._vec_to_client_model(c, self.personal_vecs[c.id])

    # ---------------------------------------------------------------------
    # 关键：共享维度稳定化（避免未训练 denoiser 把共享参数打爆）
    # ---------------------------------------------------------------------
    def _stabilize_theta_global(self, theta_local: torch.Tensor, theta_global: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
        """
        只在 shared 维度上做：
        - finite 修复
        - mean/std 匹配（可选）
        - clamp 到 local 的统计范围
        - shared 增量范数裁剪：||Δ_shared|| <= r * ||θ_local_shared||
        """
        theta_local = theta_local.float()
        theta_global = theta_global.float()
        mask = mask.float()

        if not self._is_finite(theta_local):
            return theta_local

        if not self._is_finite(theta_global):
            return theta_local

        shared = (1.0 - mask).clamp(0.0, 1.0)
        shared_bool = shared > 0.5
        if int(shared_bool.sum().item()) == 0:
            return theta_local

        # clone 一份再改 shared 位置
        tg = theta_global.clone()

        sl = theta_local[shared_bool]
        sg = tg[shared_bool]

        # 1) mean/std 匹配（抑制尺度漂移）
        if self._shared_rescale:
            mean_l = sl.mean()
            std_l = sl.std(unbiased=False).clamp(min=1e-6)
            mean_g = sg.mean()
            std_g = sg.std(unbiased=False).clamp(min=1e-6)
            sg = (sg - mean_g) / std_g * std_l + mean_l

        # 2) clamp 到 local 分布的合理区间
        mean_l2 = sl.mean()
        std_l2 = sl.std(unbiased=False).clamp(min=1e-6)
        bound = (self._shared_clamp_k * std_l2).clamp(min=1e-3)
        sg = torch.clamp(sg, mean_l2 - bound, mean_l2 + bound)

        tg[shared_bool] = sg

        # 3) shared 增量范数裁剪
        delta = (tg - theta_local) * shared
        nl = torch.norm(theta_local * shared)
        nd = torch.norm(delta)

        # 如果 local_shared 很小，也给一个下界，避免 max_d 过小导致数值抖动
        max_d = self._shared_delta_norm_ratio * (nl + 1e-12) + 1e-6
        if nd > max_d:
            delta = delta * (max_d / (nd + 1e-12))
            tg = theta_local + delta

        # 最后再做一次 finite 检查
        if not self._is_finite(tg):
            return theta_local

        return tg

    # ---------------------------------------------------------------------
    # 训练主循环
    # ---------------------------------------------------------------------
    def train(self):
        self._print("[FedMD] Start training loop.")
        self._sync_all_clients_from_cache()
        self.evaluate(round_idx=0)

        for t in range(1, self.global_rounds + 1):
            round_t0 = time.time()
            self.selected_clients = self.select_clients()
            self.current_num_join_clients = len(self.selected_clients)

            self._print(f"\n[FedMD] Round {t}/{self.global_rounds} | selected_clients={self.current_num_join_clients}")

            # 1) 下发 θ_i^t
            self._print("[FedMD] sending personalized models...")
            self.send_models()

            # 2) 本地训练
            self._print("[FedMD] clients local training...")
            for idx, client in enumerate(self.selected_clients, start=1):
                client.train(round_idx=t)
                if idx % 10 == 0 or idx == len(self.selected_clients):
                    self._print(f"[FedMD] local train progress: {idx}/{len(self.selected_clients)}")

            # 3) 回收
            self._print("[FedMD] receiving uploads (models + masks)...")
            self.receive_models()
            self._print(f"[FedMD] received: {len(self.uploaded_ids)} clients uploaded.")

            if len(self.uploaded_ids) == 0:
                # 没有有效上传，直接评估（评估前会 sync cache）
                if t % self.eval_gap == 0:
                    self._sync_all_clients_from_cache()
                    self.evaluate(round_idx=t)
                continue

            # 4) 服务端扩散训练
            if self.enable_diffusion:
                self._print(f"[FedMD] denoiser training...{self._cuda_mem_str()}")
                self._train_denoiser()
            else:
                self._print("[FedMD] denoiser disabled -> skip diffusion training.")

            # 5) 逐客户端生成 + 融合（加入回退与稳定化）
            self._print("[FedMD] generating & fusing personalized parameters...")
            for k, (cid, model, mask_cpu) in enumerate(zip(self.uploaded_ids, self.uploaded_models, self.uploaded_masks), start=1):
                # 本轮 local
                theta_local = self._model_to_vec(model).detach().to(self._dev).float()
                mask = mask_cpu.to(self._dev).float()
                if mask.numel() != theta_local.numel():
                    mask = torch.ones_like(theta_local)

                # 若本轮 local 已经坏了，回退到上一轮 cache（绝不能用坏参数覆盖 cache）
                if not self._is_finite(theta_local):
                    self._print(f"[FedMD][Fuse] client {cid} local theta has NaN/Inf. Rollback to previous cache.")
                    theta_local = self.personal_vecs[cid].to(self._dev).float()
                    # 若 cache 也坏（理论上不应发生），直接跳过更新
                    if not self._is_finite(theta_local):
                        continue

                theta_next = theta_local

                if self.enable_diffusion:
                    theta_global = self._ddim_generate(theta_local, mask)

                    # 生成结果稳定化（只动 shared 坐标）
                    theta_global = self._stabilize_theta_global(theta_local, theta_global, mask)

                    # 融合
                    theta_next = self._fuse(theta_local, theta_global, mask)

                    # 最终保险
                    if not self._is_finite(theta_next):
                        self._print(f"[FedMD][Fuse] client {cid} theta_next non-finite. Keep previous cache.")
                        theta_next = self.personal_vecs[cid].to(self._dev).float()

                # 写回 cache（只允许 finite 覆盖）
                if self._is_finite(theta_next):
                    self.personal_vecs[cid] = theta_next.detach().cpu()
                    self._vec_to_client_model(self.clients[cid], self.personal_vecs[cid])
                else:
                    self._print(f"[FedMD][Fuse] client {cid} theta_next still non-finite after fallback. Skip overwrite.")

                if k % 10 == 0 or k == len(self.uploaded_ids):
                    self._print(f"[FedMD] fuse progress: {k}/{len(self.uploaded_ids)}")

            # 6) 评估
            if t % self.eval_gap == 0:
                self._print("[FedMD] evaluating...")
                self._sync_all_clients_from_cache()
                self.evaluate(round_idx=t)

            self._print(f"[FedMD] Round {t} done | round_time={(time.time()-round_t0):.1f}s{self._cuda_mem_str()}")

        self._print("[FedMD] Training finished. Saving results...")
        self.save_results()
