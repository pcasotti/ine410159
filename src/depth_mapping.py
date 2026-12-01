from __future__ import annotations

import copy
import math
import random
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader, TensorDataset

def set_seed(seed: int = 42) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)

def rgb_float(x: np.ndarray | torch.Tensor) -> torch.Tensor:

    t = torch.as_tensor(x)
    if not t.is_floating_point():
        t = t.float()
    return t

def rgb_chw(x: np.ndarray | torch.Tensor) -> torch.Tensor:

    t = rgb_float(x)
    if t.ndim == 3 and t.shape[0] != 3 and t.shape[-1] == 3:
        t = t.permute(2, 0, 1)
    elif t.ndim == 4 and t.shape[1] != 3 and t.shape[-1] == 3:
        t = t.permute(0, 3, 1, 2)
    return t.contiguous()

def normalize_relative(pred: np.ndarray) -> np.ndarray:

    p = np.asarray(pred, dtype=np.float32)
    rel = 1.0 / (p + 1.0)
    med = float(np.median(rel))
    return rel / max(med, 1e-6)

class ResidualBlock(nn.Module):
    def __init__(self, ch: int) -> None:
        super().__init__()
        self.conv1 = nn.Conv2d(ch, ch, 3, padding=1, bias=False)
        self.conv2 = nn.Conv2d(ch, ch, 3, padding=1, bias=False)
        self.norm1 = nn.GroupNorm(4, ch)
        self.norm2 = nn.GroupNorm(4, ch)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        y = F.silu(self.norm1(self.conv1(x)))
        y = self.norm2(self.conv2(y))
        return F.silu(x + y)

def global_features(
    rgb: torch.Tensor,
    rel: torch.Tensor,
    rich: bool = True,
    raw: torch.Tensor | None = None,
) -> torch.Tensor:

    logrel = torch.log(rel.clamp_min(1e-4).flatten(1))
    qs = torch.quantile(logrel, torch.tensor(
        [0.01, 0.10, 0.25, 0.50, 0.75, 0.90, 0.99],
        device=rel.device, dtype=rel.dtype,
    ), dim=1).mT
    rgb_flat = rgb.flatten(2)
    feats = [qs, rgb_flat.mean(2), rgb_flat.std(2)]

    if rich:
        q_rgb = torch.quantile(rgb_flat, torch.tensor(
            [0.10, 0.50, 0.90], device=rgb.device, dtype=rgb.dtype,
        ), dim=2).permute(1, 0, 2).reshape(rgb.shape[0], -1)
        gray = rgb.mean(1, keepdim=True)
        gx = (gray[:, :, :, 1:] - gray[:, :, :, :-1]).abs().mean((2, 3))
        gy = (gray[:, :, 1:, :] - gray[:, :, :-1, :]).abs().mean((2, 3))
        lr = torch.log(rel.clamp_min(1e-4))[:, None]
        rx = (lr[:, :, :, 1:] - lr[:, :, :, :-1]).abs().mean((2, 3))
        ry = (lr[:, :, 1:, :] - lr[:, :, :-1, :]).abs().mean((2, 3))
        feats += [q_rgb, gx + gy, rx, ry]

    if raw is not None:
        log_raw = torch.log(raw.clamp_min(1e-4).flatten(1))
        q_raw = torch.quantile(
            log_raw,
            torch.tensor([0.01, 0.10, 0.25, 0.50, 0.75, 0.90, 0.99],
                         device=raw.device, dtype=raw.dtype),
            dim=1,
        ).mT
        sd_raw = log_raw.std(dim=1, keepdim=True)
        feats += [q_raw, sd_raw]

    return torch.cat(feats, dim=1)

class MetricAdapter(nn.Module):

    def __init__(
        self,
        base: int = 16,
        n_blocks: int = 2,
        a_range: tuple[float, float] = (0.3, 1.7),
        rich_features: bool = True,
        use_raw_features: bool = False,
    ) -> None:
        super().__init__()
        self.stem = nn.Sequential(
            nn.Conv2d(6, base, 3, padding=1, bias=False),
            nn.GroupNorm(4, base),
            nn.SiLU(),
        )
        self.blocks = nn.Sequential(*[ResidualBlock(base) for _ in range(n_blocks)])
        self.head = nn.Sequential(
            nn.Conv2d(base, base // 2, 3, padding=1),
            nn.SiLU(),
            nn.Conv2d(base // 2, 1, 3, padding=1),
        )
        nn.init.zeros_(self.head[-1].weight)
        nn.init.zeros_(self.head[-1].bias)

        self.rich = bool(rich_features)
        self.use_raw = bool(use_raw_features)
        n_feat = 25 if self.rich else 13
        if self.use_raw:
            n_feat += 8
        self.scale_mlp = nn.Sequential(
            nn.Linear(n_feat, 48), nn.SiLU(),
            nn.Linear(48, 2),
        )
        nn.init.zeros_(self.scale_mlp[-1].weight)
        self.scale_mlp[-1].bias.data.copy_(torch.tensor([0.0, math.log(3.0)]))
        self.a_min, self.a_max = a_range

    def scale_parameters(
        self,
        rgb: torch.Tensor,
        rel: torch.Tensor,
        raw: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor]:

        feats = global_features(rgb, rel, self.rich, raw if self.use_raw else None)
        a_raw, b = self.scale_mlp(feats).unbind(dim=1)
        a = self.a_min + (self.a_max - self.a_min) * torch.sigmoid(a_raw)
        return a, b

    def forward(
        self,
        rgb: torch.Tensor,
        rel: torch.Tensor,
        coords: torch.Tensor,
        raw: torch.Tensor | None = None,
    ) -> torch.Tensor:
        rgb = rgb_float(rgb)
        c = coords.expand(rgb.shape[0], -1, -1, -1)
        lr = torch.log(rel.clamp_min(1e-4))
        x = torch.cat([rgb * 2.0 - 1.0, lr[:, None], c], dim=1)
        y = self.blocks(self.stem(x))
        a, b = self.scale_parameters(rgb, rel, raw)
        log_z = b[:, None, None] + a[:, None, None] * lr + self.head(y)[:, 0]
        return torch.exp(log_z.clamp(math.log(0.05), math.log(30.0)))

    def parameter_count(self) -> int:
        return sum(p.numel() for p in self.parameters())

class EnsembleMetricAdapter(nn.Module):

    def __init__(self, a: MetricAdapter, b: MetricAdapter) -> None:
        super().__init__()
        self.a = a
        self.b = b

    def forward(
        self,
        rgb: torch.Tensor,
        rel: torch.Tensor,
        coords: torch.Tensor,
        raw: torch.Tensor | None = None,
    ) -> torch.Tensor:
        p_a = self.a(rgb, rel, coords)
        p_b = self.b(rgb, rel, coords, raw)
        log_p = 0.6 * torch.log(p_a.clamp_min(1e-3)) + 0.4 * torch.log(
            p_b.clamp_min(1e-3)
        )
        return torch.exp(log_p)

    def parameter_count(self) -> int:
        return self.a.parameter_count() + self.b.parameter_count()

    def state_dict_extra(self) -> dict:
        return {
            "a": self.a.state_dict(),
            "b": self.b.state_dict(),
            "a_cfg": {
                "base": self.a.stem[0].out_channels,
                "n_blocks": len(self.a.blocks),
                "a_range": [self.a.a_min, self.a.a_max],
                "rich_features": self.a.rich,
                "use_raw_features": self.a.use_raw,
            },
            "b_cfg": {
                "base": self.b.stem[0].out_channels,
                "n_blocks": len(self.b.blocks),
                "a_range": [self.b.a_min, self.b.a_max],
                "rich_features": self.b.rich,
                "use_raw_features": self.b.use_raw,
            },
        }

    @classmethod
    def from_checkpoint(cls, path: str | Path, device: torch.device | None = None):
        ckpt = torch.load(path, map_location=device or "cpu")
        a = MetricAdapter(**ckpt["a_cfg"])
        b = MetricAdapter(**ckpt["b_cfg"])
        a.load_state_dict(ckpt["a"])
        b.load_state_dict(ckpt["b"])
        return cls(a, b)

def make_coords(h: int, w: int, device: torch.device) -> torch.Tensor:
    yy, xx = torch.meshgrid(
        torch.linspace(-1, 1, h, device=device),
        torch.linspace(-1, 1, w, device=device),
        indexing="ij",
    )
    return torch.stack([xx, yy])

@dataclass
class TrainHistory:
    train_loss: list[float]
    val_mae: list[float]
    val_delta1: list[float]
    val_rmse: list[float] | None = None
    best_epoch: int = 0
    best_val_mae: float = float("inf")

def _masked_edge_loss(pred: torch.Tensor, gt: torch.Tensor, valid: torch.Tensor) -> torch.Tensor:

    dxp, dxg = pred[:, :, 1:] - pred[:, :, :-1], gt[:, :, 1:] - gt[:, :, :-1]
    dyp, dyg = pred[:, 1:, :] - pred[:, :-1, :], gt[:, 1:, :] - gt[:, :-1, :]
    mx = valid[:, :, 1:] & valid[:, :, :-1]
    my = valid[:, 1:, :] & valid[:, :-1, :]
    return (
        F.smooth_l1_loss(dxp[mx], dxg[mx])
        + F.smooth_l1_loss(dyp[my], dyg[my])
    ) / 2.0

def _global_median_loss(pred: torch.Tensor, gt: torch.Tensor, valid: torch.Tensor) -> torch.Tensor:

    med_p, med_g = [], []
    for i in range(pred.shape[0]):
        v = valid[i]
        med_p.append(torch.median(pred[i][v]))
        med_g.append(torch.median(gt[i][v]))
    return F.smooth_l1_loss(torch.stack(med_p), torch.stack(med_g))

def fit_log_affine(
    rel: torch.Tensor, gt: torch.Tensor, valid: torch.Tensor
) -> tuple[torch.Tensor, torch.Tensor]:

    x = torch.log(rel.clamp_min(1e-4))
    y = torch.log(gt.clamp_min(1e-4))
    w = valid.to(x.dtype)
    n = w.flatten(1).sum(1).clamp_min(1.0)
    sx = (x * w).flatten(1).sum(1)
    sy = (y * w).flatten(1).sum(1)
    sxx = (x * x * w).flatten(1).sum(1)
    sxy = (x * y * w).flatten(1).sum(1)
    den = (n * sxx - sx * sx).clamp_min(1e-6)
    a = (n * sxy - sx * sy) / den
    b = (sy - a * sx) / n
    return a, b

def train_adapter(
    model: MetricAdapter,
    train_rgb: np.ndarray,
    train_rel: np.ndarray,
    train_gt: np.ndarray,
    val_rgb: np.ndarray,
    val_rel: np.ndarray,
    val_gt: np.ndarray,
    raw_train: np.ndarray | None = None,
    raw_val: np.ndarray | None = None,
    epochs: int = 12,
    batch_size: int = 8,
    lr: float = 2e-3,
    edge_weight: float = 0.10,
    global_weight: float = 0.50,
    ab_weight: float = 0.0,
    augment: bool = False,
    device: torch.device | None = None,
    verbose: bool = True,
) -> TrainHistory:

    device = device or torch.device("cpu")
    model.to(device)

    def tensors(rgb, rel, gt, raw):
        rgb_t = rgb_chw(rgb)
        gt_t = torch.as_tensor(gt, dtype=torch.float32)
        valid = (gt_t > 0.1) & (gt_t < 10.0) & torch.isfinite(gt_t)
        raw_t = torch.as_tensor(
            raw if raw is not None else np.zeros_like(rel, dtype=np.float32),
            dtype=torch.float32,
        )
        return (
            rgb_t,
            torch.as_tensor(rel, dtype=torch.float32),
            gt_t,
            valid,
            raw_t,
        )

    tr = tensors(train_rgb, train_rel, train_gt, raw_train)
    va = tensors(val_rgb, val_rel, val_gt, raw_val)
    loader = DataLoader(
        TensorDataset(*tr), batch_size=batch_size, shuffle=True, drop_last=False
    )
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs)
    coords = make_coords(train_rgb.shape[1], train_rgb.shape[2], device)

    hist = TrainHistory([], [], [], [])
    best_state = copy.deepcopy(model.state_dict())
    for epoch in range(epochs):
        model.train()
        losses = []
        for rgb, rel, gt, valid, raw in loader:
            rgb, rel, gt, valid, raw = [t.to(device) for t in (rgb, rel, gt, valid, raw)]
            if augment:
                if random.random() < 0.5:
                    rgb = torch.flip(rgb, dims=[3])
                    rel = torch.flip(rel, dims=[2])
                    gt = torch.flip(gt, dims=[2])
                    valid = torch.flip(valid, dims=[2])
                    raw = torch.flip(raw, dims=[2])
                b = rgb.shape[0]
                bright = 1.0 + (torch.rand(b, 1, 1, 1, device=device) - 0.5) * 0.20
                contrast = 1.0 + (torch.rand(b, 1, 1, 1, device=device) - 0.5) * 0.20
                media = rgb.mean((2, 3), keepdim=True)
                rgb = ((rgb - media) * contrast + media) * bright
                rgb = rgb.clamp(0.0, 1.0)

            pred = model(rgb, rel, coords, raw)
            log_pred = torch.log(pred.clamp_min(1e-3))
            log_gt = torch.log(gt.clamp_min(1e-3))
            loss = F.smooth_l1_loss(log_pred[valid], log_gt[valid])
            if edge_weight > 0:
                loss = loss + edge_weight * _masked_edge_loss(log_pred, log_gt, valid)
            if global_weight > 0:
                loss = loss + global_weight * _global_median_loss(log_pred, log_gt, valid)
            if ab_weight > 0:
                a_oracle, b_oracle = fit_log_affine(rel, gt, valid)
                a_pred, b_pred = model.scale_parameters(rgb, rel, raw)
                loss = loss + ab_weight * (
                    F.smooth_l1_loss(a_pred, a_oracle.detach())
                    + F.smooth_l1_loss(b_pred, b_oracle.detach())
                )
            opt.zero_grad()
            loss.backward()
            opt.step()
            losses.append(float(loss.detach()))
        sched.step()

        met = evaluate_adapter(model, va[0], va[1], va[2], va[4], device=device)
        hist.train_loss.append(float(np.mean(losses)))
        hist.val_mae.append(met["mae"])
        hist.val_delta1.append(met["delta1"])
        hist.val_rmse.append(met["rmse"])
        if met["mae"] < hist.best_val_mae:
            hist.best_val_mae = met["mae"]
            hist.best_epoch = epoch + 1
            best_state = copy.deepcopy(model.state_dict())
        if verbose:
            print(
                f"época {epoch + 1:02d}/{epochs} | loss {hist.train_loss[-1]:.4f} | "
                f"val MAE {met['mae']:.3f} m | δ<1.25 {met['delta1']:.3f} | "
                f"melhor {hist.best_val_mae:.3f} (época {hist.best_epoch})"
            )

    model.load_state_dict(best_state)
    return hist

@torch.no_grad()
def evaluate_adapter(
    model: MetricAdapter,
    rgb_t: torch.Tensor,
    rel_t: torch.Tensor,
    gt_t: torch.Tensor,
    raw_t: torch.Tensor | None = None,
    device: torch.device | None = None,
) -> dict[str, float]:
    device = device or torch.device("cpu")
    model.eval()
    rgb_t = rgb_chw(rgb_t)
    coords = make_coords(rgb_t.shape[-2], rgb_t.shape[-1], device)
    preds = []
    for i in range(0, len(rgb_t), 16):
        raw_batch = None
        if raw_t is not None:
            raw_batch = raw_t[i:i + 16].to(device)
        p = model(
            rgb_t[i:i + 16].to(device), rel_t[i:i + 16].to(device), coords, raw_batch
        )
        preds.append(p.cpu().numpy())
    pred = np.concatenate(preds)
    gt = gt_t.numpy()
    valid = (gt > 0.1) & (gt < 10.0) & np.isfinite(gt)
    ratio = pred[valid] / np.maximum(gt[valid], 1e-6)
    return {
        "mae": float(np.mean(np.abs(pred[valid] - gt[valid]))),
        "rmse": float(np.sqrt(np.mean((pred[valid] - gt[valid]) ** 2))),
        "delta1": float(np.mean((np.maximum(ratio, 1 / ratio) < 1.25))),
    }

@torch.no_grad()
def predict_metric(
    model: MetricAdapter,
    rgb: np.ndarray,
    rel: np.ndarray,
    raw: np.ndarray | None = None,
    device: torch.device | None = None,
) -> np.ndarray:
    device = device or torch.device("cpu")
    model.eval()
    t_rgb = rgb_chw(rgb).unsqueeze(0).to(device)
    t_rel = torch.from_numpy(rel).unsqueeze(0).float().to(device)
    t_raw = None
    if raw is not None:
        t_raw = torch.from_numpy(raw).unsqueeze(0).float().to(device)
    coords = make_coords(rgb.shape[0], rgb.shape[1], device)
    return model(t_rgb, t_rel, coords, t_raw)[0].cpu().numpy()
