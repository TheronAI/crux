import torch
import numpy as np
import torch.nn as nn
import torch.nn.functional as F

from pathlib import Path
from typing import Optional


class RMSNorm(nn.Module):
    def __init__(self, dim: int, eps: float = 1e-6):
        super().__init__()
        self.weight = nn.Parameter(torch.ones(dim))
        self.eps = eps

    def forward(self, x):
        rms = torch.rsqrt(x.float().pow(2).mean(-1, keepdim=True) + self.eps)
        return (x * rms).to(x.dtype) * self.weight


class ReLUSquared(nn.Module):
    def forward(self, x):
        return F.relu(x).square()


def count_params(model: torch.nn.Module) -> int:
    return sum(p.numel() for p in model.parameters() if p.requires_grad)


def get_mem_usage() -> dict:
    if torch.cuda.is_available():
        to_mib = 1 / (1024**2)
        return {
            "allocated": torch.cuda.memory_allocated() * to_mib,
            "reserved": torch.cuda.memory_reserved() * to_mib,
        }
    return {"allocated": 0, "reserved": 0}


def diffusion_noising(
    clean_ids,
    alphas_cumprod,
    timesteps,
    mask_token_id=None,
    vocab_size=None,
    span_prob=0.5,
    max_span=16,
):
    B, L = clean_ids.shape
    device = clean_ids.device
    mask_prob = 1.0 - alphas_cumprod[timesteps].view(B, 1)

    if span_prob > 0 and torch.rand((), device=device) < span_prob:
        span_len = min(max_span, max(1, int(round(mask_prob.mean().item() * L))), L - 1)
        starts = torch.randint(0, L - span_len + 1, (B,), device=device)
        positions = starts[:, None] + torch.arange(span_len, device=device)[None, :]
        mask = torch.zeros(B, L, dtype=torch.bool, device=device)
        mask.scatter_(1, positions, True)
    else:
        mask = torch.bernoulli(mask_prob.expand(B, L)).bool()

    if mask_token_id is not None:
        noisy_ids = torch.where(mask, mask_token_id, clean_ids)
    else:
        random_tokens = torch.randint(0, vocab_size, (B, L), device=device)
        noisy_ids = torch.where(mask, random_tokens, clean_ids)
    return noisy_ids, mask


def set_seeds(seed: int = 42):
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed(seed)
    np.random.seed(seed)


def save_checkpoint(
    model: torch.nn.Module,
    optimizer: torch.optim.Optimizer,
    scheduler: torch.optim.lr_scheduler._LRScheduler,
    step: int,
    path: Path,
):
    if isinstance(model, torch.nn.DataParallel):
        model_state = model.module.state_dict()
    else:
        model_state = model.state_dict()
    checkpoint = {
        "step": step,
        "model_state_dict": model_state,
        "optimizer_state_dict": optimizer.state_dict(),
        "scheduler_state_dict": scheduler.state_dict() if scheduler else None,
    }
    torch.save(checkpoint, path)


def load_checkpoint(
    path: Path,
    model: torch.nn.Module,
    optimizer: Optional[torch.optim.Optimizer] = None,
    scheduler: Optional[torch.optim.lr_scheduler._LRScheduler] = None,
) -> int:
    checkpoint = torch.load(path, weights_only=False)
    if isinstance(model, torch.nn.DataParallel):
        model.module.load_state_dict(checkpoint["model_state_dict"])
    else:
        model.load_state_dict(checkpoint["model_state_dict"])
    if optimizer and "optimizer_state_dict" in checkpoint:
        optimizer.load_state_dict(checkpoint["optimizer_state_dict"])
    if scheduler and "scheduler_state_dict" in checkpoint:
        scheduler.load_state_dict(checkpoint["scheduler_state_dict"])
    return checkpoint["step"]
