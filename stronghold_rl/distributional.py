"""Two-Hot categorical distributional value and multi-task auxiliary supervision."""
from __future__ import annotations

import torch
from torch.nn import functional as F

VALUE_BINS = 51
VALUE_MIN = -4.0
VALUE_MAX = 4.0


def two_hot_targets(values: torch.Tensor, bins: torch.Tensor) -> torch.Tensor:
    """Project scalar targets `[B]` onto two adjacent support bins `[B, K]`."""
    vals = values.float().clamp(float(bins[0]), float(bins[-1]))
    k = bins.shape[0]
    step = (bins[-1] - bins[0]) / float(k - 1)
    pos = (vals - bins[0]) / step
    low = pos.floor().long().clamp(0, k - 2)
    high = low + 1
    w_high = (pos - low.float()).clamp(0.0, 1.0)
    w_low = 1.0 - w_high
    out = torch.zeros((vals.shape[0], k), dtype=torch.float32, device=vals.device)
    ar = torch.arange(vals.shape[0], device=vals.device)
    out[ar, low] = w_low
    out[ar, high] = w_high
    return out


def two_hot_loss(logits: torch.Tensor, targets: torch.Tensor, bins: torch.Tensor) -> torch.Tensor:
    """Cross-entropy loss between predicted value-bin logits `[B, K]` and two-hot targets."""
    probs_tgt = two_hot_targets(targets, bins)
    log_probs = F.log_softmax(logits.float(), dim=-1)
    return -(probs_tgt * log_probs).sum(dim=-1).mean()


def expected_value(logits: torch.Tensor, bins: torch.Tensor) -> torch.Tensor:
    """Expected scalar value `E[V]` from categorical bin logits `[B, K]`."""
    probs = F.softmax(logits.float(), dim=-1)
    return (probs * bins.to(probs.dtype)).sum(dim=-1)


def split_aux_raw(aux_raw: torch.Tensor) -> dict[str, torch.Tensor]:
    """Unpack `[B, 4]` auxiliary head outputs into named predictions."""
    return {
        "aux_victory_logit": aux_raw[:, 0],
        "aux_rounds_pred": torch.sigmoid(aux_raw[:, 1]),
        "aux_boss_dmg_pred": torch.sigmoid(aux_raw[:, 2]),
        "aux_next_lp_loss_pred": torch.sigmoid(aux_raw[:, 3]),
    }


def auxiliary_loss(
    aux_raw: torch.Tensor,
    targets: dict[str, torch.Tensor],
) -> tuple[torch.Tensor, dict[str, torch.Tensor]]:
    """Compute multi-task auxiliary representation supervision loss."""
    preds = split_aux_raw(aux_raw.float())
    vic_tgt = targets["aux_victory"].float()
    rnd_tgt = targets["aux_rounds"].float().clamp(0.0, 1.0)
    boss_tgt = targets["aux_boss_dmg"].float().clamp(0.0, 1.0)
    lp_tgt = targets["aux_next_lp_loss"].float().clamp(0.0, 1.0)

    vic_loss = F.binary_cross_entropy_with_logits(preds["aux_victory_logit"], vic_tgt)
    rnd_loss = F.smooth_l1_loss(preds["aux_rounds_pred"], rnd_tgt, beta=0.1)
    boss_loss = F.smooth_l1_loss(preds["aux_boss_dmg_pred"], boss_tgt, beta=0.1)
    lp_loss = F.smooth_l1_loss(preds["aux_next_lp_loss_pred"], lp_tgt, beta=0.05)

    total = 0.5 * vic_loss + 1.0 * rnd_loss + 0.5 * boss_loss + 1.0 * lp_loss
    vic_acc = ((preds["aux_victory_logit"] > 0.0).float() == (vic_tgt > 0.5).float()).float().mean()
    parts = {
        "aux_loss": total,
        "aux_victory_bce": vic_loss,
        "aux_rounds_l1": rnd_loss,
        "aux_boss_dmg_l1": boss_loss,
        "aux_next_lp_l1": lp_loss,
        "aux_victory_acc": vic_acc,
    }
    return total, parts
