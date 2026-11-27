"""Reconstruction loss functions emphasizing both global fidelity and masked-region accuracy."""

from __future__ import annotations

from typing import Dict, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F


class CombinedReconstructionLoss(nn.Module):
    """Weighted sum of global L1 loss and masked-region L1 loss.

    Mask convention:
        mask == 1.0 indicates missing/damaged pixels.
        mask == 0.0 indicates known/intact pixels.
    """

    def __init__(
        self,
        l1_weight: float = 1.0,
        masked_l1_weight: float = 5.0,
        eps: float = 1e-6,
    ) -> None:
        super().__init__()
        self.l1_weight = float(l1_weight)
        self.masked_l1_weight = float(masked_l1_weight)
        self.eps = float(eps)

    def compute_components(
        self,
        prediction: torch.Tensor,
        target: torch.Tensor,
        mask: torch.Tensor,
    ) -> Tuple[torch.Tensor, Dict[str, float]]:
        """Compute total combined loss and scalar component diagnostics."""
        if prediction.shape != target.shape:
            raise ValueError(
                f"Prediction shape {tuple(prediction.shape)} does not match target shape {tuple(target.shape)}."
            )
        if mask.shape != target.shape:
            raise ValueError(
                f"Mask shape {tuple(mask.shape)} does not match target shape {tuple(target.shape)}."
            )

        abs_diff = torch.abs(prediction - target)
        global_l1 = torch.mean(abs_diff)

        masked_sum = torch.sum(mask)
        masked_l1 = torch.sum(abs_diff * mask) / (masked_sum + self.eps)

        unmasked_mask = 1.0 - mask
        unmasked_sum = torch.sum(unmasked_mask)
        unmasked_l1 = torch.sum(abs_diff * unmasked_mask) / (unmasked_sum + self.eps)

        total_loss = (self.l1_weight * global_l1) + (self.masked_l1_weight * masked_l1)

        components = {
            "total_loss": float(total_loss.detach().item()),
            "global_l1": float(global_l1.detach().item()),
            "masked_l1": float(masked_l1.detach().item()),
            "unmasked_l1": float(unmasked_l1.detach().item()),
        }
        return total_loss, components

    def forward(
        self,
        prediction: torch.Tensor,
        target: torch.Tensor,
        mask: torch.Tensor,
    ) -> torch.Tensor:
        total_loss, _ = self.compute_components(prediction, target, mask)
        return total_loss
