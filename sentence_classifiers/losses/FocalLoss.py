import torch
import torch.nn as nn
import torch.nn.functional as F


class FocalLoss(nn.Module):
    """Down-weights easy examples. `alpha` is an optional weight per class."""

    def __init__(self, gamma: float = 2.0, alpha: torch.Tensor | None = None):
        super().__init__()
        self.gamma = gamma
        self.register_buffer("alpha", alpha)

    def forward(self, outputs, labels, num_items_in_batch=None):
        logits = outputs["logits"]
        ce_loss = F.cross_entropy(logits, labels, reduction="none")
        p_t = torch.exp(-ce_loss)
        loss = (1.0 - p_t) ** self.gamma * ce_loss
        if self.alpha is not None:
            loss = self.alpha.to(logits)[labels] * loss
        return loss.mean()
