import torch
import torch.nn as nn
import torch.nn.functional as F


class BCEWithLogitsLoss(nn.Module):
    """Multi-label baseline. Labels are multi-hot, shape (batch, num_labels)."""

    def __init__(self, pos_weight: torch.Tensor | None = None):
        super().__init__()
        self.register_buffer("pos_weight", pos_weight)

    def forward(self, outputs, labels, num_items_in_batch=None):
        logits = outputs["logits"]
        pos_weight = None if self.pos_weight is None else self.pos_weight.to(logits)
        return F.binary_cross_entropy_with_logits(
            logits, labels.to(logits), pos_weight=pos_weight
        )
