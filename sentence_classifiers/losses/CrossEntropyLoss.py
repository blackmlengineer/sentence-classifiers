import torch
import torch.nn as nn
import torch.nn.functional as F


class CrossEntropyLoss(nn.Module):
    """Single-label cross-entropy. Pass `weight` (one per class) for imbalanced data."""

    def __init__(self, weight: torch.Tensor | None = None):
        super().__init__()
        self.register_buffer("weight", weight)

    def forward(self, outputs, labels, num_items_in_batch=None):
        logits = outputs["logits"]
        weight = None if self.weight is None else self.weight.to(logits)
        return F.cross_entropy(logits, labels, weight=weight)
