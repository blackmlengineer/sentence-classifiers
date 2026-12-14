"""Losses for ordered labels 0 < 1 < ... < K-1. The head outputs K-1 logits."""

import torch
import torch.nn as nn
import torch.nn.functional as F


def _rank_targets(logits, labels, num_labels):
    """targets[i, k] is 1 if labels[i] > k."""
    if logits.size(-1) != num_labels - 1:
        raise ValueError(
            f"Expected {num_labels - 1} logits, got {logits.size(-1)}. "
            'Build the model with head="coral" or head="corn".'
        )
    thresholds = torch.arange(num_labels - 1, device=labels.device)
    return (labels.unsqueeze(-1) > thresholds).to(logits.dtype)


class CoralLoss(nn.Module):
    """CORAL (Cao et al., 2020). Use with head="coral"."""

    def __init__(self, num_labels: int):
        super().__init__()
        self.num_labels = num_labels

    def forward(self, outputs, labels, num_items_in_batch=None):
        logits = outputs["logits"].float()
        targets = _rank_targets(logits, labels, self.num_labels)
        loss = F.binary_cross_entropy_with_logits(logits, targets, reduction="none")
        return loss.sum(-1).mean()


class CornLoss(nn.Module):
    """CORN (Shi et al., 2021). Use with head="corn".

    Logit k models P(y > k | y > k-1), so it only learns from examples with y >= k.
    """

    def __init__(self, num_labels: int):
        super().__init__()
        self.num_labels = num_labels

    def forward(self, outputs, labels, num_items_in_batch=None):
        logits = outputs["logits"].float()
        targets = _rank_targets(logits, labels, self.num_labels)
        thresholds = torch.arange(self.num_labels - 1, device=labels.device)
        included = labels.unsqueeze(-1) >= thresholds
        loss = F.binary_cross_entropy_with_logits(logits, targets, reduction="none")
        return (loss * included).sum() / included.sum()
