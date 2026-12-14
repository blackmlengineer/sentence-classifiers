import torch
import torch.nn as nn
import torch.nn.functional as F


class LogitAdjustmentLoss(nn.Module):
    """For long-tailed data. Priors are added during training only, not in predict()."""

    def __init__(self, class_counts: list[int], tau: float = 1.0):
        super().__init__()
        counts = torch.tensor(class_counts, dtype=torch.float32)
        priors = counts / counts.sum()
        self.register_buffer("log_priors", tau * torch.log(priors + 1e-12))

    def forward(self, outputs, labels, num_items_in_batch=None):
        logits = outputs["logits"]
        if logits.size(-1) != self.log_priors.numel():
            raise ValueError("class_counts needs one entry per label")
        return F.cross_entropy(logits + self.log_priors.to(logits), labels)
