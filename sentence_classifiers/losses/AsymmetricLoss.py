import torch
import torch.nn as nn
import torch.nn.functional as F


class AsymmetricLoss(nn.Module):
    """Multi-label loss that down-weights easy negatives (Ridnik et al., 2021).

    Summed over labels, averaged over the batch.
    """

    def __init__(self, gamma_neg: float = 4.0, gamma_pos: float = 1.0, clip: float = 0.05):
        super().__init__()
        self.gamma_neg = gamma_neg
        self.gamma_pos = gamma_pos
        self.clip = clip

    def forward(self, outputs, labels, num_items_in_batch=None):
        logits = outputs["logits"].float()
        labels = labels.to(logits)
        p = torch.sigmoid(logits)
        # Shift negative probabilities so very easy negatives contribute nothing
        p_neg = (p - self.clip).clamp(min=0)

        pos = labels * (1 - p) ** self.gamma_pos * F.logsigmoid(logits)
        neg = (1 - labels) * p_neg**self.gamma_neg * torch.log((1 - p_neg).clamp(min=1e-8))
        return -(pos + neg).sum(dim=-1).mean()
