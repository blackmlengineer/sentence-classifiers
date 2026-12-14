import torch.nn as nn
import torch.nn.functional as F


class LabelSmoothingLoss(nn.Module):
    def __init__(self, smoothing: float = 0.1):
        super().__init__()
        self.smoothing = smoothing

    def forward(self, outputs, labels, num_items_in_batch=None):
        return F.cross_entropy(outputs["logits"], labels, label_smoothing=self.smoothing)
