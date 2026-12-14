import torch.nn as nn
import torch.nn.functional as F


class SymmetricCrossEntropyLoss(nn.Module):
    """Noise-robust loss (Wang et al., 2019): alpha * CE + beta * reverse CE.

    `log_zero` stands in for log(0) in the reverse term.
    """

    def __init__(self, alpha: float = 0.1, beta: float = 1.0, log_zero: float = -4.0):
        super().__init__()
        self.alpha = alpha
        self.beta = beta
        self.log_zero = log_zero

    def forward(self, outputs, labels, num_items_in_batch=None):
        logits = outputs["logits"].float()
        ce = F.cross_entropy(logits, labels)
        p_t = F.softmax(logits, dim=-1).gather(-1, labels.unsqueeze(-1)).squeeze(-1)
        # With one-hot targets, reverse CE reduces to -log_zero * (1 - p_t)
        reverse_ce = (-self.log_zero * (1.0 - p_t)).mean()
        return self.alpha * ce + self.beta * reverse_ce
