import torch.nn as nn
import torch.nn.functional as F


class GeneralizedCrossEntropyLoss(nn.Module):
    """Noise-robust loss. q near 0 behaves like cross-entropy, q = 1 like MAE."""

    def __init__(self, q: float = 0.7):
        super().__init__()
        if not (0.0 < q <= 1.0):
            raise ValueError("q must be in the interval (0, 1].")
        self.q = q

    def forward(self, outputs, labels, num_items_in_batch=None):
        probs = F.softmax(outputs["logits"].float(), dim=-1)
        p_t = probs.gather(dim=-1, index=labels.unsqueeze(-1)).squeeze(-1)
        return ((1.0 - (p_t + 1e-12) ** self.q) / self.q).mean()
