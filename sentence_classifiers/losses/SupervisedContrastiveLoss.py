import torch
import torch.nn as nn
import torch.nn.functional as F

from .CrossEntropyLoss import CrossEntropyLoss


class SupervisedContrastiveLoss(nn.Module):
    """A classification loss plus supervised contrastive (Khosla et al., 2020).

    total = base_loss + weight * contrastive

    The base loss is what trains the classification head. The contrastive term pulls
    texts with the same label together, so it needs batches with repeated labels.
    It is applied only in training: evaluation loss is the base loss alone.
    Single-label only.
    """

    def __init__(
        self,
        temperature: float = 0.1,
        weight: float = 0.5,
        base_loss: nn.Module | None = None,
    ):
        super().__init__()
        self.temperature = temperature
        self.weight = weight
        self.base_loss = base_loss if base_loss is not None else CrossEntropyLoss()

    def forward(self, outputs, labels, num_items_in_batch=None):
        base = self.base_loss(outputs, labels, num_items_in_batch)
        # The model only returns embeddings while training
        if "embeddings" not in outputs:
            return base
        return base + self.weight * self.contrastive(outputs["embeddings"], labels)

    def contrastive(self, embeddings, labels):
        z = F.normalize(embeddings.float(), dim=-1)
        similarity = z @ z.T / self.temperature
        not_self = ~torch.eye(len(labels), dtype=torch.bool, device=labels.device)
        positives = (labels[:, None] == labels[None, :]) & not_self

        log_prob = similarity - torch.logsumexp(
            similarity.masked_fill(~not_self, float("-inf")), dim=1, keepdim=True
        )
        count = positives.sum(1)
        has_positive = count > 0
        if not has_positive.any():
            return z.sum() * 0.0
        per_anchor = -(log_prob * positives).sum(1)[has_positive] / count[has_positive]
        return per_anchor.mean()
