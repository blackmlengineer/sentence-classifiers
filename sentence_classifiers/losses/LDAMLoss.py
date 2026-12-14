import torch
import torch.nn as nn
import torch.nn.functional as F


class LDAMLoss(nn.Module):
    """Label-distribution-aware margins (Cao et al., 2019): rarer classes get larger margins.

    Needs a model built with head="cosine". `scale` must equal `config.cosine_scale`.
    """

    def __init__(
        self,
        class_counts: list[int],
        max_margin: float = 0.5,
        scale: float = 30.0,
        weight: torch.Tensor | None = None,
    ):
        super().__init__()
        counts = torch.tensor(class_counts, dtype=torch.float32)
        if (counts <= 0).any():
            raise ValueError("Every class needs at least one sample.")
        margins = counts**-0.25
        self.register_buffer("margins", margins * (max_margin / margins.max()))
        self.register_buffer("weight", weight)
        self.scale = scale

    def forward(self, outputs, labels, num_items_in_batch=None):
        cosine = outputs["logits"].float() / self.scale
        if cosine.size(-1) != self.margins.numel():
            raise ValueError("class_counts needs one entry per label")
        if cosine.detach().abs().max() > 1.0 + 1e-3:
            raise ValueError('LDAMLoss needs head="cosine" and scale=config.cosine_scale')

        one_hot = F.one_hot(labels, num_classes=cosine.size(-1)).to(cosine.dtype)
        logits = (cosine - one_hot * self.margins.to(cosine)) * self.scale
        weight = None if self.weight is None else self.weight.to(cosine)
        return F.cross_entropy(logits, labels, weight=weight)
