import math

import torch
import torch.nn as nn
import torch.nn.functional as F


class ArcFaceLoss(nn.Module):
    """Additive angular margin. Needs a model built with head="cosine".

    `scale` must equal the model's `config.cosine_scale`.
    """

    def __init__(self, scale: float = 30.0, margin: float = 0.30):
        super().__init__()
        self.scale = scale
        self.margin = margin
        self.cos_m = math.cos(margin)
        self.sin_m = math.sin(margin)
        self.th = math.cos(math.pi - margin)
        self.mm = math.sin(math.pi - margin) * margin

    def forward(self, outputs, labels, num_items_in_batch=None):
        cosine = outputs["logits"].float() / self.scale
        if cosine.detach().abs().max() > 1.0 + 1e-3:
            raise ValueError('ArcFaceLoss needs head="cosine" and scale=config.cosine_scale')
        cosine = cosine.clamp(-1.0 + 1e-7, 1.0 - 1e-7)
        sine = torch.sqrt(1.0 - cosine**2)

        phi = cosine * self.cos_m - sine * self.sin_m
        phi = torch.where(cosine > self.th, phi, cosine - self.mm)

        one_hot = F.one_hot(labels, num_classes=cosine.size(-1)).to(cosine.dtype)
        logits = (one_hot * phi + (1.0 - one_hot) * cosine) * self.scale
        return F.cross_entropy(logits, labels)
