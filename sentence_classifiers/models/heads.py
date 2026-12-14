import torch
import torch.nn as nn
import torch.nn.functional as F


class CosineHead(nn.Module):
    """Logits are scale * cosine(embedding, class weight). Required by ArcFaceLoss."""

    def __init__(self, in_features: int, num_labels: int, scale: float):
        super().__init__()
        self.scale = scale
        self.weight = nn.Parameter(torch.empty(num_labels, in_features))
        nn.init.xavier_uniform_(self.weight)

    def forward(self, embeddings):
        cosine = F.linear(F.normalize(embeddings, dim=-1), F.normalize(self.weight, dim=-1))
        return self.scale * cosine


class CoralHead(nn.Module):
    """One shared score plus K-1 thresholds, for ordered labels."""

    def __init__(self, in_features: int, num_labels: int):
        super().__init__()
        self.score = nn.Linear(in_features, 1, bias=False)
        self.bias = nn.Parameter(torch.linspace(1.0, -1.0, num_labels - 1))

    def forward(self, embeddings):
        return self.score(embeddings) + self.bias
