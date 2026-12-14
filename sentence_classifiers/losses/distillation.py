"""Train a student to imitate a teacher.

Add a `teacher_logits` column to the training data, with classes in the same order
as the student's. The base loss uses the true labels:

    total = alpha * distillation + (1 - alpha) * base_loss

Evaluation loss is the base loss alone.
"""

import torch
import torch.nn as nn
import torch.nn.functional as F

from .BCEWithLogitsLoss import BCEWithLogitsLoss
from .CrossEntropyLoss import CrossEntropyLoss


class _Distillation(nn.Module):
    def __init__(self, alpha: float, base_loss: nn.Module):
        super().__init__()
        if not 0.0 <= alpha <= 1.0:
            raise ValueError("alpha must be in the interval [0, 1].")
        self.alpha = alpha
        self.base_loss = base_loss

    def forward(self, outputs, labels, num_items_in_batch=None):
        base = self.base_loss(outputs, labels, num_items_in_batch)
        if "teacher_logits" not in outputs:
            # The model returns embeddings only in training, where the teacher is required
            if "embeddings" in outputs:
                raise ValueError("The training data needs a teacher_logits column.")
            return base
        student = outputs["logits"].float()
        teacher = outputs["teacher_logits"].to(student).detach()
        if teacher.shape != student.shape:
            raise ValueError(f"teacher_logits {teacher.shape} != student logits {student.shape}")
        return self.alpha * self.distill(student, teacher) + (1.0 - self.alpha) * base


class DistillationLoss(_Distillation):
    """Soft-target distillation for single-label tasks (Hinton et al., 2015)."""

    def __init__(self, temperature: float = 2.0, alpha: float = 0.5, base_loss=None):
        super().__init__(alpha, base_loss if base_loss is not None else CrossEntropyLoss())
        self.temperature = temperature

    def distill(self, student, teacher):
        t = self.temperature
        kl = F.kl_div(
            F.log_softmax(student / t, dim=-1),
            F.log_softmax(teacher / t, dim=-1),
            reduction="batchmean",
            log_target=True,
        )
        return kl * t**2


class MultiLabelDistillationLoss(_Distillation):
    """Per-label soft targets. Zero distillation when student matches teacher."""

    def __init__(self, temperature: float = 2.0, alpha: float = 0.5, base_loss=None):
        super().__init__(alpha, base_loss if base_loss is not None else BCEWithLogitsLoss())
        self.temperature = temperature

    def distill(self, student, teacher):
        t = self.temperature
        target = torch.sigmoid(teacher / t)
        cross = F.binary_cross_entropy_with_logits(student / t, target, reduction="none")
        entropy = F.binary_cross_entropy_with_logits(teacher / t, target, reduction="none")
        return (cross - entropy).sum(-1).mean() * t**2


class LogitMSELoss(_Distillation):
    """Match the teacher's logits directly. No temperature to tune."""

    def __init__(self, alpha: float = 0.5, base_loss=None):
        super().__init__(alpha, base_loss if base_loss is not None else CrossEntropyLoss())

    def distill(self, student, teacher):
        return F.mse_loss(student, teacher)
