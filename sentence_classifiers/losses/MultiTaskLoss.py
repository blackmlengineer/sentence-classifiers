import torch.nn as nn

from .BCEWithLogitsLoss import BCEWithLogitsLoss
from .CrossEntropyLoss import CrossEntropyLoss
from .ordinal import CoralLoss, CornLoss


class MultiTaskLoss(nn.Module):
    """Applies each task's loss to its own rows.

    A task's share is proportional to its rows in the batch times its weight.
    Tasks without an entry in `losses` get the standard loss for their head.
    """

    def __init__(
        self,
        model,
        losses: dict[str, nn.Module] | None = None,
        weights: dict[str, float] | None = None,
    ):
        super().__init__()
        losses, weights = losses or {}, weights or {}
        unknown = (set(losses) | set(weights)) - set(model.task_names)
        if unknown:
            raise ValueError(f"Unknown tasks: {sorted(unknown)}")
        self.tasks = model.config.tasks
        self.losses = nn.ModuleDict(
            {t["name"]: losses.get(t["name"]) or self._default(t) for t in self.tasks}
        )
        self.weights = {t["name"]: float(weights.get(t["name"], 1.0)) for t in self.tasks}

    @staticmethod
    def _default(task):
        if task["head"] == "coral":
            return CoralLoss(len(task["labels"]))
        if task["head"] == "corn":
            return CornLoss(len(task["labels"]))
        if task["problem_type"] == "multi_label_classification":
            return BCEWithLogitsLoss()
        return CrossEntropyLoss()

    def forward(self, outputs, labels, num_items_in_batch=None):
        task_ids = labels[:, 0].long()
        total, weight_sum = 0.0, 0.0
        for index, task in enumerate(self.tasks):
            rows = task_ids == index
            count = int(rows.sum())
            if not count:
                continue
            name, size = task["name"], len(task["labels"])
            width = size - (task["head"] in ("coral", "corn"))
            selected = {"logits": outputs["logits"][rows, :width]}
            if "embeddings" in outputs:
                selected["embeddings"] = outputs["embeddings"][rows]
            if task["problem_type"] == "multi_label_classification":
                target = labels[rows, 1 : 1 + size]
            else:
                target = labels[rows, 1].long()
            share = self.weights[name] * count
            total = total + share * self.losses[name](selected, target)
            weight_sum += share
        return total / max(weight_sum, 1e-12)
