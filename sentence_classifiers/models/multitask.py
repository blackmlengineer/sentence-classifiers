from types import SimpleNamespace

import torch
import torch.nn as nn
import torch.nn.functional as F

from .base import SentenceModelBase, build_head
from .config import MultiTaskConfig, output_width
from .prediction import PredictionMixin


class TaskView(PredictionMixin):
    """One task of a multi-task model, usable like a single-task classifier."""

    def __init__(self, model, name):
        self.model = model
        self.name = name
        spec = model.config.task(name)
        labels = spec["labels"]
        self.config = SimpleNamespace(
            head=spec["head"],
            problem_type=spec["problem_type"],
            num_labels=len(labels),
            id2label=dict(enumerate(labels)),
            label2id={label: i for i, label in enumerate(labels)},
        )

    def predict_logits(self, texts: str | list[str], batch_size: int = 32):
        head = self.model.heads[self.name]
        return self.model._predict_in_batches(texts, batch_size, head, output_width(self.config))


class MultiTaskSentenceClassifier(SentenceModelBase):
    """One shared encoder with a classification head per task.

    Every training row belongs to one task, so tasks may come from different datasets.
    """

    config_class = MultiTaskConfig

    def __init__(self, config: MultiTaskConfig, encoder: nn.Module | None = None):
        super().__init__(config)
        hidden_size = (
            encoder.config.hidden_size if encoder is not None else config.encoder["hidden_size"]
        )
        self.heads = nn.ModuleDict(
            {
                task["name"]: build_head(
                    task["head"], hidden_size, len(task["labels"]), config.cosine_scale
                )
                for task in config.tasks
            }
        )
        self.post_init()
        self._attach_encoder(config, encoder)

    @classmethod
    def from_encoder(
        cls, model_name_or_path: str, tasks: dict[str, dict], peft_config=None, **config_kwargs
    ):
        """`tasks` maps a task name to {"labels": [...], "head": ..., "problem_type": ...}.

        Only "labels" is required.
        """
        config_kwargs["tasks"] = [{"name": name, **spec} for name, spec in tasks.items()]
        encoder, tokenizer = cls._load_encoder(model_name_or_path, peft_config, config_kwargs)
        model = cls(MultiTaskConfig(**config_kwargs), encoder=encoder)
        model.tokenizer = tokenizer
        return model

    @property
    def task_names(self) -> list[str]:
        return [task["name"] for task in self.config.tasks]

    def forward(self, input_ids, attention_mask, task_ids, token_type_ids=None, labels=None):
        embeddings = self._encode(input_ids, attention_mask, token_type_ids)
        width = self.config.logit_width
        # Each row takes its own task's logits, zero-padded to a common width.
        # Every head stays in the graph, which keeps distributed training happy.
        logits = 0
        for index, name in enumerate(self.task_names):
            out = self.heads[name](embeddings)
            out = F.pad(out, (0, width - out.size(-1)))
            logits = logits + out * (task_ids == index).unsqueeze(-1).to(out.dtype)
        outputs = {"logits": logits}
        if self.training:
            outputs["embeddings"] = embeddings
        return outputs

    def prepare_dataset(self, data: dict[str, tuple[list[str], list]]) -> list[dict]:
        """Turn {task: (texts, labels)} into tokenized rows for Trainer.

        Labels are ids or names; multi-hot rows for multi-label tasks. In each row,
        `labels` is [task id, label values..., padding].
        """
        unknown = set(data) - set(self.task_names)
        if unknown:
            raise ValueError(f"Unknown tasks: {sorted(unknown)}")
        rows = []
        for name, (texts, labels) in data.items():
            if len(texts) != len(labels):
                raise ValueError(f"{name}: texts and labels differ in length")
            index = self.task_names.index(name)
            view = self.task(name)
            multi = view.config.problem_type == "multi_label_classification"
            for text, label in zip(texts, labels):
                if multi:
                    values = [float(v) for v in label]
                    if len(values) != view.config.num_labels:
                        raise ValueError(f"{name}: each label row needs one value per label")
                else:
                    value = view.config.label2id[label] if isinstance(label, str) else int(label)
                    if not 0 <= value < view.config.num_labels:
                        raise ValueError(f"{name}: label {label!r} is out of range")
                    values = [float(value)]
                row = dict(
                    self.tokenizer(text, truncation=True, max_length=self.config.max_seq_length)
                )
                row["task_ids"] = index
                padding = [0.0] * (self.config.label_width - len(values))
                row["labels"] = [float(index), *values, *padding]
                rows.append(row)
        return rows

    def task(self, name: str) -> TaskView:
        if name not in self.task_names:
            raise ValueError(f"Unknown task {name!r}. Choose from {self.task_names}")
        return TaskView(self, name)

    def predict(self, texts, task: str, **kwargs):
        return self.task(task).predict(texts, **kwargs)

    def predict_proba(self, texts, task: str, batch_size: int = 32) -> torch.Tensor:
        return self.task(task).predict_proba(texts, batch_size)
