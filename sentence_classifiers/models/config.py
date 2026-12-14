from transformers import PretrainedConfig

POOLING = ("mean", "cls")
HEADS = ("linear", "cosine", "coral", "corn")
ORDINAL_HEADS = ("coral", "corn")
PROBLEM_TYPES = ("single_label_classification", "multi_label_classification")


class SentenceClassifierConfig(PretrainedConfig):
    """Everything needed to rebuild a SentenceClassifier from disk."""

    model_type = "sentence-classifier"

    def __init__(
        self,
        encoder: dict | None = None,
        pooling: str = "mean",
        normalize: bool = False,
        head: str = "linear",
        cosine_scale: float = 30.0,
        max_seq_length: int | None = None,
        peft: dict | None = None,
        **kwargs,
    ):
        kwargs.setdefault("problem_type", "single_label_classification")
        super().__init__(**kwargs)
        if pooling not in POOLING:
            raise ValueError(f"pooling must be one of {POOLING}, got {pooling!r}")
        if head not in HEADS:
            raise ValueError(f"head must be one of {HEADS}, got {head!r}")
        if self.problem_type not in PROBLEM_TYPES:
            raise ValueError(f"problem_type must be one of {PROBLEM_TYPES}")
        if head in ORDINAL_HEADS:
            if self.problem_type != "single_label_classification":
                raise ValueError("Ordinal heads need single-label problem_type")
            if self.num_labels < 2:
                raise ValueError("Ordinal heads need at least two labels")
        self.encoder = encoder
        self.pooling = pooling
        self.normalize = normalize
        self.head = head
        self.cosine_scale = cosine_scale
        self.max_seq_length = max_seq_length
        self.peft = peft


def output_width(task) -> int:
    """Number of logits a task's head produces."""
    return task.num_labels - (task.head in ORDINAL_HEADS)


class MultiTaskConfig(SentenceClassifierConfig):
    model_type = "multitask-sentence-classifier"

    def __init__(self, tasks: list[dict] | None = None, **kwargs):
        super().__init__(**kwargs)
        # A list, because saved JSON does not keep dictionary order
        self.tasks = []
        for task in tasks or []:
            task = {"head": "linear", "problem_type": "single_label_classification", **task}
            name = task["name"]
            if not name or "." in name:
                raise ValueError(f"Invalid task name {name!r}")
            if len(task.get("labels", [])) < 2:
                raise ValueError(f"Task {name!r} needs at least two labels")
            if task["head"] not in HEADS or task["problem_type"] not in PROBLEM_TYPES:
                raise ValueError(f"Task {name!r} has an unknown head or problem_type")
            multi = task["problem_type"] == "multi_label_classification"
            if multi and task["head"] in ORDINAL_HEADS:
                raise ValueError(f"Task {name!r}: ordinal heads need single-label data")
            self.tasks.append(task)

    def task(self, name: str) -> dict:
        return next(task for task in self.tasks if task["name"] == name)

    @property
    def logit_width(self) -> int:
        return max(len(t["labels"]) - (t["head"] in ORDINAL_HEADS) for t in self.tasks)

    @property
    def label_width(self) -> int:
        """Task id plus the longest label row."""
        multi = "multi_label_classification"
        return 1 + max(len(t["labels"]) if t["problem_type"] == multi else 1 for t in self.tasks)
