import csv
import os

import numpy as np
import torch
from sklearn import metrics as skm

from .metrics import classification_metrics, greater_is_better
from .models.config import ORDINAL_HEADS


class ClassificationEvaluator:
    """Evaluate a SentenceClassifier on a fixed set of texts.

    Labels are class ids or label names; for multi-label models, multi-hot rows.

        evaluator = ClassificationEvaluator(texts, labels, name="dev")
        results = evaluator(model)
        results[evaluator.primary_metric]
    """

    def __init__(
        self,
        texts: list[str],
        labels: list,
        name: str = "",
        batch_size: int = 32,
        threshold: float = 0.5,
        top_k: tuple[int, ...] = (3,),
        dcg_k: int | None = None,
        ece_bins: int = 15,
        primary_metric: str | None = None,
    ):
        if len(texts) != len(labels) or not texts:
            raise ValueError("texts and labels need the same non-zero length")
        self.texts = list(texts)
        self.labels = list(labels)
        self.name = name
        self.batch_size = batch_size
        self.threshold = threshold
        self.options = {"top_k": tuple(top_k), "dcg_k": dcg_k, "ece_bins": ece_bins}
        self._requested_primary = primary_metric
        self.primary_metric = None
        self.greater_is_better = True

    def __call__(
        self, model, output_path: str | None = None, epoch: int = -1, steps: int = -1
    ) -> dict[str, float]:
        """Return all metrics. With `output_path`, also append them to a CSV file there."""
        logits = model.predict_logits(self.texts, self.batch_size)
        results = self._score(model, logits, self._label_ids(model.config))
        results = self._finish(model.config, results)
        if output_path is not None:
            self._write_csv(output_path, results, epoch, steps)
        return results

    def compute_metrics(self, model):
        """A `compute_metrics` function for Trainer, scored on Trainer's eval_dataset.

        The texts and labels given to this evaluator are not used here.
        """

        def compute(eval_pred):
            logits = eval_pred.predictions
            if isinstance(logits, tuple):
                logits = logits[0]
            results = self._score(model, torch.as_tensor(logits).float(), eval_pred.label_ids)
            # Trainer adds its own eval_ prefix
            return self._finish(model.config, results)

        return compute

    def confusion_matrix(self, model) -> np.ndarray:
        """Rows are true classes, columns predictions. Multi-label: one 2x2 matrix per label."""
        preds = self._predict_ids(model, model.predict_logits(self.texts, self.batch_size))
        labels = self._label_ids(model.config)
        if model.config.problem_type == "multi_label_classification":
            return skm.multilabel_confusion_matrix(
                labels, preds, labels=list(range(model.config.num_labels))
            )
        return skm.confusion_matrix(labels, preds, labels=list(range(model.config.num_labels)))

    def report(self, model) -> str:
        """Per-class precision, recall, F1 and support."""
        preds = self._predict_ids(model, model.predict_logits(self.texts, self.batch_size))
        classes = list(range(model.config.num_labels))
        return skm.classification_report(
            self._label_ids(model.config),
            preds,
            labels=classes,
            target_names=[str(model.config.id2label[i]) for i in classes],
            zero_division=0,
        )

    def _label_ids(self, config):
        if config.problem_type == "multi_label_classification":
            return np.asarray(self.labels).astype(int)
        lookup = config.label2id
        try:
            return np.array([lookup[y] if isinstance(y, str) else int(y) for y in self.labels])
        except KeyError as error:
            raise ValueError(f"Unknown label name: {error}") from None

    def _predict_ids(self, model, logits):
        probs = model.logits_to_probs(logits)
        if model.config.head in ORDINAL_HEADS:
            return model.logits_to_ranks(logits).numpy()
        if model.config.problem_type == "multi_label_classification":
            return (probs >= self.threshold).int().numpy()
        return probs.argmax(-1).numpy()

    def _score(self, model, logits, labels):
        return classification_metrics(
            model.logits_to_probs(logits).numpy(),
            self._predict_ids(model, logits),
            labels,
            multi_label=model.config.problem_type == "multi_label_classification",
            ordinal=model.config.head in ORDINAL_HEADS,
            **self.options,
        )

    def _finish(self, config, results):
        primary = self._requested_primary
        if primary is None:
            if config.head in ORDINAL_HEADS:
                primary = "quadratic_weighted_kappa"
            elif config.num_labels == 1:
                primary = "mcc_micro"
            else:
                primary = "f1_macro"
        if primary not in results:
            raise ValueError(f"Unknown primary_metric {primary!r}. Choose from {sorted(results)}")
        prefix = f"{self.name}_" if self.name else ""
        self.primary_metric = prefix + primary
        self.greater_is_better = greater_is_better(primary)
        return {prefix + key: value for key, value in results.items()}

    def _write_csv(self, output_path, results, epoch, steps):
        os.makedirs(output_path, exist_ok=True)
        filename = f"classification_evaluation{'_' + self.name if self.name else ''}_results.csv"
        path = os.path.join(output_path, filename)
        new_file = not os.path.isfile(path)
        with open(path, "a", newline="", encoding="utf-8") as handle:
            writer = csv.writer(handle)
            if new_file:
                writer.writerow(["epoch", "steps", *results])
            writer.writerow([epoch, steps, *results.values()])
