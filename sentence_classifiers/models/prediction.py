"""Turning head outputs into probabilities and labels. Shared by all models and task views."""

import torch

from .config import ORDINAL_HEADS


class PredictionMixin:
    """Needs `self.config` (head, problem_type, num_labels, id2label) and `predict_logits`."""

    def _exceed_probs(self, logits):
        """P(y > k) for each threshold of an ordinal head."""
        probs = logits.sigmoid()
        if self.config.head == "corn":
            return probs.cumprod(-1)
        # CORAL thresholds are not forced to stay ordered, so enforce it here
        return probs.cummin(-1).values

    def logits_to_probs(self, logits: torch.Tensor) -> torch.Tensor:
        """Head outputs to probabilities of shape (num_texts, num_labels)."""
        if self.config.head in ORDINAL_HEADS:
            exceed = self._exceed_probs(logits)
            ones = exceed.new_ones(len(exceed), 1)
            zeros = exceed.new_zeros(len(exceed), 1)
            cumulative = torch.cat([ones, exceed, zeros], dim=1)
            return cumulative[:, :-1] - cumulative[:, 1:]
        if self.config.problem_type == "multi_label_classification":
            return logits.sigmoid()
        return logits.softmax(-1)

    def logits_to_ranks(self, logits: torch.Tensor) -> torch.Tensor:
        """Ordinal heads only: the rank is the number of thresholds passed."""
        return (self._exceed_probs(logits) > 0.5).sum(-1)

    def predict_proba(self, texts: str | list[str], batch_size: int = 32) -> torch.Tensor:
        """Probabilities of shape (num_texts, num_labels)."""
        return self.logits_to_probs(self.predict_logits(texts, batch_size))

    def predict(
        self,
        texts: str | list[str],
        batch_size: int = 32,
        threshold: float = 0.5,
        top_k: int | None = None,
    ):
        """Label names. One per text, or a list per text for multi-label.

        With `top_k`, each text instead gets a list of (label, probability) pairs,
        most probable first, and `threshold` is not applied.

        A single string returns a single result instead of a list.
        """
        names = self.config.id2label
        if top_k is not None:
            if top_k < 1:
                raise ValueError("top_k must be at least 1")
            probs = self.predict_proba(texts, batch_size)
            top = probs.topk(min(top_k, self.config.num_labels), dim=-1)
            out = [
                [(names[i], p) for i, p in zip(ids, values)]
                for ids, values in zip(top.indices.tolist(), top.values.tolist())
            ]
        elif self.config.head in ORDINAL_HEADS:
            ranks = self.logits_to_ranks(self.predict_logits(texts, batch_size))
            out = [names[i] for i in ranks.tolist()]
        elif self.config.problem_type == "multi_label_classification":
            probs = self.predict_proba(texts, batch_size).tolist()
            out = [[names[i] for i, p in enumerate(row) if p >= threshold] for row in probs]
        else:
            out = [names[i] for i in self.predict_proba(texts, batch_size).argmax(-1).tolist()]
        return out[0] if isinstance(texts, str) else out
