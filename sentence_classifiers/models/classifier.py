import torch.nn as nn

from .base import SentenceModelBase, build_head
from .config import ORDINAL_HEADS, SentenceClassifierConfig
from .prediction import PredictionMixin


class SentenceClassifier(PredictionMixin, SentenceModelBase):
    """Encoder + pooling + classification head.

    Create a new one with `from_encoder`; reload a saved one with `from_pretrained`.
    """

    config_class = SentenceClassifierConfig

    def __init__(self, config: SentenceClassifierConfig, encoder: nn.Module | None = None):
        super().__init__(config)
        hidden_size = (
            encoder.config.hidden_size if encoder is not None else config.encoder["hidden_size"]
        )
        self.head = build_head(config.head, hidden_size, config.num_labels, config.cosine_scale)
        self.post_init()
        self._attach_encoder(config, encoder)

    @classmethod
    def from_encoder(
        cls,
        model_name_or_path: str,
        num_labels: int | None = None,
        labels: list[str] | None = None,
        peft_config=None,
        **config_kwargs,
    ):
        """Start from a pretrained encoder. Pass `labels` (names) or `num_labels`.

        With a `peft_config` (for example `peft.LoraConfig`), only the adapter and
        the head are trained.
        """
        if labels is not None:
            if num_labels not in (None, len(labels)):
                raise ValueError("num_labels does not match len(labels)")
            config_kwargs["id2label"] = dict(enumerate(labels))
            config_kwargs["label2id"] = {name: i for i, name in enumerate(labels)}
        elif num_labels is not None:
            config_kwargs["num_labels"] = num_labels
        else:
            raise ValueError("Pass either num_labels or labels")

        encoder, tokenizer = cls._load_encoder(model_name_or_path, peft_config, config_kwargs)
        model = cls(SentenceClassifierConfig(**config_kwargs), encoder=encoder)
        model.tokenizer = tokenizer
        return model

    def forward(
        self, input_ids, attention_mask, token_type_ids=None, labels=None, teacher_logits=None
    ):
        # Trainer reads this signature to decide which dataset columns to keep
        embeddings = self._encode(input_ids, attention_mask, token_type_ids)
        outputs = {"logits": self.head(embeddings)}
        # Training only, so Trainer does not collect them as predictions during evaluation
        if self.training:
            outputs["embeddings"] = embeddings
            if teacher_logits is not None:
                outputs["teacher_logits"] = teacher_logits
        return outputs

    def predict_logits(self, texts: str | list[str], batch_size: int = 32):
        """Raw head outputs, for example to use as `teacher_logits`."""
        width = self.config.num_labels - (self.config.head in ORDINAL_HEADS)
        return self._predict_in_batches(texts, batch_size, self.head, width)
