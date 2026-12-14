"""Encoder, pooling, PEFT, tokenization and saving shared by the models."""

import torch
import torch.nn as nn
import torch.nn.functional as F
from transformers import AutoConfig, AutoModel, AutoTokenizer, PreTrainedModel

from .heads import CoralHead, CosineHead

_HUB_KWARGS = ("cache_dir", "local_files_only", "revision", "subfolder", "token")


def build_head(head: str, hidden_size: int, num_labels: int, cosine_scale: float) -> nn.Module:
    if head == "cosine":
        return CosineHead(hidden_size, num_labels, cosine_scale)
    if head == "coral":
        return CoralHead(hidden_size, num_labels)
    if head == "corn":
        return nn.Linear(hidden_size, num_labels - 1)
    return nn.Linear(hidden_size, num_labels)


def _import_peft():
    try:
        import peft
    except ImportError as error:
        raise ImportError('PEFT support needs: pip install "sentence-classifiers[peft]"') from error
    return peft


def _peft_to_dict(peft_config) -> dict:
    """A JSON-safe copy of a PEFT config, so it can be stored in the model config."""
    if peft_config.is_prompt_learning:
        raise ValueError("Prompt-learning methods are not supported. Use LoRA, IA3 or similar.")
    out = {}
    for key, value in peft_config.to_dict().items():
        if isinstance(value, set):
            value = sorted(value)
        out[key] = getattr(value, "value", value)
    out["inference_mode"] = False
    return out


class SentenceModelBase(PreTrainedModel):
    def _attach_encoder(self, config, encoder):
        """Call after post_init, so pretrained weights are never re-initialised."""
        if encoder is None:
            encoder_config = dict(config.encoder)
            encoder = AutoModel.from_config(
                AutoConfig.for_model(encoder_config.pop("model_type"), **encoder_config)
            )
        if config.peft is not None:
            peft = _import_peft()
            # Freezes the encoder apart from the adapter weights
            encoder = peft.get_peft_model(encoder, peft.get_peft_config(dict(config.peft)))
        self.encoder = encoder
        self.tokenizer = None
        self._frozen = [n for n, p in self.named_parameters() if not p.requires_grad]

    @staticmethod
    def _load_encoder(model_name_or_path, peft_config, config_kwargs):
        """Pretrained encoder and tokenizer; fills in the matching config settings."""
        encoder = AutoModel.from_pretrained(model_name_or_path, dtype=torch.float32)
        tokenizer = AutoTokenizer.from_pretrained(model_name_or_path)
        config_kwargs.setdefault(
            "max_seq_length",
            min(
                tokenizer.model_max_length,
                getattr(encoder.config, "max_position_embeddings", 512),
            ),
        )
        config_kwargs["encoder"] = encoder.config.to_dict()
        if peft_config is not None:
            config_kwargs["peft"] = _peft_to_dict(peft_config)
        return encoder, tokenizer

    def merge_peft(self):
        """Fold the adapter into the encoder weights. The model then no longer needs `peft`."""
        if self.config.peft is None:
            raise ValueError("This model has no PEFT adapter")
        self.encoder = self.encoder.merge_and_unload()
        self.encoder.requires_grad_(True)
        self.config.peft = None
        self._frozen = []
        return self

    @classmethod
    def from_pretrained(cls, pretrained_model_name_or_path, *args, **kwargs):
        hub_kwargs = {k: kwargs[k] for k in _HUB_KWARGS if k in kwargs}
        model = super().from_pretrained(pretrained_model_name_or_path, *args, **kwargs)
        # Loading weights resets requires_grad, so freeze the PEFT base model again
        for name in model._frozen:
            model.get_parameter(name).requires_grad_(False)
        model.tokenizer = AutoTokenizer.from_pretrained(pretrained_model_name_or_path, **hub_kwargs)
        return model

    def save_pretrained(self, save_directory, *args, **kwargs):
        super().save_pretrained(save_directory, *args, **kwargs)
        if self.tokenizer is not None:
            self.tokenizer.save_pretrained(save_directory)

    def _encode(self, input_ids, attention_mask, token_type_ids):
        """Pooled embeddings."""
        inputs = {"input_ids": input_ids, "attention_mask": attention_mask}
        if token_type_ids is not None:
            inputs["token_type_ids"] = token_type_ids
        tokens = self.encoder(**inputs).last_hidden_state
        if self.config.pooling == "cls":
            # First real token, which also works with left padding
            first = attention_mask.int().argmax(dim=1)
            embeddings = tokens[torch.arange(tokens.size(0), device=tokens.device), first]
        else:
            mask = attention_mask.unsqueeze(-1).to(tokens.dtype)
            embeddings = (tokens * mask).sum(1) / mask.sum(1).clamp(min=1e-9)
        if self.config.normalize:
            embeddings = F.normalize(embeddings, dim=-1)
        return embeddings

    @torch.inference_mode()
    def _predict_in_batches(self, texts, batch_size, logits_fn, width):
        """Run `logits_fn(embeddings)` over the texts in evaluation mode."""
        if self.tokenizer is None:
            raise ValueError("No tokenizer attached. Set model.tokenizer first.")
        if isinstance(texts, str):
            texts = [texts]
        if not texts:
            return torch.empty(0, width)

        was_training = self.training
        self.eval()
        results = []
        for start in range(0, len(texts), batch_size):
            batch = self.tokenizer(
                texts[start : start + batch_size],
                padding=True,
                truncation=True,
                max_length=self.config.max_seq_length,
                return_tensors="pt",
            ).to(self.device)
            embeddings = self._encode(
                batch["input_ids"], batch["attention_mask"], batch.get("token_type_ids")
            )
            results.append(logits_fn(embeddings).float().cpu())
        self.train(was_training)
        return torch.cat(results)
