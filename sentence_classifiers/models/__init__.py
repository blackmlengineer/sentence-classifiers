from transformers import AutoConfig

from .classifier import SentenceClassifier
from .config import MultiTaskConfig, SentenceClassifierConfig
from .multitask import MultiTaskSentenceClassifier, TaskView

# Lets AutoTokenizer recognise a saved model folder without a warning
for _config in (SentenceClassifierConfig, MultiTaskConfig):
    AutoConfig.register(_config.model_type, _config)

__all__ = [
    "MultiTaskConfig",
    "MultiTaskSentenceClassifier",
    "SentenceClassifier",
    "SentenceClassifierConfig",
    "TaskView",
]
