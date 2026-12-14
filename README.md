# sentence-classifiers

Sentence-Transformers-style text classification on top of `transformers`.

```python
from sentence_classifiers import SentenceClassifier, FocalLoss

model = SentenceClassifier.from_encoder(
    "sentence-transformers/all-MiniLM-L6-v2", labels=["negative", "positive"]
)
```

Train with `transformers.Trainer`, passing a loss as `compute_loss_func` (see `example.py`,
which also needs `datasets`). Then:

```python
model.save_pretrained("my-model")
model = SentenceClassifier.from_pretrained("my-model")
model.predict("What a fantastic product")
model.predict("What a fantastic product", top_k=3)  # [(label, probability), ...]
model.predict_proba(["What a fantastic product"])   # all probabilities, as a tensor
```

## Options for `from_encoder`

| Option | Values | Default |
|---|---|---|
| `pooling` | `"mean"`, `"cls"` | `"mean"` |
| `normalize` | `True`, `False` | `False` |
| `head` | `"linear"`, `"cosine"`, `"coral"`, `"corn"` | `"linear"` |
| `cosine_scale` | float | `30.0` |
| `problem_type` | `"single_label_classification"`, `"multi_label_classification"` | `"single_label_classification"` |
| `max_seq_length` | int | the encoder limit |

## Losses

| Loss | Use it for |
|---|---|
| `CrossEntropyLoss` | The default. `weight=` for class imbalance |
| `FocalLoss` | Imbalance with many easy examples |
| `LogitAdjustmentLoss` | Long-tailed classes |
| `LabelSmoothingLoss` | Overconfident models |
| `GeneralizedCrossEntropyLoss` | Noisy labels |
| `ArcFaceLoss` | Many similar classes. Needs `head="cosine"` |
| `BCEWithLogitsLoss` | Multi-label baseline |
| `AsymmetricLoss` | Multi-label with mostly negative labels |
| `LDAMLoss` | Long-tailed classes. Needs `head="cosine"` |
| `SymmetricCrossEntropyLoss` | Noisy labels |
| `SupervisedContrastiveLoss` | Many similar classes. Needs repeated labels within a batch |

For class-balanced weighting, pass the helper's output to another loss:

```python
weights = class_balanced_weights([900, 90, 10])
CrossEntropyLoss(weight=weights)  # or FocalLoss(alpha=weights)
```

## Ordinal labels

For ordered classes, list the labels from lowest to highest and use matching head and loss:

```python
model = SentenceClassifier.from_encoder(name, labels=["1", "2", "3", "4", "5"], head="corn")
loss = CornLoss(num_labels=5)  # or head="coral" with CoralLoss
```

Training labels are integers from 0 to K-1. `Trainer.predict` returns K-1 logits,
so use `model.predict` for classes.

## Distillation

```python
data = data.add_column("teacher_logits", teacher.predict_logits(data["text"]).tolist())
loss = DistillationLoss(temperature=2.0, alpha=0.5)
```

| Loss | Use it for |
|---|---|
| `DistillationLoss` | Single-label |
| `MultiLabelDistillationLoss` | Multi-label |
| `LogitMSELoss` | Single-label, matching raw logits |

Do this before removing the `text` column. The teacher's classes must be in the same order
as the student's. Ordinal teachers and students are not supported by these losses.

Multi-label training needs `problem_type="multi_label_classification"` and multi-hot labels.

## Evaluation

```python
from sentence_classifiers import ClassificationEvaluator

evaluator = ClassificationEvaluator(texts, labels, name="dev")
results = evaluator(model, output_path="results")  # dict, also appended to a CSV
print(results[evaluator.primary_metric])
print(evaluator.report(model))
evaluator.confusion_matrix(model)
```

To get the same metrics during training, pass
`compute_metrics=evaluator.compute_metrics(model)` to `Trainer`. They are computed on
`Trainer`'s `eval_dataset` and appear with an `eval_` prefix.

| Task | Metrics |
|---|---|
| Single-label | accuracy, balanced accuracy, top-k accuracy, precision/recall/F1 (macro, micro, weighted), MCC, Cohen's kappa, ROC AUC, average precision, Brier score, log loss, ECE, DCG, NDCG |
| Binary, extra | precision/recall/F1 of class 1, specificity |
| Ordinal, extra | MAE, MSE, accuracy within 1, quadratic weighted kappa |
| Multi-label | subset accuracy, Hamming loss, Jaccard, precision/recall/F1, MCC, ROC AUC, average precision, Brier score, log loss, ECE, DCG, NDCG |

Conventions:

- Macro precision, recall and F1 cover every class of the model. A class missing from
  both the data and predictions counts as 0.
- AUC and average precision skip classes that lack positives or negatives, and are `nan`
  if no class qualifies. Cohen's kappa is also `nan` when labels and predictions are all
  one class.
- The Brier score ranges 0-1 for binary tasks and 0-2 for multiclass.
- DCG and NDCG rank the classes of each text by probability.
- The default primary metric is macro F1, or quadratic weighted kappa for ordinal heads.