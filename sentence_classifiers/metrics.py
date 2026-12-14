"""Classification metrics from class probabilities and predictions."""

import numpy as np
from sklearn import metrics as skm

_LOWER_IS_BETTER = ("brier_score", "log_loss", "ece", "hamming_loss", "mae", "mse")


def greater_is_better(metric: str) -> bool:
    return not metric.endswith(_LOWER_IS_BETTER)


def expected_calibration_error(confidence, correct, bins: int = 15) -> float:
    """Gap between confidence and accuracy, averaged over equal-width bins."""
    index = np.clip((confidence * bins).astype(int), 0, bins - 1)
    gap = 0.0
    for b in np.unique(index):
        in_bin = index == b
        gap += in_bin.mean() * abs(confidence[in_bin].mean() - correct[in_bin].mean())
    return float(gap)


def _ranking_scores(onehot, probs, function):
    """AUC or average precision: macro and support-weighted over classes.

    A class is skipped if the data holds only positives or only negatives for it.
    """
    scores, support = [], []
    for k in range(onehot.shape[1]):
        positives = onehot[:, k].sum()
        if 0 < positives < len(onehot):
            scores.append(function(onehot[:, k], probs[:, k]))
            support.append(positives)
    if not scores:
        return float("nan"), float("nan")
    return float(np.mean(scores)), float(np.average(scores, weights=support))


def _precision_recall_f1(y_true, y_pred, **kwargs):
    out = {}
    for average in ("macro", "micro", "weighted"):
        precision, recall, f1, _ = skm.precision_recall_fscore_support(
            y_true, y_pred, average=average, zero_division=0, **kwargs
        )
        out[f"precision_{average}"] = precision
        out[f"recall_{average}"] = recall
        out[f"f1_{average}"] = f1
    return out


def _dcg(onehot, probs, dcg_k):
    """Ranks the classes of each text by probability; true classes are relevant."""
    out = {}
    suffix = "" if dcg_k is None else f"@{dcg_k}"
    out[f"dcg{suffix}"] = skm.dcg_score(onehot, probs, k=dcg_k)
    out[f"ndcg{suffix}"] = skm.ndcg_score(onehot, probs, k=dcg_k)
    return out


def classification_metrics(
    probs,
    preds,
    labels,
    *,
    multi_label: bool = False,
    ordinal: bool = False,
    top_k: tuple[int, ...] = (3,),
    dcg_k: int | None = None,
    ece_bins: int = 15,
) -> dict[str, float]:
    """probs: (n, num_labels). preds and labels: class ids (n,), or multi-hot if multi_label."""
    probs = np.asarray(probs, dtype=np.float64)
    preds, labels = np.asarray(preds), np.asarray(labels)
    n, num_labels = probs.shape
    if n == 0 or len(labels) != n or len(preds) != n:
        raise ValueError("probs, preds and labels need the same non-zero length")
    if num_labels < 2 and not multi_label:
        raise ValueError("Single-label metrics need at least two classes")
    classes = list(range(num_labels))
    eps = 1e-12

    if multi_label:
        onehot = labels.astype(int)
        preds = preds.astype(int)
        if onehot.shape != probs.shape:
            raise ValueError("Multi-label labels must be multi-hot, shape (n, num_labels)")
        out = {
            "subset_accuracy": (preds == onehot).all(1).mean(),
            "hamming_loss": (preds != onehot).mean(),
            "jaccard_samples": skm.jaccard_score(
                onehot, preds, average="samples", zero_division=1
            )
            if num_labels > 1
            else skm.jaccard_score(onehot[:, 0], preds[:, 0], zero_division=1),
            "mcc_macro": np.mean(
                [skm.matthews_corrcoef(onehot[:, k], preds[:, k]) for k in classes]
            ),
            "mcc_micro": skm.matthews_corrcoef(onehot.ravel(), preds.ravel()),
            "brier_score": ((probs - onehot) ** 2).mean(),
            "log_loss": -(
                onehot * np.log(np.clip(probs, eps, 1))
                + (1 - onehot) * np.log(np.clip(1 - probs, eps, 1))
            ).mean(),
            "ece": expected_calibration_error(probs.ravel(), onehot.ravel(), ece_bins),
        }
        if num_labels > 1:
            out.update(_precision_recall_f1(onehot, preds, labels=classes))
            out.update(_dcg(onehot, probs, dcg_k))
    else:
        if labels.min() < 0 or labels.max() >= num_labels:
            raise ValueError(f"Labels must be between 0 and {num_labels - 1}")
        onehot = np.eye(num_labels, dtype=int)[labels]
        true_prob = probs[np.arange(n), labels]
        squared = (probs - onehot) ** 2
        present = np.unique(labels)
        out = {
            "accuracy": (preds == labels).mean(),
            # Mean recall over the classes that occur in the data
            "balanced_accuracy": skm.recall_score(
                labels, preds, labels=present, average="macro", zero_division=0
            ),
            "mcc": skm.matthews_corrcoef(labels, preds),
            "cohen_kappa": skm.cohen_kappa_score(labels, preds, labels=classes),
            # Binary: positive class only, range 0-1. Multiclass: summed, range 0-2.
            "brier_score": squared[:, 1].mean() if num_labels == 2 else squared.sum(1).mean(),
            "log_loss": -np.log(np.clip(true_prob, eps, 1)).mean(),
            # Confidence of the most probable class against whether that class is right
            "ece": expected_calibration_error(
                probs.max(1), (probs.argmax(1) == labels).astype(float), ece_bins
            ),
        }
        out.update(_precision_recall_f1(labels, preds, labels=classes))
        out.update(_dcg(onehot, probs, dcg_k))
        for k in top_k:
            if 1 < k < num_labels:
                top = np.argsort(-probs, axis=1, kind="stable")[:, :k]
                out[f"accuracy_top{k}"] = (top == labels[:, None]).any(1).mean()

        if num_labels == 2:
            tn, fp, fn, tp = skm.confusion_matrix(labels, preds, labels=classes).ravel()
            out["precision_positive"] = tp / (tp + fp) if tp + fp else 0.0
            out["recall_positive"] = tp / (tp + fn) if tp + fn else 0.0
            out["f1_positive"] = 2 * tp / (2 * tp + fp + fn) if tp + fp + fn else 0.0
            out["specificity"] = tn / (tn + fp) if tn + fp else 0.0

        if ordinal:
            distance = np.abs(preds - labels)
            out["mae"] = distance.mean()
            out["mse"] = (distance**2).mean()
            out["accuracy_within_1"] = (distance <= 1).mean()
            out["quadratic_weighted_kappa"] = skm.cohen_kappa_score(
                labels, preds, labels=classes, weights="quadratic"
            )

    # AUC and average precision
    if not multi_label and num_labels == 2:
        if 0 < labels.sum() < n:
            out["roc_auc"] = skm.roc_auc_score(labels, probs[:, 1])
            out["average_precision"] = skm.average_precision_score(labels, probs[:, 1])
        else:
            out["roc_auc"] = out["average_precision"] = float("nan")
    else:
        for name, function in (
            ("roc_auc", skm.roc_auc_score),
            ("average_precision", skm.average_precision_score),
        ):
            out[f"{name}_macro"], out[f"{name}_weighted"] = _ranking_scores(onehot, probs, function)
        if multi_label:
            for name, function in (
                ("roc_auc", skm.roc_auc_score),
                ("average_precision", skm.average_precision_score),
            ):
                flat = onehot.ravel()
                out[f"{name}_micro"] = (
                    function(flat, probs.ravel()) if 0 < flat.sum() < flat.size else float("nan")
                )

    return {key: float(value) for key, value in out.items()}
