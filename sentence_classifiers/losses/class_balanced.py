import torch


def class_balanced_weights(class_counts: list[int], beta: float = 0.999) -> torch.Tensor:
    """Per-class weights from the "effective number" of samples (Cui et al., 2019).

    The weights average to 1. Pass them as `CrossEntropyLoss(weight=...)` or
    `FocalLoss(alpha=...)`. beta=0 gives equal weights; closer to 1 approaches
    inverse-frequency weighting.
    """
    if not 0.0 <= beta < 1.0:
        raise ValueError("beta must be in the interval [0, 1).")
    counts = torch.tensor(class_counts, dtype=torch.float64)
    if (counts <= 0).any():
        raise ValueError("Every class needs at least one sample.")
    weights = (1.0 - beta) / (1.0 - beta**counts)
    return (weights * len(class_counts) / weights.sum()).float()
