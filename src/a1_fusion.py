"""
A1 validation-weighted fusion.

The fusion weight is selected exclusively using validation labels.
Test labels must never be passed to choose_validation_weight().
"""

import numpy as np
from sklearn.metrics import f1_score

CANDIDATE_WEIGHTS = (0.0, 0.25, 0.5, 0.75, 1.0)


def fuse_logits(logits_1d, logits_2d, alpha_1d):
    """
    Fuse two models using validation-selected probability weights.

    alpha_1d:
        Weight assigned to the 1-D model.
    1 - alpha_1d:
        Weight assigned to the 2-D model.
    """
    logits_1d = np.asarray(logits_1d, dtype=np.float64)
    logits_2d = np.asarray(logits_2d, dtype=np.float64)

    if logits_1d.shape != logits_2d.shape:
        raise ValueError("Both models must have matching logit shapes.")

    if not 0.0 <= alpha_1d <= 1.0:
        raise ValueError("alpha_1d must be between 0 and 1.")

    def softmax(x):
        x = x - np.max(x, axis=1, keepdims=True)
        exp_x = np.exp(x)
        return exp_x / exp_x.sum(axis=1, keepdims=True)

    probabilities_1d = softmax(logits_1d)
    probabilities_2d = softmax(logits_2d)

    return (
        alpha_1d * probabilities_1d
        + (1.0 - alpha_1d) * probabilities_2d
    )


def choose_validation_weight(
    logits_1d,
    logits_2d,
    validation_labels,
):
    """
    Select fusion weight by validation macro-F1 over {0, 0.25, 0.5, 0.75, 1}.
    Ties choose the weight closest to 0.5.
    """
    validation_labels = np.asarray(validation_labels, dtype=np.int64)

    best_alpha = None
    best_score = -1.0
    grid_scores = {}

    for alpha in CANDIDATE_WEIGHTS:
        fused = fuse_logits(logits_1d, logits_2d, float(alpha))
        predictions = np.argmax(fused, axis=1)
        score = float(
            f1_score(
                validation_labels,
                predictions,
                labels=[0, 1, 2, 3],
                average="macro",
                zero_division=0,
            )
        )
        grid_scores[f"{alpha:.2f}"] = score

        is_better = score > best_score + 1e-12
        is_tie_closer = (
            abs(score - best_score) <= 1e-12
            and best_alpha is not None
            and abs(alpha - 0.5) < abs(best_alpha - 0.5)
        )
        if is_better or is_tie_closer:
            best_score = score
            best_alpha = float(alpha)

    return {
        "alpha_1d": best_alpha,
        "alpha_2d": 1.0 - best_alpha,
        "validation_macro_f1": best_score,
        "grid_scores": grid_scores,
    }
