import numpy as np
from sklearn.metrics import average_precision_score, roc_auc_score


def exact_threshold(scores, labels):
    scores = np.asarray(scores, dtype=np.float64).reshape(-1)
    labels = np.asarray(labels, dtype=np.int8).reshape(-1)
    if len(scores) != len(labels) or not len(scores) or not np.isfinite(scores).all():
        raise ValueError("Finite, aligned validation scores and labels are required.")
    if set(np.unique(labels)) != {0, 1}:
        raise ValueError("Validation must contain normal and attack flows.")
    order = np.argsort(-scores, kind="stable")
    sorted_scores, y = scores[order], labels[order]
    ends = np.r_[sorted_scores[:-1] != sorted_scores[1:], True]
    tp = np.cumsum(y == 1, dtype=np.int64)[ends]
    fp = np.cumsum(y == 0, dtype=np.int64)[ends]
    positives, negatives = int((y == 1).sum()), int((y == 0).sum())
    fn, tn = positives - tp, negatives - fp
    macro = 0.5 * (
        2 * tp / np.maximum(2 * tp + fp + fn, 1)
        + 2 * tn / np.maximum(2 * tn + fp + fn, 1)
    )
    values = np.r_[negatives / max(2 * negatives + positives, 1), macro]
    thresholds = np.r_[np.nextafter(sorted_scores[0], np.inf), sorted_scores[ends]]
    return float(thresholds[np.argmax(values)])


def paper_metrics(labels, scores, threshold):
    labels, scores = np.asarray(labels), np.asarray(scores)
    if not np.isfinite(scores).all() or set(np.unique(labels)) != {0, 1}:
        raise ValueError("Evaluation requires finite scores and both classes.")
    predicted = scores >= threshold
    tp = int(((labels == 1) & predicted).sum())
    fp = int(((labels == 0) & predicted).sum())
    tn = int(((labels == 0) & ~predicted).sum())
    fn = int(((labels == 1) & ~predicted).sum())
    attack_f1 = 2 * tp / max(2 * tp + fp + fn, 1)
    normal_f1 = 2 * tn / max(2 * tn + fp + fn, 1)
    return {
        "acc": (tp + tn) / len(labels),
        "pr_auc": float(average_precision_score(labels, scores)),
        "roc_auc": float(roc_auc_score(labels, scores)),
        "macro_f1": 0.5 * (attack_f1 + normal_f1),
        "attack_f1": attack_f1,
        "precision": tp / max(tp + fp, 1),
        "recall": tp / max(tp + fn, 1),
        "fpr": fp / max(fp + tn, 1),
    }
