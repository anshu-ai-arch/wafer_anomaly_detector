import numpy as np
from sklearn.metrics import accuracy_score, confusion_matrix, f1_score, recall_score


def summarize(y_true, y_pred, classes):
    cm = confusion_matrix(y_true, y_pred, labels=classes)
    off = cm.copy()
    np.fill_diagonal(off, 0)
    pairs = sorted(((int(off[i, j]), classes[i], classes[j]) for i in range(len(classes))
                    for j in range(len(classes)) if off[i, j]), reverse=True)[:5]
    return {
        "n": int(len(y_true)),
        "accuracy": float(accuracy_score(y_true, y_pred)),
        "macro_f1": float(f1_score(y_true, y_pred, labels=classes, average="macro", zero_division=0)),
        "per_class_recall": dict(zip(classes, map(float, recall_score(
            y_true, y_pred, labels=classes, average=None, zero_division=0)))),
        "confusion": cm.tolist(),
        "top_confusions": [{"count": n, "true": t, "pred": p} for n, t, p in pairs],
    }


def ece(conf, correct, bins=10):
    """Expected calibration error: gap between stated confidence and accuracy."""
    import numpy as np
    conf, correct = np.asarray(conf, float), np.asarray(correct, float)
    edges = np.linspace(0, 1, bins + 1)
    idx = np.clip(np.digitize(conf, edges[1:-1]), 0, bins - 1)
    return float(sum((idx == b).mean() * abs(correct[idx == b].mean() - conf[idx == b].mean())
                     for b in range(bins) if (idx == b).any()))
