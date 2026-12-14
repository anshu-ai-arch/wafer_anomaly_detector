"""Vision-only baselines on frozen embeddings. These are the numbers the VLM agent
has to be compared against."""
import numpy as np
from sklearn.linear_model import LogisticRegression
from .metrics import summarize


def knn_predict(Xr, yr, Xt, k=5):
    """Similarity-weighted k-nearest-neighbour vote (cosine; inputs are L2-normalised)."""
    yr = np.asarray(yr)
    classes = np.unique(yr)
    sims = Xt @ Xr.T
    k = min(k, Xr.shape[0])
    top = np.argpartition(-sims, k - 1, axis=1)[:, :k]
    votes = np.zeros((Xt.shape[0], len(classes)))
    for j, c in enumerate(classes):
        votes[:, j] = (np.take_along_axis(sims, top, 1) * (yr[top] == c)).sum(1)
    return classes[votes.argmax(1)]


def linear_fit(X, y, C=10.0):
    return LogisticRegression(C=C, max_iter=3000, class_weight="balanced").fit(X, y)


def centroid_predict(Xr, yr, Xt):
    yr = np.asarray(yr)
    classes = np.unique(yr)
    cents = np.stack([Xr[yr == c].mean(0) for c in classes])
    cents /= np.linalg.norm(cents, axis=1, keepdims=True)
    return classes[(Xt @ cents.T).argmax(1)]


def full_pool(Xr, yr, Xc, yc, Xt, yt, classes):
    """kNN and linear probe using the whole reference pool; C picked on the calib split."""
    out = {f"knn_k{k}": summarize(yt, knn_predict(Xr, yr, Xt, k), classes) for k in (1, 5)}
    best = max((0.1, 1.0, 10.0, 100.0),
               key=lambda C: summarize(yc, linear_fit(Xr, yr, C).predict(Xc), classes)["macro_f1"])
    out["linear"] = summarize(yt, linear_fit(Xr, yr, best).predict(Xt), classes) | {"C": best}
    return out


def kshot_curve(Xr, yr, Xt, yt, classes, shots=(1, 2, 5, 10, 15, 30), seeds=5):
    """Accuracy / macro-F1 when only k labeled images per class exist (mean and std over seeds)."""
    yr = np.asarray(yr)
    curve = {}
    for k in shots:
        runs = {"linear": [], "centroid": []}
        for s in range(seeds):
            rng = np.random.default_rng(1000 * k + s)
            idx = np.concatenate([rng.permutation(np.flatnonzero(yr == c))[:k] for c in classes])
            preds = {"linear": linear_fit(Xr[idx], yr[idx]).predict(Xt),
                     "centroid": centroid_predict(Xr[idx], yr[idx], Xt)}
            for m, p in preds.items():
                r = summarize(yt, p, classes)
                runs[m].append((r["accuracy"], r["macro_f1"]))
        curve[str(k)] = {m: {"accuracy_mean": float(np.mean([a for a, _ in v])),
                             "macro_f1_mean": float(np.mean([f for _, f in v])),
                             "macro_f1_std": float(np.std([f for _, f in v]))} for m, v in runs.items()}
    return curve


def zero_shot(Xt, yt, text_emb, classes):
    return summarize(yt, np.asarray(classes)[(Xt @ text_emb.T).argmax(1)], classes)
