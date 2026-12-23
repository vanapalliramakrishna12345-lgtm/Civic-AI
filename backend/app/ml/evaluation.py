from collections import Counter
import numpy as np
import pandas as pd
from sklearn.metrics import adjusted_rand_score
from sklearn.feature_extraction.text import TfidfVectorizer
from .engine import group, cosine, embed, process, constraints
from ..services.sample import truth, raw


def metrics(y, p, rows):
    y = np.array(y)
    p = np.unique(np.asarray(p), return_inverse=True)[1].ravel()
    a, b = np.triu_indices(len(p), 1)
    same = y[a] == y[b]
    predicted_pair = p[a] == p[b]
    masks = dict(
        TP=same & predicted_pair,
        FP=~same & predicted_pair,
        FN=same & ~predicted_pair,
        TN=~same & ~predicted_pair,
    )
    counts = {k: int(m.sum()) for k, m in masks.items()}
    tp, fp, fn, _ = counts.values()
    examples = {
        k: [
            [rows[a[i]]["complaint_id"], rows[b[i]]["complaint_id"]]
            for i in np.flatnonzero(m)[:4]
        ]
        for k, m in masks.items()
        if k != "TN"
    }
    return dict(
        **counts,
        records=len(y),
        predicted=len(set(p)),
        actual=len(set(y)),
        precision=tp / max(1, tp + fp),
        recall=tp / max(1, tp + fn),
        F1=2 * tp / max(1, 2 * tp + fp + fn),
        purity=sum(max(Counter(y[p == i]).values()) for i in set(p)) / max(1, len(y)),
        ARI=adjusted_rand_score(y, p),
        examples=examples,
    )


def evaluate(s, t=0.75, full=True):
    data = pd.read_csv(raw)
    label = pd.read_csv(truth)
    result = {}
    for split in ["validation", "held"] if full else ["validation"]:
        part = label[label.split == split]
        rows = (
            data.set_index("complaint_id")
            .loc[part.complaint_id]
            .reset_index()
            .to_dict("records")
        )
        texts = list(map(process, rows))
        v = embed(s, texts)
        sim = cosine(v.tobytes(), len(v))
        ok = constraints(rows)[0]

        def score(p):
            return metrics(part.ground_truth_incident_id, p, rows)

        if split == "validation":
            if not full:
                return score(group(sim, t, ok))
            result["curve"] = [
                dict(threshold=h, **score(group(sim, h, ok)))
                for h in sorted(
                    set(
                        [0.3, 0.45, 0.55, 0.6, 0.65, 0.7, 0.75, 0.8, 0.85, 0.9, 0.95, t]
                    )
                )
            ]
            best = max(result["curve"], key=lambda x: x["F1"])["threshold"]
            result["selected"] = best
        tf = TfidfVectorizer().fit_transform(texts)
        result[split] = {
            "Exact": score(texts),
            "TF-IDF": score(group((tf @ tf.T).toarray(), t)),
            "MiniLM": score(group(sim, t)),
            "Constrained": score(group(sim, t, ok)),
            "Validation choice": score(group(sim, best, ok)),
        }
    return result

