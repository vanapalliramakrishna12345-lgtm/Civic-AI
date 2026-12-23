import re
from collections import Counter, defaultdict
from datetime import datetime, timedelta, timezone
from functools import lru_cache
import numpy as np
from sklearn.cluster import AgglomerativeClustering
from sklearn.metrics.pairwise import haversine_distances
from sklearn.feature_extraction.text import TfidfVectorizer
from .embedding import process, embed

levels = ["Low", "Medium", "High", "Critical"]
weights = [35, 30, 20, 15]


def now():
    return (
        datetime.now(timezone(timedelta(hours=5, minutes=30)))
        .replace(tzinfo=None, microsecond=0)
        .isoformat()
    )


def dt(x):
    return datetime.fromisoformat(x["submitted_at"])


def constraints(rows):
    coords = np.radians(
        np.array([[x["latitude"], x["longitude"]] for x in rows], float)
    )
    known = np.isfinite(coords).all(axis=1)
    geo = np.full((len(rows), len(rows)), np.nan)
    if known.any():
        geo[np.ix_(known, known)] = haversine_distances(coords[known]) * 6371000
    day = np.array(
        [(dt(x) - datetime(1970, 1, 1)).total_seconds() / 86400 for x in rows]
    )
    gap = np.abs(day[:, None] - day)
    area = np.array([x["area"].strip().casefold() for x in rows])
    ok = (area[:, None] == area) & (np.isnan(geo) | (geo <= 500)) & (gap <= 7)
    return ok, geo, gap


@lru_cache(2)
def cosine(buf, n):
    v = np.frombuffer(buf, np.float32).reshape(n, -1)
    return (v @ v.T).clip(-1, 1)


def group(sim, t, ok=True):
    if len(sim) < 2:
        return np.zeros(len(sim), int)
    dist = np.where(ok, 1 - sim, 3.0)
    np.fill_diagonal(dist, 0)
    return AgglomerativeClustering(
        n_clusters=None,
        metric="precomputed",
        linkage="complete",
        distance_threshold=1 - t + 1e-7,
    ).fit_predict(dist)


def danger(text):
    return any(
        not re.search(
            r"\b(no|not|never|without|isn't|isnt|false)\b(?:\s+\w+){0,4}\s*$",
            text[: m.start()],
            re.I,
        )
        for m in re.finditer(
            r"\b(accidents?|dangerous|electric shock|exposed wires?|open manholes?|injury|injuries|fire|emergency|life[- ]threatening)\b",
            text,
            re.I,
        )
    )


def priority(rows, w, stamp):
    flags = [danger(process(x)) for x in rows]
    u = max(
        min(100, (levels.index(x["reported_urgency"]) + 1) * 25 + 25 * f)
        for x, f in zip(rows, flags)
    )
    risk = max(
        100
        if re.search("hospital|school", x["location"], re.I)
        else 80
        if re.search("bus|junction|station", x["location"], re.I)
        else 40
        for x in rows
    )
    days = max(
        0, (datetime.fromisoformat(stamp) - max(map(dt, rows))).total_seconds() / 86400
    )
    parts = [
        round(a * b / 100, 2)
        for a, b in zip(
            [min(100, len(rows) * 12.5), u, risk, 100 * 2 ** (-days / 30)], w
        )
    ]
    score = round(sum(parts), 2)
    return dict(
        parts=parts,
        score=score,
        priority=levels[sum(score >= n for n in (40, 60, 80))],
        emergency=any(flags) or any(x["reported_urgency"] == "Critical" for x in rows),
        urgency=u,
    )


def analyze(s, rows, t, w, stamp, progress=lambda *_: None):
    if not rows:
        return [], []
    texts = list(map(process, rows))
    v = embed(s, texts, progress)
    progress("Clustering", 80)
    sim = cosine(v.tobytes(), len(v))
    ok, geo, gap = constraints(rows)
    labels = group(sim, t, ok)
    groups = defaultdict(list)
    for i, g in enumerate(labels):
        groups[g].append(i)
    tf = TfidfVectorizer(token_pattern=r"(?u)\b\w+\b")
    mat = tf.fit_transform([x + " civic" for x in texts])
    names = tf.get_feature_names_out()
    result = []
    for indices in groups.values():
        sub = sim[np.ix_(indices, indices)]
        rep = indices[sub.sum(axis=1).argmax()]
        r = rows[rep]
        items = [rows[i] for i in indices]
        n = len(items)
        terms = np.asarray(mat[indices].sum(axis=0)).ravel()
        keys = [
            names[i]
            for i in terms.argsort()[::-1]
            if terms[i]
            and names[i]
            not in {
                "the",
                "civic",
                "a",
                "in",
                "at",
                "near",
                "of",
                "is",
                "to",
                "it",
                "this",
                "our",
                "for",
                "and",
            }
        ][:5]
        points = [
            (x["latitude"], x["longitude"]) for x in items if x["latitude"] is not None
        ]
        dates = sorted(x["submitted_at"] for x in items)
        members = [
            dict(
                id=rows[i]["complaint_id"],
                sim=float(sim[i, rep]),
                meters=None if np.isnan(geo[i, rep]) else round(float(geo[i, rep])),
                days=round(float(gap[i, rep]), 3),
            )
            for i in indices
        ]
        result.append(
            dict(
                id="I-" + str(len(result) + 1).zfill(4),
                title=r["title"],
                summary=r["description"],
                area=r["area"],
                location=r["location"],
                category=Counter(x["category"] for x in items).most_common(1)[0][0],
                representative=r["complaint_id"],
                count=n,
                average=float(sub[np.triu_indices(n, 1)].mean()) if n > 1 else None,
                center=np.mean(points, axis=0).tolist() if points else None,
                first=dates[0],
                last=dates[-1],
                keywords=keys,
                members=members,
                **priority(items, w, stamp),
            )
        )
    return sorted(result, key=lambda g: -g["score"]), labels
