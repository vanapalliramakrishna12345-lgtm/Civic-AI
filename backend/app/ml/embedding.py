import re, unicodedata, hashlib
from functools import lru_cache
import numpy as np
from ..database.store import ROOT, Vector

MODEL = ROOT / "models/all-MiniLM-L6-v2"
VERSION = "MiniLM-c9745ed1-normalized-v1"


def clean(*parts):
    t = unicodedata.normalize("NFKC", " ".join(str(x or "") for x in parts))
    return " ".join(re.sub(r"https?://\S+|www\.\S+|<[^>]+>|[*#_]+", " ", t).split())


def process(x):
    return clean(x["title"], x["description"])


@lru_cache(1)
def model():
    import torch

    torch.set_num_threads(4)
    from sentence_transformers import SentenceTransformer

    return SentenceTransformer(str(MODEL), device="cpu", local_files_only=True)


def embed(s, texts, progress=lambda *_: None):
    keys = [hashlib.sha256((VERSION + t).encode()).hexdigest() for t in texts]
    cache = {
        v.key: np.frombuffer(v.data, np.float32)
        for v in s.query(Vector).filter(Vector.key.in_(keys))
    }
    missing = [(k, t) for k, t in dict(zip(keys, texts)).items() if k not in cache]
    for i in range(0, len(missing), 64):
        batch = missing[i : i + 64]
        for (k, _), v in zip(
            batch,
            model().encode(
                [t for _, t in batch],
                normalize_embeddings=True,
                show_progress_bar=False,
            ),
        ):
            cache[k] = v
            s.add(Vector(key=k, model=VERSION, data=v.tobytes()))
        progress("Embedding", 10 + int(65 * min(i + 64, len(missing)) / len(missing)))
    return np.array([cache[k] for k in keys])
