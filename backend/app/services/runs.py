from threading import RLock
from time import perf_counter
from fastapi import HTTPException
from ..database.store import (
    Session,
    Dataset,
    Complaint,
    History,
    Setting,
    Run,
    Cluster,
    Score,
    Member,
    Evaluation,
    init,
)
from ..ml.engine import analyze, now
from ..ml.embedding import VERSION
from ..ml.evaluation import evaluate
from .sample import generate
from ..schemas.input import Report, Config

lock = RLock()


def current(s):
    return s.get(Setting, 1).value


def active(s):
    return s.get(Run, current(s)["run"])


def insert(s, rows, name, sample=False):
    d = Dataset(name=name, sample=int(sample))
    s.add(d)
    s.flush()
    s.add_all([Complaint(dataset=d.id, code=x["complaint_id"], body=x) for x in rows])
    s.flush()
    s.add_all(
        [
            History(record=c.id, status=c.body["status"], at=c.body["submitted_at"])
            for c in s.query(Complaint).filter_by(dataset=d.id)
        ]
    )
    return d.id


def rebuild(s, d, config, progress=lambda *_: None):
    start = perf_counter()
    rows = [
        c.body for c in s.query(Complaint).filter_by(dataset=d).order_by(Complaint.id)
    ]
    stamp = now()
    groups, _ = analyze(s, rows, config.threshold, config.weights, stamp, progress)
    run = Run(
        dataset=d,
        config=dict(
            **config.model_dump(),
            stamp=stamp,
            model=VERSION,
            seconds=round(perf_counter() - start, 3),
        ),
        snapshot=rows,
    )
    s.add(run)
    s.flush()
    clusters = [Cluster(run=run.id, info=g) for g in groups]
    s.add_all(clusters)
    s.flush()
    for c in clusters:
        s.add(
            Score(
                cluster=c.id,
                info={k: c.info[k] for k in ["parts", "score", "priority"]},
            )
        )
        s.add_all(
            [
                Member(cluster=c.id, code=m["id"], similarity=m["sim"])
                for m in c.info["members"]
            ]
        )
    if s.get(Dataset, d).sample:
        ev = (
            s.query(Evaluation)
            .join(Run)
            .filter(Run.config["threshold"].as_float() == config.threshold)
            .first()
        )
        s.add(
            Evaluation(
                run=run.id, result=ev.result if ev else evaluate(s, config.threshold)
            )
        )
    setting = s.get(Setting, 1)
    previous = active(s).config if setting else config.model_dump()
    s.merge(Setting(id=1, value=dict(run=run.id, previous=previous)))
    return run.id


def bootstrap():
    init()
    with lock, Session.begin() as s:
        if not s.get(Setting, 1):
            rows = [Report(**x).model_dump(mode="json") for x in generate()]
            rebuild(
                s, insert(s, rows, "Visakhapatnam · Synthetic", True), Config(), print
            )


def groups(s, run):
    return [c.info for c in s.query(Cluster).filter_by(run=run.id).order_by(Cluster.id)]


def find(s, id):
    c = s.query(Complaint).filter_by(dataset=active(s).dataset, code=id).first()
    if not c:
        raise HTTPException(404, "Complaint not found")
    return c


def update(s, c, x):
    if x["status"] != c.body["status"]:
        s.add(History(record=c.id, status=x["status"], at=now()))
    c.body = x


def rerun(s):
    return rebuild(s, active(s).dataset, Config(**active(s).config))


if __name__ == "__main__":
    bootstrap()
