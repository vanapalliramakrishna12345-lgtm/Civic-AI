import logging
from collections import Counter
from contextlib import asynccontextmanager
import numpy as np
from fastapi import FastAPI, BackgroundTasks, Query
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse
from ..services.runs import (
    active,
    bootstrap,
    current,
    groups,
    find,
    update,
    lock,
    rerun,
    insert,
    rebuild,
)
from ..database.store import Session, Dataset, Evaluation, Complaint, History
from ..schemas.input import Config, Report
from ..ml.engine import analyze, now
from ..ml.evaluation import evaluate
from ..services.sample import generate
from fastapi import HTTPException, Body
from ..services.sample import areas, categories
from ..schemas.input import Status, Upload, Pair
from ..database.store import Job
from ..ml.engine import constraints, priority, process, embed
from ..ml.embedding import clean, MODEL


@asynccontextmanager
async def lifespan(app):
    bootstrap()
    with Session.begin() as s:
        s.query(Job).filter_by(state="Queued").update({"state": "Failed"})
    yield


app = FastAPI(title="CivicSense AI", lifespan=lifespan)
app.add_middleware(
    CORSMiddleware,
    allow_origins=["http://localhost:5173", "http://127.0.0.1:5173"],
    allow_methods=["*"],
    allow_headers=["Content-Type"],
)


@app.exception_handler(Exception)
async def failure(request, exc):
    logging.exception("Processing failed")
    return JSONResponse(
        {"detail": "Processing failed. Check server log and local model files."}, 500
    )


@app.get("/health")
def health():
    return dict(ok=True, model=(MODEL / "model.safetensors").exists())


@app.get("/state")
def state():
    with Session() as s:
        run = active(s)
        return dict(
            rows=run.snapshot,
            groups=groups(s, run),
            config=run.config,
            previous=current(s)["previous"],
            dataset=run.dataset,
            run=run.id,
            datasets=[
                dict(id=d.id, name=d.name, sample=d.sample) for d in s.query(Dataset)
            ],
            areas=areas,
            categories=categories,
        )


@app.get("/dashboard")
@app.get("/geographic")
@app.get("/temporal")
def stats():
    a = state()
    r = a["rows"]
    g = a["groups"]
    return dict(
        reports=len(r),
        incidents=len(g),
        duplicates=len(r) - len(g),
        areas=Counter(x["area"] for x in r),
        daily=Counter(x["submitted_at"][:10] for x in r),
        priority=Counter(x["priority"] for x in g),
    )


@app.get("/complaints")
def listing(offset: int = Query(0, ge=0), limit: int = Query(50, ge=1, le=3000)):
    with Session() as s:
        return active(s).snapshot[offset : offset + limit]


@app.get("/clusters/{id}")
def cluster(id: str):
    with Session() as s:
        for g in groups(s, active(s)):
            if g["id"] == id:
                return g
        raise HTTPException(404, "Unknown cluster")


@app.get("/clusters/{id}/members")
def members(id: str):
    return cluster(id)["members"]


@app.get("/complaints/{id}")
def detail(id: str):
    with Session() as s:
        c = find(s, id)
        return dict(
            **c.body,
            history=[
                dict(at=h.at, status=h.status)
                for h in s.query(History).filter_by(record=c.id).order_by(History.id)
            ],
            **matches(s, c.body),
        )


def matches(s, x):
    run = active(s)
    rows = [r for r in run.snapshot if r["complaint_id"] != x["complaint_id"]]
    v = embed(s, list(map(process, [x] + rows)))
    scores = (v[1:] @ v[0]).clip(-1, 1)
    top = scores.argsort()[::-1][:10]
    ok, geo, gap = constraints([x] + [rows[i] for i in top])
    return dict(
        processed=process(x),
        dimensions=len(v[0]),
        vector=v[0, :8].tolist(),
        matches=[
            dict(
                id=rows[i]["complaint_id"],
                sim=float(scores[i]),
                meters=None if np.isnan(geo[0, j]) else round(float(geo[0, j])),
                days=round(float(gap[0, j]), 3),
                compatible=bool(ok[0, j]),
            )
            for j, i in enumerate(top, 1)
        ],
    )


@app.post("/matches")
def preview_report(x: Report):
    with lock, Session() as s:
        return matches(s, x.model_dump(mode="json"))


@app.post("/complaints")
def create(x: Report):
    with lock, Session.begin() as s:
        d = active(s).dataset
        if s.query(Complaint).filter_by(dataset=d, code=x.complaint_id).first():
            raise HTTPException(409, "Duplicate ID")
        c = Complaint(dataset=d, code=x.complaint_id, body=x.model_dump(mode="json"))
        s.add(c)
        s.flush()
        s.add(History(record=c.id, status=x.status, at=now()))
        return rerun(s)


@app.put("/complaints/{id}")
def edit(id: str, x: Report):
    with lock, Session.begin() as s:
        if id != x.complaint_id:
            raise HTTPException(422, "ID must stay unchanged")
        update(s, find(s, id), x.model_dump(mode="json"))
        return rerun(s)


@app.delete("/complaints/{id}")
def remove(id: str):
    with lock, Session.begin() as s:
        s.delete(find(s, id))
        return rerun(s)


@app.post("/status/{run}/{id}")
def change(run: int, id: str, status: Status):
    with lock, Session.begin() as s:
        if active(s).id != run:
            raise HTTPException(409, "Refresh stale run")
        for m in members(id):
            c = find(s, m["id"])
            update(s, c, dict(c.body, status=status))
        return rerun(s)


@app.post("/compare")
def compare(x: Pair):
    with lock, Session.begin() as s:
        v = embed(s, [clean(x.left), clean(x.right)])
        sim = float(np.clip(v[0] @ v[1], -1, 1))
        geo = x.a == x.b if x.a and x.b else None
        return dict(
            sim=sim, compatible=geo, potential=sim >= x.threshold and geo != False
        )


@app.post("/priority")
def calculate(rows: list[Report], config: Config):
    if not rows:
        raise HTTPException(422, "Empty")
    return priority([r.model_dump(mode="json") for r in rows], config.weights, now())


@app.get("/evaluation")
def evaluation():
    with Session() as s:
        ev = s.query(Evaluation).filter_by(run=active(s).id).first()
        return ev.result if ev else None


@app.post("/preview")
def preview(config: Config):
    with Session() as s:
        run = active(s)
        g, _ = analyze(
            s, run.snapshot, config.threshold, config.weights, run.config["stamp"]
        )
        return dict(
            groups=[[m["id"] for m in x["members"]] for x in g],
            metrics=evaluate(s, config.threshold, False)
            if s.get(Dataset, run.dataset).sample
            else None,
        )


@app.get("/settings")
def settings():
    with Session() as s:
        return active(s).config


@app.post("/settings")
def apply(config: Config):
    with lock, Session.begin() as s:
        return rebuild(s, active(s).dataset, config)


@app.post("/datasets/{id}/activate")
def activate(id: int):
    with lock, Session.begin() as s:
        if not s.get(Dataset, id):
            raise HTTPException(404, "Unknown dataset")
        return rebuild(s, id, Config(**active(s).config))


@app.post("/restore")
def restore():
    with lock, Session.begin() as s:
        rows = [Report(**x).model_dump(mode="json") for x in generate()]
        return rebuild(s, insert(s, rows, "Restored sample " + now(), True), Config())


@app.post("/validate")
def validate(data: Upload):
    seen = set()
    errors = []
    rows = []
    for i, x in enumerate(data.rows, 2):
        try:
            r = Report(
                **{
                    k: None if k in ("latitude", "longitude") and v == "" else v
                    for k, v in x.items()
                }
            )
            if r.complaint_id in seen:
                raise ValueError("Duplicate ID")
            seen.add(r.complaint_id)
            rows.append(r.model_dump(mode="json"))
        except ValueError as e:
            errors.append(f"Row {i} - {e}")
    return dict(errors=errors, rows=rows)


live = {}


def process_job(id, name, rows):
    def progress(stage, p):
        live[id] = dict(state=stage, progress=p)

    try:
        with lock, Session.begin() as s:
            progress("Importing", 5)
            rebuild(s, insert(s, rows, name), Config(), progress)
        progress("Ready", 100)
    except Exception:
        logging.exception("Import failed")
        progress("Failed", 0)
    with Session.begin() as s:
        s.merge(Job(id=id, **live[id]))
    live.pop(id, None)


@app.post("/upload")
def upload(data: Upload, tasks: BackgroundTasks):
    result = validate(data)
    if result["errors"]:
        raise HTTPException(422, result["errors"])
    with Session.begin() as s:
        j = Job(state="Queued", progress=0)
        s.add(j)
        s.flush()
        tasks.add_task(process_job, j.id, data.name, result["rows"])
        return j.id


@app.get("/jobs/{id}")
def job(id: int):
    with Session() as s:
        status = live.get(id) or s.get(Job, id)
        if status is None:
            raise HTTPException(404, "Unknown job")
        return status


from ..services.reports import export
from typing import Literal


@app.post("/report/{fmt}")
def report(fmt: Literal["pdf", "csv"], body: dict):
    with lock:
        a = state()
        if a["run"] != body.get("run"):
            raise HTTPException(409, "Refresh stale report")
        return export(fmt, a, body.get("filter", {}), evaluation())


@app.post("/upload-csv")
def upload_csv(
    tasks: BackgroundTasks,
    content: str = Body(media_type="text/csv"),
    name: str = "Imported CSV",
):
    """Import UTF-8 CSV with canonical headers. The UI also supports remapping."""
    import csv, io

    try:
        data = Upload(
            name=name,
            rows=list(
                csv.DictReader(io.StringIO(content.lstrip("\ufeff")), strict=True)
            ),
        )
    except (csv.Error, ValueError) as exc:
        raise HTTPException(422, str(exc)) from exc
    return upload(data, tasks)


@app.post("/embeddings")
def encode(texts: list[str] = Body(min_length=1, max_length=128)):
    """Normalize and cache a batch of complaint texts."""
    texts = [clean(t) for t in texts]
    if not all(texts):
        raise HTTPException(422, "Empty text")
    with lock, Session.begin() as s:
        return embed(s, texts).tolist()


@app.post("/process")
def process_dataset():
    """Build a fresh clustering run with current settings and refresh recency."""
    with lock, Session.begin() as s:
        return rerun(s)
