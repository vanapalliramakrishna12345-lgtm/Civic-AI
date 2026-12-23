from pathlib import Path
import os
from sqlalchemy import (
    Column as C,
    Integer,
    String,
    Float,
    JSON,
    ForeignKey,
    LargeBinary,
    create_engine,
    event,
)
from sqlalchemy.orm import declarative_base, sessionmaker

ROOT = Path(__file__).resolve().parents[3]
engine = create_engine(
    "sqlite:///" + os.getenv("CIVIC_DB", str(ROOT / "data/processed/civic.db")),
    connect_args={"timeout": 60},
)


@event.listens_for(engine, "connect")
def connect(db, _):
    db.execute("PRAGMA foreign_keys=ON")


Session = sessionmaker(engine, expire_on_commit=False)
Base = declarative_base()


def fk(name):
    return C(
        Integer,
        ForeignKey(name + ".id", ondelete="CASCADE"),
        index=True,
        nullable=False,
    )


def pk():
    return C(Integer, primary_key=True)


class Dataset(Base):
    __tablename__ = "datasets"
    id = pk()
    name = C(String)
    sample = C(Integer, default=0)


class Complaint(Base):
    __tablename__ = "complaints"
    id = pk()
    dataset = fk("datasets")
    code = C(String, index=True)
    body = C(JSON)


class History(Base):
    __tablename__ = "history"
    id = pk()
    record = fk("complaints")
    status = C(String)
    at = C(String)


class Vector(Base):
    __tablename__ = "embeddings"
    key = C(String, primary_key=True)
    model = C(String)
    data = C(LargeBinary)


class Run(Base):
    __tablename__ = "runs"
    id = pk()
    dataset = fk("datasets")
    config = C(JSON)
    snapshot = C(JSON)


class Cluster(Base):
    __tablename__ = "clusters"
    id = pk()
    run = fk("runs")
    info = C(JSON)


class Member(Base):
    __tablename__ = "members"
    id = pk()
    cluster = fk("clusters")
    code = C(String, index=True)
    similarity = C(Float)


class Score(Base):
    __tablename__ = "priority"
    id = pk()
    cluster = fk("clusters")
    info = C(JSON)


class Evaluation(Base):
    __tablename__ = "evaluation"
    id = pk()
    run = fk("runs")
    result = C(JSON)


class Setting(Base):
    __tablename__ = "settings"
    id = pk()
    value = C(JSON)


class Job(Base):
    __tablename__ = "jobs"
    id = pk()
    state = C(String)
    progress = C(Integer)


def init():
    (ROOT / "data/processed").mkdir(exist_ok=True, parents=True)
    Base.metadata.create_all(engine)
