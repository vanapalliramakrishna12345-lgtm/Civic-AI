from typing import Literal, Annotated
from datetime import datetime, timezone, timedelta
from pydantic import BaseModel, Field, ConfigDict, model_validator, field_validator
from ..ml.embedding import clean

Status = Literal[
    "Open", "Under Review", "Assigned", "In Progress", "Resolved", "Closed"
]
Text = Annotated[str, Field(min_length=1, max_length=2000)]


class Report(BaseModel):
    model_config = ConfigDict(str_strip_whitespace=True)
    complaint_id: Annotated[str, Field(pattern=r"^[A-Za-z0-9_-]{1,64}$")]
    title: Text
    description: Text
    category: Text
    area: Text
    location: Text
    latitude: float | None = Field(None, ge=-90, le=90)
    longitude: float | None = Field(None, ge=-180, le=180)
    submitted_at: datetime
    reported_urgency: Literal["Low", "Medium", "High", "Critical"]
    status: Status = "Open"
    source: Text = "Web"

    @field_validator("submitted_at")
    @classmethod
    def date(cls, v):
        if v.tzinfo:
            v = v.astimezone(timezone(timedelta(hours=5, minutes=30))).replace(
                tzinfo=None
            )
        return v.replace(microsecond=0)

    @model_validator(mode="after")
    def check(self):
        if (self.latitude is None) != (self.longitude is None):
            raise ValueError("Supply both coordinates or neither")
        if not clean(self.description):
            raise ValueError("Missing description")
        return self


class Config(BaseModel):
    threshold: float = Field(0.75, ge=0.3, le=0.95, multiple_of=0.01)
    weights: list[Annotated[int, Field(ge=0, le=100)]] = Field(
        default=[35, 30, 20, 15], min_length=4, max_length=4
    )

    @model_validator(mode="after")
    def check(self):
        if sum(self.weights) != 100:
            raise ValueError("Weights must total 100")
        return self


class Upload(BaseModel):
    name: Text
    rows: list[dict] = Field(min_length=1, max_length=3000)


class Pair(BaseModel):
    left: Text
    right: Text
    a: str = ""
    b: str = ""
    threshold: float = Field(0.75, ge=0.3, le=0.95)
