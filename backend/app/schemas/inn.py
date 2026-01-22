from __future__ import annotations

from typing import List, Optional
from pydantic import BaseModel


class INNBuildRequest(BaseModel):
    force_rebuild: bool = False


class INNQueryRequest(BaseModel):
    question: str


class INNCitation(BaseModel):
    chunk_id: str
    page: Optional[str] = None
    score: Optional[float] = None
    snippet: str


class INNQueryResponse(BaseModel):
    answer: str
    citations: List[INNCitation]
    note: str
