from __future__ import annotations

from app.db.database import Base, engine

# Import models so metadata includes tables
from app.models import chat  # noqa: F401


def init_db() -> None:
    Base.metadata.create_all(bind=engine)
