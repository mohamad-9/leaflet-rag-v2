from __future__ import annotations

from pydantic import BaseModel


class MessageCreate(BaseModel):
    message: str


class MessageOut(BaseModel):
    id: int
    role: str
    content: str
    created_at: str


class ChatReply(BaseModel):
    session_id: str
    turn_count: int
    assistant_message: str
    note: str
