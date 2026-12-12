"""Request/response models. The response schema is fixed by the evaluator: do not change it."""
from typing import Literal

from pydantic import BaseModel, Field, field_validator


class Message(BaseModel):
    role: str
    content: str = ""

    @field_validator("content", mode="before")
    @classmethod
    def _coerce_content(cls, v):
        if v is None:
            return ""
        if isinstance(v, list):  # OpenAI-style content parts
            return " ".join(str(p.get("text", "")) if isinstance(p, dict) else str(p) for p in v)
        return str(v)

    @field_validator("role", mode="before")
    @classmethod
    def _coerce_role(cls, v):
        return str(v or "").strip().lower()


class ChatRequest(BaseModel):
    messages: list[Message]


class Recommendation(BaseModel):
    name: str
    url: str
    test_type: str


class ChatResponse(BaseModel):
    reply: str
    recommendations: list[Recommendation] = Field(default_factory=list, max_length=10)
    end_of_conversation: bool = False


class Health(BaseModel):
    status: Literal["ok"] = "ok"
