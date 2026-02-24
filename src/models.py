"""Data models for the webpage retrieval agent."""

from __future__ import annotations

from datetime import datetime
from enum import Enum

from pydantic import BaseModel, Field


class IndexEntry(BaseModel):
    """A single index in the knowledge registry."""

    id: str
    url: str
    description: str
    tags: list[str] = []
    last_fetched: datetime | None = None
    ttl_days: int = 30
    parent_id: str | None = None


class CacheEntry(BaseModel):
    """Cached compressed summary of a fetched page (Tier 1)."""

    index_id: str
    source_url: str
    summary: str
    fetched_at: datetime
    token_estimate: int


class Finding(BaseModel):
    """A single finding from an index lookup, stored in scratchpad."""

    source_id: str
    source_url: str
    content: str
    timestamp: datetime = Field(default_factory=datetime.now)


class ToolCall(BaseModel):
    """Represents an agent tool invocation."""

    tool: str
    args: dict
    result: str | None = None


class Message(BaseModel):
    """A conversation message."""

    role: str
    content: str


class AgentState(BaseModel):
    """Full agent state for a session."""

    messages: list[Message] = []
    findings: list[Finding] = []
    current_page_content: str | None = None
    current_index_id: str | None = None
