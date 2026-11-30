from datetime import datetime
from typing import Any, Literal
from pydantic import BaseModel, ConfigDict, Field

SearchMode = Literal["hybrid", "vector", "keyword"]


class DocumentIngestTextRequest(BaseModel):
    title: str = Field(min_length=1, max_length=200)
    filename: str = Field(default="inline_note.md", max_length=255)
    content: str = Field(min_length=1)
    content_type: str = Field(default="text/markdown", max_length=80)
    chunk_size: int | None = Field(default=None, ge=100, le=5000)
    chunk_overlap: int | None = Field(default=None, ge=0, le=1000)
    metadata: dict[str, Any] = Field(default_factory=dict)


class ChunkOut(BaseModel):
    id: int
    document_id: int
    chunk_index: int
    content: str
    token_count: int
    metadata_json: dict[str, Any]
    model_config = ConfigDict(from_attributes=True)


class DocumentOut(BaseModel):
    id: int
    title: str
    filename: str
    content_type: str
    status: str
    metadata_json: dict[str, Any]
    created_at: datetime
    chunk_count: int = 0
    model_config = ConfigDict(from_attributes=True)


class DocumentListItemOut(BaseModel):
    id: int
    title: str
    filename: str
    content_type: str
    status: str
    metadata_json: dict[str, Any]
    chunk_count: int
    created_at: datetime


class CitationOut(BaseModel):
    document_id: int
    document_title: str
    filename: str
    chunk_id: int
    chunk_index: int
    page_number: int | None = None
    score: float
    snippet: str
    citation_label: str


class ToolCallTraceOut(BaseModel):
    tool_name: str
    arguments: dict[str, Any]
    output_summary: str
    latency_ms: int


class MessageOut(BaseModel):
    id: int
    conversation_id: int
    role: str
    content: str
    citations_json: list[dict[str, Any]]
    tool_calls_json: list[dict[str, Any]]
    latency_ms: int | None
    created_at: datetime
    model_config = ConfigDict(from_attributes=True)


class ConversationOut(BaseModel):
    id: int
    title: str
    created_at: datetime
    messages: list[MessageOut] = Field(default_factory=list)
    model_config = ConfigDict(from_attributes=True)


class SearchRequest(BaseModel):
    query: str = Field(min_length=1)
    top_k: int = Field(default=4, ge=1, le=20)
    document_filter: str | None = None
    mode: SearchMode = "hybrid"


class SearchResponse(BaseModel):
    query: str
    mode: SearchMode
    results: list[CitationOut]


class ChatRequest(BaseModel):
    query: str = Field(min_length=1)
    conversation_id: int | None = None
    top_k: int = Field(default=4, ge=1, le=15)
    document_filter: str | None = None
    search_mode: SearchMode = "hybrid"


class ChatResponse(BaseModel):
    conversation_id: int
    message_id: int
    answer: str
    citations: list[CitationOut]
    tool_calls: list[ToolCallTraceOut]
    latency_ms: int
