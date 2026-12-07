from pydantic import BaseModel, Field

from model.sources_models import SourceChunk


class replay(BaseModel):
    request_id: str = Field(description="Unique request identifier")
    status_code: int = Field(description="HTTP status code of the response")
    answer: str = Field(default="", description="Complete generated answer for idempotent replay")
    sources: list[SourceChunk] = Field(default_factory=list, description="Retrieved source chunks for idempotent replay")


class SSESourcesEvent(BaseModel):
    request_id: str = Field(description="Unique request identifier")
    sources: list[SourceChunk] = Field(default_factory=list, description="Retrieved source chunks grounding the answer")


class SSETokenEvent(BaseModel):
    request_id: str = Field(description="Unique request identifier")
    content: str = Field(description="Incremental generated token chunk")


class SSEDoneEvent(BaseModel):
    request_id: str = Field(description="Unique request identifier")
    status_code: int = Field(default=200, description="HTTP status code of the completed stream")


class SSEErrorEvent(BaseModel):
    request_id: str = Field(description="Unique request identifier")
    detail: str = Field(description="Error detail message")
    status_code: int = Field(default=500, description="HTTP status code representing the failure")
