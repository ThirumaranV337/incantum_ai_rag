from pydantic import BaseModel, ConfigDict, Field

from model.sources_models import SourceChunk


class replay(BaseModel):
    model_config = ConfigDict(extra="allow")

    request_id: str = Field(description="Unique request identifier")
    status_code: int = Field(description="HTTP status code of the response")
    answer: str = Field(default="", description="Complete generated answer for idempotent replay")
    sources: list[SourceChunk] = Field(default_factory=list, description="Retrieved source chunks for idempotent replay")


class AgentReplay(replay):
    mode: str | None = Field(default=None, description="Execution mode ('rag' or 'agentic')")
    tools_used: list[str] | None = Field(default=None, description="Tools invoked during agentic execution")
    tokens_used: int | None = Field(default=None, description="Total tokens recorded for this question")
    model_calls: int | None = Field(default=None, description="Number of model calls executed")
    tool_calls: int | None = Field(default=None, description="Number of tool calls executed")


class SSESourcesEvent(BaseModel):
    request_id: str = Field(description="Unique request identifier")
    sources: list[SourceChunk] = Field(default_factory=list, description="Retrieved source chunks grounding the answer")


class SSETokenEvent(BaseModel):
    request_id: str = Field(description="Unique request identifier")
    content: str = Field(description="Incremental generated token chunk")


class SSEDoneEvent(BaseModel):
    request_id: str = Field(description="Unique request identifier")
    status_code: int = Field(default=200, description="HTTP status code of the completed stream")
    mode: str | None = Field(default=None, description="Execution mode ('rag' or 'agentic')")
    tools_used: list[str] | None = Field(default=None, description="Tools invoked during agentic execution")
    tokens_used: int | None = Field(default=None, description="Total tokens recorded for this question")
    model_calls: int | None = Field(default=None, description="Number of model calls executed")
    tool_calls: int | None = Field(default=None, description="Number of tool calls executed")


class SSEErrorEvent(BaseModel):
    request_id: str = Field(description="Unique request identifier")
    detail: str = Field(description="Error detail message")
    status_code: int = Field(default=500, description="HTTP status code representing the failure")
