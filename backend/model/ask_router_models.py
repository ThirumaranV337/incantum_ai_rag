from pydantic import BaseModel, Field


class replay(BaseModel):
    request_id: str = Field(description="Unique request identifier")
    status_code: int = Field(description="HTTP status code of the response")
    answer: str = Field(default="", description="Complete generated answer for idempotent replay")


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
