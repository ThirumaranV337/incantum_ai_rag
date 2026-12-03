from pydantic import BaseModel, Field


class replay(BaseModel):
    request_id: str = Field(description="Unique request identifier")
    status_code: int = Field(description="HTTP status code of the response")