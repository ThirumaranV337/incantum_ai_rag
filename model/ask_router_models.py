from pydantic import BaseModel, Field


class replay(BaseModel):
    request_id: str = Field(description="Unique request identifier")
    question: str = Field(description="The question asked by the client")
    retrieved_documents: list[str] = Field(description="List of retrieved document chunks")