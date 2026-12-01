from pydantic import BaseModel, Field


class HealthResponse(BaseModel):
    status: str = Field(description="Service health status")
    request_id: str = Field(description="Unique request identifier")
    vectorstore_ready: bool = Field(description="Whether Chroma vectorstore is initialized")
    collection: str = Field(description="Active Chroma collection name")
    vector_count: int = Field(description="Number of stored vectors in the collection")
