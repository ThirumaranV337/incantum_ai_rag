from pydantic import BaseModel, Field


class SourceChunk(BaseModel):
    """Sanitized metadata and excerpt for a single retrieved or indexed document chunk."""

    rank: int = Field(ge=1, description="1-based chunk rank or index")
    file_name: str = Field(description="Source document file name")
    file_type: str = Field(default="pdf", description="Source document type")
    title: str | None = Field(default=None, description="Document title metadata if available")
    page: int | None = Field(default=None, ge=1, description="1-based page number if available")
    total_pages: int | None = Field(default=None, ge=1, description="Total pages in the source document")
    section: str | None = Field(default=None, description="Section heading path from markdown headers")
    snippet: str = Field(default="", description="Preview excerpt of the chunk text")


class SourceDocumentSummary(BaseModel):
    """Aggregated metadata summary for an indexed source document."""

    file_name: str = Field(description="Source document file name")
    file_type: str = Field(default="pdf", description="Source document type")
    title: str | None = Field(default=None, description="Document title metadata if available")
    total_pages: int | None = Field(default=None, ge=1, description="Total pages in the source document")
    chunk_count: int = Field(ge=0, description="Number of indexed chunks for this document")
    pages_indexed: list[int] = Field(default_factory=list, description="Sorted 1-based page numbers indexed")


class SourcesListResponse(BaseModel):
    """Response schema for GET /sources/."""

    request_id: str = Field(description="Unique request identifier")
    collection: str = Field(description="Active Chroma collection name")
    total_sources: int = Field(ge=0, description="Number of distinct source documents")
    total_chunks: int = Field(ge=0, description="Total number of chunks across sources")
    sources: list[SourceDocumentSummary] = Field(default_factory=list, description="Indexed source documents")


class SourceDetailResponse(BaseModel):
    """Response schema for GET /sources/{file_name}."""

    request_id: str = Field(description="Unique request identifier")
    collection: str = Field(description="Active Chroma collection name")
    file_name: str = Field(description="Requested source file name")
    total_chunks: int = Field(ge=0, description="Total matching chunks")
    limit: int = Field(ge=1, description="Maximum chunks returned per page")
    offset: int = Field(ge=0, description="Pagination offset")
    chunks: list[SourceChunk] = Field(default_factory=list, description="Matching source chunks")
