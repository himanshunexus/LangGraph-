from pydantic import BaseModel, Field


class MemoryItem(BaseModel):
    text: str = Field(description="One concise, atomic fact about the user.")
    is_new: bool = Field(
        description="True only when this fact is not already in stored memory."
    )


class MemoryDecision(BaseModel):
    should_write: bool = Field(
        description="Whether this conversation contains useful long-term memory."
    )
    memories: list[MemoryItem] = Field(
        description="Atomic facts extracted from the latest conversation."
    )
