from typing import Literal
from pydantic import BaseModel, Field, field_validator

# Blueprint & rulebook for the structured JSON the AI must return for each ticket.
class TicketExtraction(BaseModel):
    # `Literal` restricts these fields to ONLY the exact allowed values below (anything else fails validation).
    category: Literal["billing", "bug", "access", "feature_request", "other"]
    severity: Literal["low", "medium", "high", "critical"]

    # `...` means this field is required; it must be a string between 5 and 160 characters long.
    summary: str = Field(..., min_length=5, max_length=160)

    # Defaults to False if not set; set to True when the ticket is unclear and needs a human to review it.
    needs_human_review: bool = False

    # Custom rule that Pydantic runs automatically on the `summary` field during validation.
    @field_validator("summary")
    @classmethod
    def clean_summary (cls, value: str) -> str:
        # Collapse line breaks and repeated spaces into single spaces.
        cleaned = " ".join(value.split())
        # Reject meaningless placeholder text (raises ValidationError, which triggers a retry in extractor.py).
        if cleaned.lower() in {"n/a", "none", "unknown"}:
            raise ValueError("Summary must describe the issue")
        return cleaned