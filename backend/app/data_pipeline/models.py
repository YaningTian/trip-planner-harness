from __future__ import annotations

import hashlib
from typing import Any

from pydantic import BaseModel, Field


class KnowledgeRecord(BaseModel):
    """Portable, source-preserving record shared by every importer."""

    external_id: str
    source_dataset: str
    record_type: str
    city: str | None = None
    title: str
    content: str
    source_urls: list[str] = Field(default_factory=list)
    license: str
    rights_status: str = "verified"
    published_at: str | None = None
    verified_at: str | None = None
    expiry_at: str | None = None
    dataset_revision: str
    coordinates: dict[str, float] | None = None
    metadata: dict[str, Any] = Field(default_factory=dict)

    @property
    def content_hash(self) -> str:
        return hashlib.sha256(self.content.encode("utf-8")).hexdigest()
