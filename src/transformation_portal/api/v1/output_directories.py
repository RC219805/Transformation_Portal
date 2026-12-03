"""Request and response for allocation of an output directory."""

from uuid import UUID

from pydantic import BaseModel, ConfigDict, Field, field_validator

from transformation_portal.api.v1.envelopes import ApiEnvelope


class OutputDirectoryRequest(BaseModel):
    model_config = ConfigDict(extra="forbid", str_strip_whitespace=True)

    pipeline: str = Field(min_length=1, max_length=64)
    input_dir: str = Field(min_length=1, max_length=4096)
    request_id: str = Field(min_length=36, max_length=36)

    @field_validator("request_id", mode="before")
    @classmethod
    def canonical_request_id(cls, value: object) -> str:
        if isinstance(value, str) and len(value) == 36:
            request_id = UUID(value)
            if request_id.version == 4 and str(request_id) == value:
                return value
        raise ValueError("Output directory request ID must be a canonical random UUID")


class OutputDirectoryData(BaseModel):
    model_config = ConfigDict(extra="forbid")

    output_dir: str


OutputDirectoryEnvelope = ApiEnvelope[OutputDirectoryData]
