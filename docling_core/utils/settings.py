import json
from pathlib import Path
from typing import Annotated, Any

from pydantic import AliasChoices, Field, field_validator
from pydantic_settings import BaseSettings, NoDecode, SettingsConfigDict


def _parse_str_list(value: Any) -> Any:
    """Parse a list setting given as a string: a JSON array or comma-separated values.

    Non-string values are returned unchanged for the field validation.
    """
    if not isinstance(value, str):
        return value
    text = value.strip()
    if not text:
        return []
    if text.startswith("["):
        parsed = json.loads(text)
        if not isinstance(parsed, list):
            raise ValueError("expected a JSON array")
        return [str(item) for item in parsed]
    return [item.strip() for item in text.split(",") if item.strip()]


class CoreSettings(BaseSettings):
    # `populate_by_name` lets `CoreSettings(artifacts_path=...)` work. Without it, a
    # field with a `validation_alias` accepts only the alias names.
    model_config = SettingsConfigDict(env_prefix="DOCLINGCORE_", populate_by_name=True)

    allow_image_file_uri: Annotated[
        bool,
        Field(
            description=(
                "Allow reading local image files referenced by an ImageRef, "
                "either as file:// URIs or as plain filesystem paths."
            ),
        ),
    ] = False
    max_image_decoded_size: int = 20 * 1024 * 1024  # 20MB
    allow_media_file_uri: Annotated[
        bool,
        Field(
            description=(
                "Allow reading local media files referenced by a MediaRef, "
                "either as file:// URIs or as plain filesystem paths."
            ),
        ),
    ] = False
    allowed_private_ips: Annotated[
        list[str],
        NoDecode,
        Field(
            description=(
                "List of IP addresses and/or CIDR ranges that bypass SSRF protection. "
                "In the environment, give a JSON array or a comma-separated list. "
                "Defaults to empty, which preserves full SSRF protection."
            ),
            examples=[
                ["192.168.1.0/24", "10.0.0.5", "127.0.0.1"],
            ],
        ),
    ] = []
    allowed_private_hosts: Annotated[
        list[str],
        NoDecode,
        Field(
            description=(
                "List of hostnames, as `host` or `host:port`, whose private, loopback or "
                "link-local addresses bypass SSRF protection, e.g. a service name on a "
                "Docker Compose network or a Kubernetes Service. The URL hostname must "
                "match exactly (case-insensitive, trailing dot ignored, no wildcards); "
                "an entry with a port matches only that port, and a URL without a port "
                "uses the scheme default. IP literals are ignored here, use "
                "allowed_private_ips for them. Each redirect hop is checked on its own "
                "hostname, and connections stay pinned to the validated address. "
                "An entry trusts the DNS answers for that name: whoever controls them "
                "can point it to any private address. "
                "In the environment, give a JSON array or a comma-separated list. "
                "Defaults to empty, which preserves full SSRF protection."
            ),
            examples=[
                ["minio:9000", "my-service.my-namespace.svc.cluster.local"],
            ],
        ),
    ] = []

    @field_validator("allowed_private_ips", "allowed_private_hosts", mode="before")
    @classmethod
    def _split_str_list(cls, value: Any) -> Any:
        return _parse_str_list(value)

    max_table_cells: Annotated[
        int,
        Field(
            description=(
                "Maximum number of grid cells (num_rows * num_cols) a table may declare. "
                "The grid is materialized in memory on export, so this bounds the cost of untrusted tables."
            ),
        ),
    ] = 1_000_000

    max_total_table_cells: Annotated[
        int,
        Field(
            description=(
                "Maximum total number of grid cells summed across all tables in a single document. "
                "Bounds the cost of documents that contain many tables each just under the per-table limit."
            ),
        ),
    ] = 5_000_000

    # DocLang deserialize budgets (DoS protection for untrusted markup / .dclx)
    max_doclang_xml_bytes: int = 128 * 1024 * 1024  # 128 MiB
    max_doclang_xml_depth: int = 128
    max_doclang_xml_elements: int = 1_000_000

    artifacts_path: Annotated[
        Path | None,
        Field(
            description=(
                "Directory with artifacts that were downloaded before, such as the "
                "tokenizers of the chunkers. An artifact that is found there is "
                "loaded without network access. The environment variable "
                "DOCLING_ARTIFACTS_PATH of docling is also accepted, so that one "
                "directory can serve the docling models and the chunking."
            ),
            validation_alias=AliasChoices("DOCLINGCORE_ARTIFACTS_PATH", "DOCLING_ARTIFACTS_PATH"),
        ),
    ] = None


settings = CoreSettings()
