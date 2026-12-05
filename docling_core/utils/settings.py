from pathlib import Path
from typing import Annotated

from pydantic import AliasChoices, Field
from pydantic_settings import BaseSettings, SettingsConfigDict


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
        Field(
            description=(
                "List of IP addresses and/or CIDR ranges that bypass SSRF protection. "
                "Defaults to empty, which preserves full SSRF protection."
            ),
            examples=[
                ["192.168.1.0/24", "10.0.0.5", "127.0.0.1"],
            ],
        ),
    ] = []
    trust_proxy_for_dns: Annotated[
        bool,
        Field(
            description=(
                "For URL sources fetched through a proxy (HTTP_PROXY / HTTPS_PROXY), skip the "
                "local hostname lookup of the SSRF check and leave name resolution to the proxy. "
                "Literal IP addresses are still checked. With this on, docling-core does not "
                "check the address a proxied hostname resolves to, for the first URL and for "
                "redirect targets: the proxy must enforce its own egress rules, such as "
                "blocking private and link-local ranges, and allowed_private_ips has no effect "
                "on proxied hostnames. Defaults to False, which keeps the local lookup for "
                "every URL."
            ),
        ),
    ] = False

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
