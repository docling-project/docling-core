# Docling Core

[![PyPI version](https://img.shields.io/pypi/v/docling-core)](https://pypi.org/project/docling-core/)
![Python](https://img.shields.io/badge/python-3.10%20%7C%20%203.11%20%7C%203.12%20%7C%203.13%20%7C%203.14%20%7C%203.15-blue)
[![uv](https://img.shields.io/endpoint?url=https://raw.githubusercontent.com/astral-sh/uv/main/assets/badge/v0.json)](https://github.com/astral-sh/uv)
[![Ruff](https://img.shields.io/endpoint?url=https://raw.githubusercontent.com/astral-sh/ruff/main/assets/badge/v2.json)](https://github.com/astral-sh/ruff)
[![Pydantic v2](https://img.shields.io/endpoint?url=https://raw.githubusercontent.com/pydantic/pydantic/main/docs/badge/v2.json)](https://pydantic.dev)
[![prek](https://img.shields.io/badge/prek-enabled-brightgreen)](https://pypi.org/project/prek/)
[![License MIT](https://img.shields.io/github/license/docling-project/docling-core)](https://opensource.org/licenses/MIT)

Docling Core is a library that defines core data types and transformations in [Docling](https://github.com/docling-project/docling).

## Installation

To use Docling Core, simply install `docling-core` from your package manager, e.g. pip:
```bash
pip install docling-core
```

### Development setup

To develop for Docling Core, you need Python 3.10 through 3.15 and the `uv` package. You can then install it from your local clone's root directory:
```bash
uv sync --all-extras
```

To run the pytest suite, execute:
```
uv run pytest -s test
```

## Main features

Docling Core provides the foundational DoclingDocument data model and API, as well as
additional APIs for tasks like serialization and chunking, which are key to developing
generative AI applications using Docling.

### DoclingDocument

Docling Core defines the DoclingDocument as a Pydantic model, allowing for advanced
data model control, customizability, and interoperability.

In addition to specifying the schema, it provides a handy API for building documents,
as well as for basic operations, e.g. exporting to various formats, like Markdown, HTML,
and others.

👉 More details:
- [Architecture docs](https://docling-project.github.io/docling/concepts/architecture/)
- [DoclingDocument docs](https://docling-project.github.io/docling/concepts/docling_document/)

### Serialization

Different users can have varying requirements when it comes to serialization.
To address this, the Serialization API introduces a design that allows easy extension,
while providing feature-rich built-in implementations (on which the respective
DoclingDocument helpers are actually based).

👉 More details:
- [Serialization docs](https://docling-project.github.io/docling/concepts/serialization/)
- [Serialization example](https://docling-project.github.io/docling/_generated/examples/serialization/)

### Chunking

Similarly to above, the Chunking API provides built-in chunking capabilities as well as
a design that enables easy extension, this way tackling customization requirements of
different use cases.

👉 More details:
- [Chunking docs](https://docling-project.github.io/docling/concepts/chunking/)
- [Hybrid chunking example](https://docling-project.github.io/docling/_generated/examples/hybrid_chunking/)
- [Advanced chunking and serialization](https://docling-project.github.io/docling/_generated/examples/advanced_chunking_and_serialization/)

### Profiling

The Profiling API enables extraction of comprehensive statistics from DoclingDocument objects,
both for individual documents and collections. It provides metrics on document structure
(pages, tables, pictures, text items) along with statistical distributions (deciles, histograms)
and visualization capabilities for analyzing document collections at scale.

👉 More details:
- [Document profiling example](./examples/document_profiling.py)
- [Collection statistics visualization](./examples/visualize_collection_stats.py)

## Configuration

Runtime settings are read from environment variables with the `DOCLINGCORE_` prefix,
or set in code via `docling_core.utils.settings.settings`.

### Local image files

Images in a DoclingDocument may reference a local file, either as a filesystem path or as
a `file://` URI. Since such documents may come from untrusted sources, docling-core does
not read these files by default, and raises a `ValueError` instead. This affects, for
example, documents saved with `ImageRefMode.REFERENCED` and loaded again.

For trusted documents, either enable it globally:

```bash
export DOCLINGCORE_ALLOW_IMAGE_FILE_URI=true
```

```python
from docling_core.utils.settings import settings

settings.allow_image_file_uri = True
```

or per document, reading its local images into memory at load time:

```python
from docling_core.types.doc import DoclingDocument

doc = DoclingDocument.load_from_json("doc.json", allow_local_images=True)
# or, for a document obtained otherwise:
doc.load_local_images(base_dir=...)
```

### Remote sources and private addresses (SSRF protection)

`resolve_source_to_stream` and `resolve_source_to_path` refuse URLs whose host resolves to
a private, loopback, link-local or otherwise non-public address, on the initial URL and on
every redirect hop. The connection is pinned to the address validated by the check, so a
later DNS answer cannot redirect it (DNS rebinding). A request sent through a proxy is the
exception: the proxy resolves the host itself, so only the check before the request applies.

To reach trusted internal services, allow them explicitly. Both settings accept a JSON array
or a comma-separated list in the environment:

```bash
# by address or CIDR range
export DOCLINGCORE_ALLOWED_PRIVATE_IPS="10.0.0.5,192.168.1.0/24,fd00::/8"
# by hostname, optionally limited to one port
export DOCLINGCORE_ALLOWED_PRIVATE_HOSTS="minio:9000,files.my-namespace.svc.cluster.local"
```

A `DOCLINGCORE_ALLOWED_PRIVATE_HOSTS` entry is `host` or `host:port`. The URL hostname must
match it exactly (case-insensitive, trailing dot ignored, no wildcards); with a port, it
matches only that port, and a URL without a port uses the default port of its scheme. A
match lets that host's private addresses through for that request; each redirect hop is
matched on its own hostname. IP literals, including shorthand forms such as `127.1`, are
skipped with a warning: they belong in `DOCLINGCORE_ALLOWED_PRIVATE_IPS`, where IPv6
addresses may be written with or without brackets.

> [!WARNING]
> A hostname entry trusts the DNS answers for that name: whoever controls them can point it
> to any private address. Use names served by a resolver you trust, such as the Docker or
> Kubernetes DNS, and prefer `host:port` entries.

The checks are also available as `docling_core.utils.file.is_safe_url(url)`, and
`docling_core.utils.file.create_safe_session()` returns a `requests.Session` that pins
connections and checks redirects. The session does not check the initial URL: call
`is_safe_url` on it first, and note that the pinning does not apply to proxied requests.

## Contributing

Please read [Contributing to Docling Core](./CONTRIBUTING.md) for details.

## References

If you use Docling Core in your projects, please consider citing the following:

```bib
@techreport{Docling,
  author = "Deep Search Team",
  month = 8,
  title = "Docling Technical Report",
  url = "https://arxiv.org/abs/2408.09869",
  eprint = "2408.09869",
  doi = "10.48550/arXiv.2408.09869",
  version = "1.0.0",
  year = 2024
}
```

## License

The Docling Core codebase is under MIT license.
For individual model usage, please refer to the model licenses found in the original packages.
