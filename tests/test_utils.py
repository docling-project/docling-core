"""Test the pydantic models in package utils."""

import json
import socket
from io import BytesIO
from pathlib import Path

import pytest
from pydantic import AnyHttpUrl, Field
from requests import Response, Session

from docling_core.types.doc import DocItemLabel, DoclingDocument, TableData
from docling_core.types.doc.document import GroupLabel, RichTableCell
from docling_core.utils.alias import AliasModel
from docling_core.utils.file import (
    _MAX_REDIRECTS,
    _sanitize_filename,
    is_safe_url,
    resolve_remote_filename,
    resolve_source_to_path,
    resolve_source_to_stream,
)

from .test_data_gen_flag import GEN_TEST_DATA


def _closeable_response(status_code=200, content=b"", headers=None) -> Response:
    """Build a Response with a real, closeable ``raw`` like a streamed response.

    ``resolve_source_to_stream`` closes the response (via ``with``) to release the
    streamed connection, which a bare ``Response()`` (``raw is None``) cannot do.
    """
    r = Response()
    r.status_code = status_code
    r._content = content
    r._content_consumed = True
    r.raw = BytesIO(content)
    if headers:
        r.headers.update(headers)
    return r


def build_single_cell_rich_table_doc(text: str) -> DoclingDocument:
    """Build a doc with a single-cell table whose cell is a RichTableCell ref to a text group."""
    doc = DoclingDocument(name="single_cell_rich_table")
    table = doc.add_table(data=TableData(num_rows=1, num_cols=1))
    wrapper = doc.add_group(parent=table, label=GroupLabel.UNSPECIFIED)
    doc.add_text(parent=wrapper, label=DocItemLabel.TEXT, text=text)
    doc.add_table_cell(
        table_item=table,
        cell=RichTableCell(
            start_row_offset_idx=0,
            end_row_offset_idx=1,
            start_col_offset_idx=0,
            end_col_offset_idx=1,
            ref=wrapper.get_ref(),
            text="",
        ),
    )
    return doc


def assert_or_generate_ground_truth(
    result_text: str,
    exp_path: Path,
    error_msg: str = "Serialized text should match expected output",
    is_json: bool = False,
) -> None:
    """Helper function to either generate ground truth or assert against it.

    This function supports the GEN_TEST_DATA pattern for test maintenance:
    - When GEN_TEST_DATA=1, it writes the result to the ground truth file
    - Otherwise, it reads the ground truth file and asserts equality

    Args:
        result_text: The serialized result text to compare or save
        exp_path: Path to the expected/ground truth file
        error_msg: Error message to display if assertion fails
        is_json: If True, compare as JSON objects instead of raw strings
    """
    if GEN_TEST_DATA:
        with open(exp_path, "w", encoding="utf-8") as f:
            f.write(result_text)
    else:
        with open(exp_path, encoding="utf-8") as f:
            if is_json:
                expected = json.load(f)
                actual = json.loads(result_text)
                assert actual == expected, error_msg
            else:
                expected = f.read()
                assert result_text == expected, error_msg


def assert_or_generate_json_ground_truth(
    result_data: dict | list,
    exp_path: Path | str,
    error_msg: str = "JSON data should match expected output",
) -> None:
    """Helper function to either generate JSON ground truth or assert against it.

    This is a convenience wrapper for JSON data that handles serialization with
    proper formatting (indent=4, trailing newline).

    Args:
        result_data: The data structure (dict or list) to compare or save
        exp_path: Path to the expected/ground truth JSON file
        error_msg: Error message to display if assertion fails
    """
    exp_path = Path(exp_path) if isinstance(exp_path, str) else exp_path

    if GEN_TEST_DATA:
        with open(exp_path, "w", encoding="utf-8") as f:
            json.dump(result_data, f, indent=4)
            f.write("\n")
    else:
        with open(exp_path, encoding="utf-8") as f:
            expected = json.load(f)
        assert result_data == expected, error_msg


def test_alias_model() -> None:
    """Test the functionality of AliasModel."""

    class AliasModelChild(AliasModel):
        foo: str = Field(alias="boo")

    data = {"foo": "lorem ipsum"}
    data_alias = {"boo": "lorem ipsum"}

    # data validated from dict, JSON, and constructor can use field names or aliases

    AliasModelChild.model_validate(data_alias)
    AliasModelChild.model_validate(data)

    AliasModelChild.model_validate_json(json.dumps(data_alias))
    AliasModelChild.model_validate_json(json.dumps(data))

    AliasModelChild(boo="lorem ipsum")  # type: ignore[call-arg]
    AliasModelChild(foo="lorem ipsum")

    # children classes will also inherite the populate_by_name

    class AliasModelGrandChild(AliasModelChild):
        var: int

    AliasModelGrandChild(boo="lorem ipsum", var=3)  # type: ignore[call-arg]
    AliasModelGrandChild(foo="lorem ipsum", var=3)

    # serialized data will always use aliases

    obj = AliasModelChild.model_validate(data_alias)
    assert obj.model_dump() == data_alias
    assert obj.model_dump() != data

    assert obj.model_dump_json() == json.dumps(data_alias, separators=(",", ":"))
    assert obj.model_dump_json() != json.dumps(data, separators=(",", ":"))


def test_resolve_source_to_path_url_wout_path(monkeypatch):
    expected_str = "foo"
    expected_bytes = bytes(expected_str, "utf-8")

    monkeypatch.setattr("docling_core.utils.file.is_safe_url", lambda url: True)
    monkeypatch.setattr(Session, "get", lambda *args, **kwargs: _closeable_response(content=expected_bytes))

    path = resolve_source_to_path("https://pypi.org")
    with open(path, encoding="utf-8") as f:
        text = f.read()
    assert text == expected_str


def test_resolve_source_to_stream_url_wout_path(monkeypatch):
    expected_str = "foo"
    expected_bytes = bytes(expected_str, "utf-8")

    monkeypatch.setattr("docling_core.utils.file.is_safe_url", lambda url: True)
    monkeypatch.setattr(Session, "get", lambda *args, **kwargs: _closeable_response(content=expected_bytes))

    doc_stream = resolve_source_to_stream("https://pypi.org")
    assert doc_stream.name == "file"

    text = doc_stream.stream.read().decode("utf8")
    assert text == expected_str


def test_sanitize_filename_paths():
    """Test filename sanitization for path-like inputs."""
    assert _sanitize_filename("../../etc/config.txt") == "config.txt"

    assert _sanitize_filename("/etc/config.txt") == "config.txt"

    assert _sanitize_filename("..\\..\\windows\\system32\\config") == "config"
    assert _sanitize_filename("C:\\Windows\\System32\\config") == "config"

    assert _sanitize_filename("../../../etc\\config.txt") == "config.txt"

    assert _sanitize_filename("document.pdf") == "document.pdf"
    assert _sanitize_filename("my-file_123.txt") == "my-file_123.txt"

    assert _sanitize_filename("") is None
    assert _sanitize_filename(".") is None
    assert _sanitize_filename("..") is None


def _make_getaddrinfo(mapping: dict):
    """Return a getaddrinfo stub that resolves hostnames from a fixed mapping.

    Each mapping value is a list of (family, address) tuples. Raises
    socket.gaierror for hosts not in the mapping.
    """

    def _getaddrinfo(host, port, family=0, type=0, proto=0, flags=0):
        if host not in mapping:
            raise socket.gaierror(f"Name or service not known: {host}")
        return [(fam, socket.SOCK_STREAM, 0, "", (addr, port or 0)) for fam, addr in mapping[host]]

    return _getaddrinfo


def test_is_safe_url_rejects_private_networks(monkeypatch):
    """Test URL filtering for non-public network ranges."""
    monkeypatch.setattr(
        socket,
        "getaddrinfo",
        _make_getaddrinfo(
            {
                "example.com": [(socket.AF_INET, "93.184.216.34")],
                "github.com": [(socket.AF_INET, "140.82.121.4")],
                "localhost": [(socket.AF_INET, "127.0.0.1")],
            }
        ),
    )

    assert not is_safe_url("http://10.0.0.1/file")
    assert not is_safe_url("http://172.16.0.1/file")
    assert not is_safe_url("http://192.168.1.1/file")

    assert not is_safe_url("http://127.0.0.1/file")
    assert not is_safe_url("http://localhost/file")

    assert not is_safe_url("http://169.254.169.254/latest/meta-data/")

    assert not is_safe_url("http://[::1]/file")
    assert not is_safe_url("http://[fe80::1]/file")

    assert is_safe_url("http://8.8.8.8/file")
    assert is_safe_url("https://example.com/file")
    assert is_safe_url("https://github.com/github/file")


def test_is_safe_url_rejects_dual_stack_with_private_ipv6(monkeypatch):
    """A host with a public A record but a private AAAA record must be rejected."""
    monkeypatch.setattr(
        socket,
        "getaddrinfo",
        _make_getaddrinfo(
            {
                # Public IPv4, loopback IPv6 — the AAAA record is private.
                "dual.example": [
                    (socket.AF_INET6, "::1"),
                    (socket.AF_INET, "1.1.1.1"),
                ],
                # Public IPv4, IPv4-mapped loopback AAAA record.
                "mapped.example": [
                    (socket.AF_INET, "1.1.1.1"),
                    (socket.AF_INET6, "::ffff:127.0.0.1"),
                ],
            }
        ),
    )

    assert not is_safe_url("http://dual.example/file")
    assert not is_safe_url("http://mapped.example/file")


def test_is_safe_url_accepts_ipv6_only_host(monkeypatch):
    """A host with only a public AAAA record must be accepted."""
    monkeypatch.setattr(
        socket,
        "getaddrinfo",
        _make_getaddrinfo(
            {
                "ipv6only.example": [(socket.AF_INET6, "2606:4700:4700::1111")],
            }
        ),
    )

    assert is_safe_url("https://ipv6only.example/file")


def test_is_safe_url_rejects_ipv4_mapped_loopback_literal():
    """A literal IPv4-mapped loopback address in the URL must be rejected."""
    assert not is_safe_url("http://[::ffff:127.0.0.1]/file")
    assert not is_safe_url("http://[::ffff:10.0.0.1]/file")


def test_is_safe_url_allowlist_applies_to_ipv6_mapped_address(monkeypatch):
    """An allowlisted IPv4 address reached via an IPv4-mapped AAAA record is permitted."""
    from docling_core.utils.settings import settings

    monkeypatch.setattr(settings, "allowed_private_ips", ["10.0.0.1"])
    monkeypatch.setattr(
        socket,
        "getaddrinfo",
        _make_getaddrinfo(
            {
                "internal.example": [(socket.AF_INET6, "::ffff:10.0.0.1")],
            }
        ),
    )

    assert is_safe_url("http://internal.example/file")


def test_ip_in_allowlist():
    import ipaddress

    from docling_core.utils.file import _ip_in_allowlist

    assert _ip_in_allowlist(ipaddress.ip_address("127.0.0.1"), ["127.0.0.1"])
    assert not _ip_in_allowlist(ipaddress.ip_address("127.0.0.1"), ["127.0.0.2"])

    assert _ip_in_allowlist(ipaddress.ip_address("10.20.30.40"), ["10.0.0.0/8"])
    assert not _ip_in_allowlist(ipaddress.ip_address("10.21.0.1"), ["10.20.0.0/16"])

    assert _ip_in_allowlist(ipaddress.ip_address("192.168.1.100"), ["192.168.1.0/24"])
    assert _ip_in_allowlist(ipaddress.ip_address("192.168.1.100"), ["192.168.1.5/24"])

    assert _ip_in_allowlist(ipaddress.ip_address("127.0.0.1"), ["garbage", "127.0.0.1"])
    assert not _ip_in_allowlist(ipaddress.ip_address("127.0.0.1"), ["garbage", "300.300.300.300"])


def test_allowed_private_ips(monkeypatch):
    import pytest

    from docling_core.utils.file import resolve_source_to_stream
    from docling_core.utils.settings import settings

    monkeypatch.setattr(Session, "get", lambda *args, **kwargs: _closeable_response(content=b"ok"))

    monkeypatch.setattr(settings, "allowed_private_ips", [])
    with pytest.raises(ValueError, match="URL is not allowed"):
        resolve_source_to_stream("http://10.0.0.1/file")

    monkeypatch.setattr(settings, "allowed_private_ips", [""])
    with pytest.raises(ValueError, match="URL is not allowed"):
        resolve_source_to_stream("http://10.0.0.1/file")

    monkeypatch.setattr(settings, "allowed_private_ips", ["127.0.0.1"])
    assert resolve_source_to_stream("http://127.0.0.1/file").stream.read() == b"ok"

    monkeypatch.setattr(settings, "allowed_private_ips", ["192.168.1.0/24"])
    assert resolve_source_to_stream("http://192.168.1.42/doc").stream.read() == b"ok"
    with pytest.raises(ValueError, match="URL is not allowed"):
        resolve_source_to_stream("http://192.168.2.1/doc")


def test_resolve_remote_filename_sanitizes_content_disposition(monkeypatch):
    """Test filename normalization from Content-Disposition."""

    def get_response(*args, **kwargs):
        return _closeable_response(
            content=b"test content",
            headers={"Content-Disposition": 'attachment; filename="../../etc/config.txt"'},
        )

    monkeypatch.setattr("docling_core.utils.file.is_safe_url", lambda url: True)
    monkeypatch.setattr("requests.Session.get", get_response)

    doc_stream = resolve_source_to_stream("https://example.com/file")
    assert doc_stream.name == "config.txt"


def test_resolve_source_rejects_non_public_urls(monkeypatch):
    """Test that non-public URLs are rejected."""
    with pytest.raises(ValueError, match="URL is not allowed"):
        resolve_source_to_stream("http://127.0.0.1/file")

    with pytest.raises(ValueError, match="URL is not allowed"):
        resolve_source_to_stream("http://10.0.0.1/file")

    with pytest.raises(ValueError, match="URL is not allowed"):
        resolve_source_to_stream("http://192.168.1.1/file")

    with pytest.raises(ValueError, match="URL is not allowed"):
        resolve_source_to_stream("http://169.254.169.254/latest/meta-data/")


def test_resolve_source_rejects_unsupported_scheme():
    """Test that unsupported URL schemes are rejected before file fallback."""
    with pytest.raises(ValueError, match="Unsupported URL scheme"):
        resolve_source_to_stream("ftp://some-server/file.pdf")


def test_resolve_source_to_path_sanitizes_filename(monkeypatch, tmp_path):
    """Test that saved filenames stay within the target directory."""

    def get_response(*args, **kwargs):
        return _closeable_response(
            content=b"test content",
            headers={"Content-Disposition": 'attachment; filename="../../../../tmp/output.txt"'},
        )

    monkeypatch.setattr("docling_core.utils.file.is_safe_url", lambda url: True)
    monkeypatch.setattr("requests.Session.get", get_response)

    cache_dir = tmp_path / "cache"
    cache_dir.mkdir()

    result_path = resolve_source_to_path("https://example.com/file", workdir=cache_dir)

    assert result_path.parent == cache_dir
    assert result_path.name == "output.txt"
    assert result_path.exists()

    assert not (tmp_path.parent.parent.parent / "tmp" / "output.txt").exists()


def test_redirect_limit_enforced(monkeypatch):
    """Test that redirect limits are configured on the session."""
    session_created = []

    original_init = Session.__init__

    def track_session_init(self, *args, **kwargs):
        original_init(self, *args, **kwargs)
        session_created.append(self)

    monkeypatch.setattr(Session, "__init__", track_session_init)
    monkeypatch.setattr("docling_core.utils.file.is_safe_url", lambda url: True)
    monkeypatch.setattr(Session, "get", lambda *args, **kwargs: _closeable_response(content=b"test"))

    try:
        resolve_source_to_stream("https://example.com/file")
    except Exception:
        pass

    assert len(session_created) > 0
    session = session_created[0]
    assert session.max_redirects == _MAX_REDIRECTS


def test_redirect_to_non_public_ip_rejected(monkeypatch):
    """Test that redirects to non-public addresses are rejected."""

    def mock_get_with_redirect(self, *args, **kwargs):
        r = Response()
        r.status_code = 302
        r.headers["location"] = "http://192.168.1.1/private-file"
        r.url = args[0] if args else kwargs.get("url", "http://example.com")

        if hasattr(self, "hooks") and "response" in self.hooks:
            for hook in self.hooks["response"]:
                hook(r)

        return r

    monkeypatch.setattr("docling_core.utils.file.is_safe_url", lambda url: url != "http://192.168.1.1/private-file")
    monkeypatch.setattr(Session, "get", mock_get_with_redirect)

    with pytest.raises(ValueError, match="Redirect target is not allowed"):
        resolve_source_to_stream("https://example.com/redirect")


def test_resolve_source_rejects_large_content_length(monkeypatch):
    def mock_get(self, *args, **kwargs):
        return _closeable_response(content=b"ignored", headers={"Content-Length": "10"})

    monkeypatch.setattr("docling_core.utils.file.is_safe_url", lambda url: True)
    monkeypatch.setattr(Session, "get", mock_get)

    with pytest.raises(ValueError, match="maximum allowed size"):
        resolve_source_to_stream("https://example.com/file", max_file_size=5)


def test_resolve_source_stops_when_stream_exceeds_limit(monkeypatch):
    def mock_get(self, *args, **kwargs):
        r = _closeable_response(headers={"Content-Length": "4"})

        def iter_content(chunk_size=1):
            yield b"abcd"
            yield b"ef"

        r.iter_content = iter_content
        return r

    monkeypatch.setattr("docling_core.utils.file.is_safe_url", lambda url: True)
    monkeypatch.setattr(Session, "get", mock_get)

    with pytest.raises(ValueError, match="maximum allowed size"):
        resolve_source_to_stream("https://example.com/file", max_file_size=5)


def test_connect_time_validation_blocks_dns_rebinding(monkeypatch):
    """A DNS rebinding attempt must be rejected at connect time.

    The first getaddrinfo call (made by is_safe_url) returns a public IP so
    the pre-flight check passes. The second call (made by urllib3's
    create_connection) returns loopback, simulating a DNS server that gives
    different answers to successive queries.
    """
    call_count = 0

    def rebinding_getaddrinfo(host, port, *args, **kwargs):
        nonlocal call_count
        call_count += 1
        addr = "1.1.1.1" if call_count == 1 else "127.0.0.1"
        return [(socket.AF_INET, socket.SOCK_STREAM, 0, "", (addr, port or 0))]

    monkeypatch.setattr(socket, "getaddrinfo", rebinding_getaddrinfo)

    with pytest.raises(ValueError, match="Connect-time address is not allowed"):
        resolve_source_to_stream("https://example.com/file")


def test_connect_time_validation_connects_to_validated_address(monkeypatch):
    """The socket must go to the validated address, not to a later DNS answer.

    The resolver answers with a public IP for the pre-flight and connect-time
    lookups, and with loopback afterwards. A loopback-only server must never be
    reached.
    """
    import http.server
    import threading

    hits = []

    class Handler(http.server.BaseHTTPRequestHandler):
        def do_GET(self):
            hits.append(self.path)
            self.send_response(200)
            self.send_header("Content-Length", "0")
            self.end_headers()

        def log_message(self, *args):
            pass

    server = http.server.HTTPServer(("127.0.0.1", 0), Handler)
    port = server.server_address[1]
    threading.Thread(target=server.serve_forever, daemon=True).start()

    call_count = 0

    real_getaddrinfo = socket.getaddrinfo

    def rebinding_getaddrinfo(host, port, *args, **kwargs):
        nonlocal call_count
        if host != "rebind.example":
            return real_getaddrinfo(host, port, *args, **kwargs)
        call_count += 1
        addr = "192.0.2.1" if call_count <= 2 else "127.0.0.1"
        return [(socket.AF_INET, socket.SOCK_STREAM, 0, "", (addr, port or 0))]

    monkeypatch.setattr(socket, "getaddrinfo", rebinding_getaddrinfo)
    # 192.0.2.0/24 is non-routable in practice; patch it as safe and make the
    # connect fail fast instead of waiting for a timeout.
    monkeypatch.setattr("docling_core.utils.file._is_address_safe", lambda ip, **kwargs: str(ip) == "192.0.2.1")
    real_connect = socket.socket.connect

    def fast_fail_connect(self, sockaddr):
        if sockaddr[0] == "192.0.2.1":
            raise ConnectionRefusedError("unreachable in test")
        return real_connect(self, sockaddr)

    monkeypatch.setattr(socket.socket, "connect", fast_fail_connect)

    try:
        with pytest.raises(Exception):
            resolve_source_to_stream(f"http://rebind.example:{port}/file")
    finally:
        server.shutdown()

    assert hits == []


@pytest.mark.parametrize(
    ("disposition", "expected"),
    [
        ('attachment; filename="report; final.pdf"', "report; final.pdf"),
        ('attachment; filename="a=b; c.pdf"; size=123', "a=b; c.pdf"),
        ('attachment; filename="report; final.pdf"; creation-date="today"', "report; final.pdf"),
        ('attachment; filename="../../report; final.pdf"', "report; final.pdf"),
        ('attachment; filename=""', "download.pdf"),
    ],
)
def test_resolve_remote_filename_quoted_parameters(disposition: str, expected: str) -> None:
    """Quoted semicolons belong to the filename, not to the parameter list."""
    assert (
        resolve_remote_filename(
            AnyHttpUrl("https://example.com/download.pdf"),
            {"Content-Disposition": disposition},
        )
        == expected
    )


# --- allowed_private_hosts -------------------------------------------------


@pytest.fixture
def clean_allowlists(monkeypatch):
    """Reset both allowlists and their parse caches around a test."""
    from docling_core.utils.file import _parse_host_allowlist, _parse_ip_allowlist
    from docling_core.utils.settings import settings

    monkeypatch.setattr(settings, "allowed_private_ips", [])
    monkeypatch.setattr(settings, "allowed_private_hosts", [])
    _parse_ip_allowlist.cache_clear()
    _parse_host_allowlist.cache_clear()
    yield settings
    _parse_ip_allowlist.cache_clear()
    _parse_host_allowlist.cache_clear()


_PRIVATE_HOSTS = {
    "minio": [(socket.AF_INET, "172.18.0.5")],
    # urlparse keeps the trailing dot; the system resolver accepts it.
    "minio.": [(socket.AF_INET, "172.18.0.5")],
    "minio2": [(socket.AF_INET, "172.18.0.6")],
    "dual": [(socket.AF_INET6, "fd00::5"), (socket.AF_INET, "10.0.0.5")],
    "metadata": [(socket.AF_INET, "169.254.169.254")],
    "multicast": [(socket.AF_INET, "224.0.0.1")],
    "example.com": [(socket.AF_INET, "93.184.216.34")],
}


def test_allowed_private_hosts_default_unchanged(monkeypatch, clean_allowlists):
    monkeypatch.setattr(socket, "getaddrinfo", _make_getaddrinfo(_PRIVATE_HOSTS))

    assert not is_safe_url("http://minio:9000/bucket/file")
    assert not is_safe_url("http://dual/file")
    assert is_safe_url("https://example.com/file")


def test_allowed_private_hosts_match(monkeypatch, clean_allowlists):
    monkeypatch.setattr(socket, "getaddrinfo", _make_getaddrinfo(_PRIVATE_HOSTS))
    clean_allowlists.allowed_private_hosts = ["minio", "Dual.", "metadata"]

    assert is_safe_url("http://minio:9000/bucket/file")
    assert is_safe_url("https://minio/bucket/file")
    # Case and trailing dot are normalized on both sides.
    assert is_safe_url("http://MINIO./file")
    # Every address of a dual-stack name is allowed.
    assert is_safe_url("http://dual/file")
    # Exact match only: no suffix or prefix matching.
    assert not is_safe_url("http://minio2:9000/file")
    # The allowance does not leak to the resolved addresses themselves.
    assert not is_safe_url("http://172.18.0.5:9000/file")
    # Link-local is allowed for an allowlisted name (the DNS answer is trusted).
    assert is_safe_url("http://metadata/file")
    # Public hosts are unaffected.
    assert is_safe_url("https://example.com/file")


def test_allowed_private_hosts_refuses_multicast(monkeypatch, clean_allowlists):
    monkeypatch.setattr(socket, "getaddrinfo", _make_getaddrinfo(_PRIVATE_HOSTS))
    clean_allowlists.allowed_private_hosts = ["multicast"]

    assert not is_safe_url("http://multicast/file")


def test_allowed_private_hosts_port_scoped(monkeypatch, clean_allowlists):
    monkeypatch.setattr(socket, "getaddrinfo", _make_getaddrinfo(_PRIVATE_HOSTS))
    clean_allowlists.allowed_private_hosts = ["minio:9000", "minio2:443"]

    assert is_safe_url("http://minio:9000/file")
    assert not is_safe_url("http://minio:9001/file")
    # No port in the URL means the default port of the scheme.
    assert not is_safe_url("http://minio/file")
    assert is_safe_url("https://minio2/file")
    assert not is_safe_url("http://minio2/file")
    assert is_safe_url("http://minio2:443/file")


def test_allowed_private_hosts_skips_bad_entries_once(monkeypatch, clean_allowlists, caplog):
    from docling_core.utils.file import _parse_host_allowlist

    monkeypatch.setattr(socket, "getaddrinfo", _make_getaddrinfo(_PRIVATE_HOSTS))
    clean_allowlists.allowed_private_hosts = [
        "10.0.0.5",
        "10.0.0.5:9000",
        "[::1]:9000",
        "::1",
        "*.svc.cluster.local",
        "127.1",
        "2130706433",
        "0x7f.1",
        "minio:notaport",
        "minio:0",
        "minio:\u00b2",
        "minio:9000:extra",
        "http://minio",
        "",
        "minio",
    ]

    assert _parse_host_allowlist(tuple(clean_allowlists.allowed_private_hosts)) == (("minio", None),)

    caplog.clear()
    with caplog.at_level("WARNING", logger="docling_core.utils.file"):
        _parse_host_allowlist.cache_clear()
        assert is_safe_url("http://minio/file")
        assert is_safe_url("http://minio/file")
        assert not is_safe_url("http://10.0.0.5/file")

    messages = [r.getMessage() for r in caplog.records]
    assert len(messages) == 13
    assert sum("DOCLINGCORE_ALLOWED_PRIVATE_IPS instead" in m for m in messages) == 7
    # A typo with an extra colon is reported as malformed, not as an IP literal.
    assert any("malformed" in m and "minio:9000:extra" in m for m in messages)


def test_allowed_private_hosts_bad_port_does_not_disable_fetching(monkeypatch, clean_allowlists):
    monkeypatch.setattr(socket, "getaddrinfo", _make_getaddrinfo(_PRIVATE_HOSTS))
    # "²" is a Unicode digit: str.isdigit() accepts it, int() does not.
    clean_allowlists.allowed_private_hosts = ["minio:\u00b2", "minio2"]

    assert is_safe_url("https://example.com/file")
    assert is_safe_url("http://minio2/file")
    assert not is_safe_url("http://minio/file")


def test_is_hostname_matches_ip_literal_parsing():
    from docling_core.utils.file import _is_hostname

    assert _is_hostname("minio")
    assert _is_hostname("files.my-namespace.svc.cluster.local")
    for literal in ["10.0.0.5", "::1", "[::1]", "[fd00::5]", "127.1", "2130706433", "0x7f.1"]:
        assert not _is_hostname(literal), literal


def test_hostname_regex_is_anchored():
    from docling_core.utils.file import _HOSTNAME_RE

    assert _HOSTNAME_RE.fullmatch("minio")
    assert _HOSTNAME_RE.fullmatch("files.my-namespace.svc.cluster.local")
    assert not _HOSTNAME_RE.fullmatch("minio\n")
    assert not _HOSTNAME_RE.fullmatch("-minio")
    assert not _HOSTNAME_RE.fullmatch("*.svc")


def test_allowed_private_ips_bare_address_does_not_warn(clean_allowlists, caplog):
    clean_allowlists.allowed_private_ips = ["10.0.0.5", "fd00::5", "[fd00::6]", "192.168.1.0/24"]

    with caplog.at_level("WARNING", logger="docling_core.utils.file"):
        for _ in range(3):
            assert is_safe_url("http://10.0.0.5/file")
            assert is_safe_url("http://[fd00::5]/file")
            assert is_safe_url("http://[fd00::6]/file")
            assert is_safe_url("http://192.168.1.7/file")
            assert not is_safe_url("http://10.0.0.6/file")

    assert caplog.records == []


def test_allowed_private_ips_normalized_entry_warns_once(clean_allowlists, caplog):
    clean_allowlists.allowed_private_ips = ["192.168.1.5/24", "garbage"]

    with caplog.at_level("WARNING", logger="docling_core.utils.file"):
        for _ in range(3):
            assert is_safe_url("http://192.168.1.7/file")

    messages = [r.getMessage() for r in caplog.records]
    assert len(messages) == 2
    assert "normalized" in messages[0]
    assert "malformed" in messages[1]


@pytest.mark.parametrize(
    ("value", "expected"),
    [
        ("", []),
        ("minio:9000", ["minio:9000"]),
        ("minio:9000, s3.internal ,,", ["minio:9000", "s3.internal"]),
        ('["minio:9000", "s3.internal"]', ["minio:9000", "s3.internal"]),
        ("[]", []),
    ],
)
def test_allowlist_settings_env_parsing(monkeypatch, value, expected):
    from docling_core.utils.settings import CoreSettings

    monkeypatch.setenv("DOCLINGCORE_ALLOWED_PRIVATE_HOSTS", value)
    monkeypatch.setenv("DOCLINGCORE_ALLOWED_PRIVATE_IPS", value)
    loaded = CoreSettings()
    assert loaded.allowed_private_hosts == expected
    assert loaded.allowed_private_ips == expected


def test_allowlist_settings_env_parsing_ips_csv(monkeypatch):
    from docling_core.utils.settings import CoreSettings

    monkeypatch.setenv("DOCLINGCORE_ALLOWED_PRIVATE_IPS", "10.0.0.5,192.168.1.0/24")
    assert CoreSettings().allowed_private_ips == ["10.0.0.5", "192.168.1.0/24"]


def test_allowlist_settings_env_parsing_bracketed_ipv6(monkeypatch, clean_allowlists):
    from docling_core.utils.settings import CoreSettings

    # Starts with "[" but is not JSON: read as comma-separated values.
    monkeypatch.setenv("DOCLINGCORE_ALLOWED_PRIVATE_IPS", "[::1],[fd00::1]")
    loaded = CoreSettings()
    assert loaded.allowed_private_ips == ["[::1]", "[fd00::1]"]

    clean_allowlists.allowed_private_ips = loaded.allowed_private_ips
    assert is_safe_url("http://[::1]/file")
    assert is_safe_url("http://[fd00::1]/file")
    assert not is_safe_url("http://[fd00::2]/file")


@pytest.mark.parametrize("value", ["[null, 1]", '["minio", 9000]', "[[]]"])
def test_allowlist_settings_env_parsing_rejects_non_strings(monkeypatch, value):
    from pydantic import ValidationError

    from docling_core.utils.settings import CoreSettings

    monkeypatch.setenv("DOCLINGCORE_ALLOWED_PRIVATE_HOSTS", value)
    with pytest.raises(ValidationError, match="expected a JSON array of strings"):
        CoreSettings()


def test_allowlist_settings_accept_lists():
    from docling_core.utils.settings import CoreSettings

    loaded = CoreSettings(allowed_private_hosts=["minio"], allowed_private_ips=["10.0.0.5"])
    assert loaded.allowed_private_hosts == ["minio"]
    assert loaded.allowed_private_ips == ["10.0.0.5"]


def test_private_is_safe_url_alias():
    from docling_core.utils.file import _is_safe_url

    assert _is_safe_url is is_safe_url


def test_create_safe_session():
    from requests import Session as RequestsSession

    from docling_core.utils.file import (
        _check_redirect_safety,
        _SafeConnectionAdapter,
        create_safe_session,
    )

    with create_safe_session() as session:
        assert isinstance(session, RequestsSession)
        assert session.max_redirects == _MAX_REDIRECTS
        assert _check_redirect_safety in session.hooks["response"]
        assert isinstance(session.get_adapter("http://x/"), _SafeConnectionAdapter)
        assert isinstance(session.get_adapter("https://x/"), _SafeConnectionAdapter)

    assert not is_safe_url("http://127.0.0.1/file")


def test_redirect_from_public_to_allowlisted_host(monkeypatch, clean_allowlists):
    """Each redirect hop is matched on its own hostname."""
    monkeypatch.setattr(socket, "getaddrinfo", _make_getaddrinfo(_PRIVATE_HOSTS))
    clean_allowlists.allowed_private_hosts = ["minio:9000"]

    def redirect_to(location):
        def mock_get(self, *args, **kwargs):
            r = _closeable_response(content=b"ok")
            r.status_code = 302
            r.headers["location"] = location
            r.url = args[0]
            for hook in self.hooks["response"]:
                hook(r)
            r.status_code = 200
            return r

        return mock_get

    monkeypatch.setattr(Session, "get", redirect_to("http://minio:9000/bucket/doc.pdf"))
    assert resolve_source_to_stream("https://example.com/presigned").stream.read() == b"ok"

    for target in ("http://minio:9001/bucket/doc.pdf", "http://minio2:9000/doc.pdf", "http://172.18.0.5:9000/doc"):
        monkeypatch.setattr(Session, "get", redirect_to(target))
        with pytest.raises(ValueError, match="Redirect target is not allowed"):
            resolve_source_to_stream("https://example.com/presigned")


@pytest.fixture
def loopback_server():
    """A loopback HTTP server reachable through fake hostnames.

    ``*.test`` names resolve to 127.0.0.1 only (so the test does not depend on
    how ``localhost`` resolves); other names use the real resolver.
    """
    import http.server
    import threading

    seen = []

    class Handler(http.server.BaseHTTPRequestHandler):
        def do_GET(self):
            seen.append((self.path, self.headers.get("Host")))
            if self.path.startswith("/redirect?to="):
                self.send_response(302)
                self.send_header("Location", self.path.split("=", 1)[1])
                self.send_header("Content-Length", "0")
                self.end_headers()
                return
            body = b"internal document"
            self.send_response(200)
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def log_message(self, *args):
            pass

    server = http.server.HTTPServer(("127.0.0.1", 0), Handler)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    try:
        yield server.server_address[1], seen
    finally:
        server.shutdown()
        server.server_close()


@pytest.fixture
def fake_test_dns(monkeypatch):
    real_getaddrinfo = socket.getaddrinfo

    def getaddrinfo(host, port, *args, **kwargs):
        if isinstance(host, str) and host.endswith(".test"):
            return [(socket.AF_INET, socket.SOCK_STREAM, 0, "", ("127.0.0.1", port or 0))]
        return real_getaddrinfo(host, port, *args, **kwargs)

    monkeypatch.setattr(socket, "getaddrinfo", getaddrinfo)


def test_allowed_private_hosts_end_to_end(loopback_server, fake_test_dns, clean_allowlists):
    port, seen = loopback_server
    url = f"http://minio.test:{port}/bucket/doc.pdf"

    with pytest.raises(ValueError, match="URL is not allowed"):
        resolve_source_to_stream(url)
    assert seen == []

    clean_allowlists.allowed_private_hosts = [f"minio.test:{port + 1 if port < 65535 else port - 1}"]
    with pytest.raises(ValueError, match="URL is not allowed"):
        resolve_source_to_stream(url)
    assert seen == []

    clean_allowlists.allowed_private_hosts = [f"MINIO.test.:{port}"]
    doc = resolve_source_to_stream(url)
    assert doc.name == "doc.pdf"
    assert doc.stream.read() == b"internal document"
    # The connection is pinned to the validated address, the Host header keeps the name.
    assert seen == [("/bucket/doc.pdf", f"minio.test:{port}")]


def test_allowed_private_hosts_redirect_hops(loopback_server, fake_test_dns, clean_allowlists):
    port, seen = loopback_server
    clean_allowlists.allowed_private_hosts = [f"start.test:{port}", f"minio.test:{port}"]

    ok = resolve_source_to_stream(f"http://start.test:{port}/redirect?to=http://minio.test:{port}/doc.pdf")
    assert ok.stream.read() == b"internal document"
    assert [path for path, _host in seen] == [f"/redirect?to=http://minio.test:{port}/doc.pdf", "/doc.pdf"]

    for target in (f"http://other.test:{port}/doc.pdf", f"http://127.0.0.1:{port}/doc.pdf"):
        seen.clear()
        with pytest.raises(ValueError, match="Redirect target is not allowed"):
            resolve_source_to_stream(f"http://start.test:{port}/redirect?to={target}")
        assert len(seen) == 1


def test_allowed_private_hosts_connect_time_check(monkeypatch, clean_allowlists):
    """The adapter applies the same allowance: a non-allowlisted name that rebinds is refused."""
    from docling_core.utils.file import _resolve_safe_addresses

    monkeypatch.setattr(socket, "getaddrinfo", _make_getaddrinfo(_PRIVATE_HOSTS))
    clean_allowlists.allowed_private_hosts = ["minio"]

    assert _resolve_safe_addresses("minio", 9000, allow_private=True) == ["172.18.0.5"]
    with pytest.raises(ValueError, match="Connect-time address is not allowed"):
        _resolve_safe_addresses("minio", 9000)
