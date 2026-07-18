"""Accept/reject behavior for the local-only endpoint guard."""

from __future__ import annotations

import urllib.request

import pytest

from jaenys import __version__ as distribution_version
from local_llm_guard import (
    DEFAULT_ALLOWED_HOSTS,
    LocalEndpointError,
    __version__,
    build_local_opener,
    enforce_local_redirect_url,
    enforce_local_url,
)


@pytest.mark.parametrize(
    ("url", "expected"),
    [
        ("http://localhost:11434/", "http://localhost:11434"),
        ("http://127.0.0.1:11434", "http://127.0.0.1:11434"),
        ("http://[::1]:11434", "http://[::1]:11434"),
    ],
)
def test_enforce_local_url_accepts_configured_local_hosts(url: str, expected: str) -> None:
    assert enforce_local_url(url) == expected


@pytest.mark.parametrize(
    "url",
    [
        "http://example.com:11434",
        "http://host.docker.internal:11434",
        "http://localhost.evil.test:11434",
        "file:///tmp/x",
        "http://localhost:11434/api/chat",
        "https://user:pw@localhost:11434",
        "http://localhost:11434/?x=1",
        "http://localhost:11434/#frag",
        "ftp://localhost:11434",
    ],
)
def test_enforce_local_url_rejects_unsafe_urls(url: str) -> None:
    with pytest.raises(LocalEndpointError):
        enforce_local_url(url)


def test_enforce_local_url_custom_allowed_hosts() -> None:
    custom = frozenset({"myhost.internal"})

    assert enforce_local_url("http://myhost.internal:9999", allowed_hosts=custom) == (
        "http://myhost.internal:9999"
    )

    # The custom allowlist is not merged with the default one.
    with pytest.raises(LocalEndpointError):
        enforce_local_url("http://localhost:11434", allowed_hosts=custom)

    # The default call still rejects a host that is only allowed above.
    with pytest.raises(LocalEndpointError):
        enforce_local_url("http://myhost.internal:9999", allowed_hosts=DEFAULT_ALLOWED_HOSTS)


@pytest.mark.parametrize(
    ("url", "allowed_hosts"),
    [
        ("http://ss", frozenset({"ß"})),
        ("http://ß", frozenset({"ss"})),
    ],
)
def test_enforce_local_url_rejects_unicode_hostname_aliases(
    url: str,
    allowed_hosts: frozenset[str],
) -> None:
    with pytest.raises(LocalEndpointError):
        enforce_local_url(url, allowed_hosts=allowed_hosts)


@pytest.mark.parametrize(
    "allowed_hosts",
    [
        "localhost",
        None,
        {"localhost": True},
        frozenset({""}),
        frozenset({" localhost"}),
        frozenset({7}),
    ],
)
def test_enforce_local_url_rejects_malformed_allowlists(allowed_hosts: object) -> None:
    with pytest.raises(LocalEndpointError):
        enforce_local_url(
            "http://localhost:11434",
            allowed_hosts=allowed_hosts,  # type: ignore[arg-type]
        )


def test_empty_hostname_never_matches_a_bad_allowlist() -> None:
    with pytest.raises(LocalEndpointError):
        enforce_local_url(
            "http://:11434",
            allowed_hosts=frozenset({""}),
        )


@pytest.mark.parametrize(
    "url",
    [
        "http://localhost:abc",
        "http://localhost:99999",
        "http://[::1",
    ],
)
def test_enforce_local_url_rejects_malformed_port_and_ipv6(url: str) -> None:
    with pytest.raises(LocalEndpointError) as exc_info:
        enforce_local_url(url)
    assert "Malformed" in str(exc_info.value)


def test_enforce_local_url_accepts_valid_ipv6() -> None:
    assert enforce_local_url("http://[::1]:11434") == "http://[::1]:11434"


@pytest.mark.parametrize(
    "url",
    [
        " http://localhost:11434",
        "http://localhost:11434 ",
        " http://localhost:11434 ",
        "\thttp://localhost:11434",
    ],
)
def test_enforce_local_url_rejects_surrounding_whitespace(url: str) -> None:
    # urlsplit strips surrounding whitespace before the control-character
    # check ever sees it, so this would otherwise normalize silently.
    with pytest.raises(LocalEndpointError, match="Malformed"):
        enforce_local_url(url)


@pytest.mark.parametrize("control", ["\x00", "\x01", "\x1f", "\x7f"])
def test_enforce_local_url_rejects_raw_control_characters(control: str) -> None:
    with pytest.raises(LocalEndpointError, match="Malformed"):
        enforce_local_url(f"{control}http://localhost:11434")


def test_enforce_local_url_port_boundaries() -> None:
    # urlparse accepts ":0" without raising, but port 0 is not connectable --
    # the documented range is [1, 65535] and both edges are enforced.
    with pytest.raises(LocalEndpointError, match=r"\[1, 65535\]"):
        enforce_local_url("http://localhost:0")
    assert enforce_local_url("http://localhost:1") == "http://localhost:1"
    assert enforce_local_url("http://localhost:65535") == "http://localhost:65535"


@pytest.mark.parametrize(
    "url",
    [
        "http://localhost:",
        "http://localhost:/",
        "http://[::1]:",
        "http://[::1]:/api",
    ],
)
def test_enforce_local_url_rejects_an_explicit_empty_port(url: str) -> None:
    with pytest.raises(LocalEndpointError, match=r"\[1, 65535\]"):
        enforce_local_url(url)


def test_redirect_validator_rejects_an_explicit_empty_port() -> None:
    with pytest.raises(LocalEndpointError, match=r"\[1, 65535\]"):
        enforce_local_redirect_url("http://localhost:11434/api", "http://localhost:/next")


@pytest.mark.parametrize("location", [" ", "\t", "\n", " /next", "/next "])
def test_redirect_validator_rejects_whitespace_locations(location: str) -> None:
    with pytest.raises(LocalEndpointError, match="missing or malformed"):
        enforce_local_redirect_url("http://localhost:11434/api", location)


@pytest.mark.parametrize("control", ["\x00", "\x01", "\x1f", "\x7f"])
def test_redirect_validator_rejects_raw_control_characters(control: str) -> None:
    with pytest.raises(LocalEndpointError, match="missing or malformed"):
        enforce_local_redirect_url(
            "http://localhost:11434/api",
            f"/next{control}tail",
        )


@pytest.mark.parametrize(
    "url",
    [
        "http://:@localhost:11434",
        "http://user@localhost:11434",
        "http://:secret@localhost:11434",
    ],
)
def test_enforce_local_url_rejects_empty_credentials(url: str) -> None:
    # An empty username/password string is still an embedded credential --
    # falsy is not the same as absent.
    with pytest.raises(LocalEndpointError):
        enforce_local_url(url)


@pytest.mark.parametrize(
    "url",
    [
        "https://user:credential-secret@outside.example/path?token=query-secret",
        "http://user:credential-secret@localhost:bad?token=query-secret",
        "http://outside.example/path?token=query-secret",
    ],
)
def test_rejected_endpoint_errors_do_not_repeat_url_secrets(url: str) -> None:
    with pytest.raises(LocalEndpointError) as raised:
        enforce_local_url(url)

    message = str(raised.value)
    assert url not in message
    assert "credential-secret" not in message
    assert "query-secret" not in message


def test_redirect_validator_accepts_relative_local_targets() -> None:
    assert (
        enforce_local_redirect_url(
            "http://localhost:11434/api/chat", "../v2/chat?format=json#section"
        )
        == "http://localhost:11434/v2/chat?format=json"
    )


@pytest.mark.parametrize(
    "location",
    [
        "https://outside.example/upload?token=query-secret",
        "//outside.example/upload?token=query-secret",
        "http://user:credential-secret@localhost:11434/upload",
    ],
)
def test_redirect_validator_rejects_unsafe_targets_without_echoing_them(location: str) -> None:
    with pytest.raises(LocalEndpointError) as raised:
        enforce_local_redirect_url("http://localhost:11434/api/chat", location)

    message = str(raised.value)
    assert location not in message
    assert "credential-secret" not in message
    assert "query-secret" not in message


def test_redirect_validator_uses_the_custom_allowlist_for_each_hop() -> None:
    allowed = frozenset({"model.internal"})

    assert (
        enforce_local_redirect_url(
            "http://model.internal:9000/api", "/ready", allowed_hosts=allowed
        )
        == "http://model.internal:9000/ready"
    )
    with pytest.raises(LocalEndpointError):
        enforce_local_redirect_url(
            "http://model.internal:9000/api",
            "http://localhost:11434/ready",
            allowed_hosts=allowed,
        )


def test_default_hosts_are_standard_loopback_names_only() -> None:
    assert DEFAULT_ALLOWED_HOSTS == frozenset({"localhost", "127.0.0.1", "::1"})


def test_standard_library_opener_disables_environment_proxies(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("HTTP_PROXY", "http://outside.example:8080")
    monkeypatch.setenv("HTTPS_PROXY", "http://outside.example:8080")

    opener = build_local_opener()

    proxy_handlers = [
        handler for handler in opener.handlers if isinstance(handler, urllib.request.ProxyHandler)
    ]
    # An empty ProxyHandler has no request methods, so urllib does not retain
    # it in the handler list. Supplying it still suppresses the default
    # environment-backed ProxyHandler.
    assert proxy_handlers == []


def test_standard_library_opener_disables_automatic_redirects() -> None:
    opener = build_local_opener()
    redirect_handlers = [
        handler
        for handler in opener.handlers
        if isinstance(handler, urllib.request.HTTPRedirectHandler)
    ]
    assert len(redirect_handlers) == 1
    assert (
        redirect_handlers[0].redirect_request(
            object(), object(), 302, "Found", object(), "https://outside.example"
        )
        is None
    )


def test_local_guard_version_matches_the_distribution() -> None:
    assert __version__ == distribution_version
