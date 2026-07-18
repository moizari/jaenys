"""URL and transport helpers for local LLM endpoints (Ollama-style).

Call :func:`enforce_local_url` before building a request to a local model
server. If the HTTP client follows redirects, disable that behavior or pass
every ``Location`` value through :func:`enforce_local_redirect_url` first.
For standard-library requests, :func:`build_local_opener` also disables
environment proxies and automatic redirects.
"""

from __future__ import annotations

import urllib.parse
import urllib.request
from collections.abc import Mapping

__all__ = [
    "DEFAULT_ALLOWED_HOSTS",
    "LocalEndpointError",
    "build_local_opener",
    "enforce_local_redirect_url",
    "enforce_local_url",
]

# The standard loopback name and numeric loopback addresses. Container host
# aliases are deployment-specific and must be opted into explicitly.
DEFAULT_ALLOWED_HOSTS = frozenset({"localhost", "127.0.0.1", "::1"})


class LocalEndpointError(RuntimeError):
    """Raised when a base URL does not use an allowed local hostname."""


class _NoRedirectHandler(urllib.request.HTTPRedirectHandler):
    """Leave redirect responses for the caller to validate explicitly."""

    def redirect_request(
        self,
        req: object,
        fp: object,
        code: int,
        msg: str,
        headers: object,
        newurl: str,
    ) -> None:
        return None


def _normalized_allowed_hosts(allowed_hosts: object) -> frozenset[str]:
    if isinstance(allowed_hosts, (str, bytes, bytearray, Mapping)):
        raise LocalEndpointError("Allowed hosts must be a collection of host names.")
    try:
        values = tuple(allowed_hosts)  # type: ignore[arg-type]
    except Exception:
        raise LocalEndpointError("Allowed hosts must be a collection of host names.") from None
    normalized: set[str] = set()
    for value in values:
        if (
            type(value) is not str
            or not value
            or value != value.strip()
            or not value.isascii()
            or any(
                character.isspace() or ord(character) < 32 or ord(character) == 127
                for character in value
            )
        ):
            raise LocalEndpointError("Allowed hosts must contain nonempty ASCII host names.")
        normalized.add(value.lower())
    return frozenset(normalized)


def build_local_opener() -> urllib.request.OpenerDirector:
    """Build a standard-library opener with proxies and redirects disabled.

    ``urllib`` normally reads proxy settings from the environment and follows
    redirects automatically. Either behavior can send an accepted URL through
    a transport the URL validator never inspected. This opener installs an
    empty proxy map and leaves redirects for the caller to validate with
    :func:`enforce_local_redirect_url`.

    Other HTTP clients need equivalent proxy and redirect settings. URL
    validation alone cannot configure a client's transport.
    """

    return urllib.request.build_opener(
        urllib.request.ProxyHandler({}),
        _NoRedirectHandler(),
    )


def _local_url_parts(
    url: str,
    *,
    allowed_hosts: frozenset[str],
) -> tuple[urllib.parse.SplitResult, str, int | None]:
    if not isinstance(url, str) or not url or "\\" in url:
        raise LocalEndpointError("Malformed endpoint URL.")
    if any(
        character.isspace() or ord(character) < 32 or ord(character) == 127 for character in url
    ):
        raise LocalEndpointError("Malformed endpoint URL.")
    allowed = _normalized_allowed_hosts(allowed_hosts)
    try:
        parsed = urllib.parse.urlsplit(url)
        host = parsed.hostname or ""
        port = parsed.port
    except (TypeError, ValueError):
        raise LocalEndpointError("Malformed endpoint URL.") from None

    if not host:
        raise LocalEndpointError("Malformed endpoint URL.")
    if not host.isascii():
        raise LocalEndpointError("Endpoint URL hostname must be ASCII.")
    host = host.lower()
    if parsed.scheme not in {"http", "https"} or host not in allowed:
        raise LocalEndpointError("Refusing non-local endpoint URL.")
    if parsed.username is not None or parsed.password is not None:
        raise LocalEndpointError("Endpoint URL must not include credentials.")
    if parsed.netloc.endswith(":") and port is None:
        raise LocalEndpointError("Endpoint URL port must be in range [1, 65535].")
    if port == 0:
        raise LocalEndpointError("Endpoint URL port must be in range [1, 65535].")
    return parsed, host, port


def _normalized_netloc(host: str, port: int | None) -> str:
    netloc_host = f"[{host}]" if ":" in host else host
    return f"{netloc_host}:{port}" if port is not None else netloc_host


def enforce_local_url(
    url: str,
    *,
    allowed_hosts: frozenset[str] = DEFAULT_ALLOWED_HOSTS,
) -> str:
    """Validate that ``url`` uses an allowed local hostname and normalize it.

    Hard-fail checks (any violation raises :class:`LocalEndpointError`):

    * scheme must be ``http`` or ``https``
    * the ASCII hostname, compared without case, must be in ``allowed_hosts``
    * no username/password embedded in the URL
    * no query string or fragment
    * path must be empty or ``"/"``
    * port must be a valid integer in range [1, 65535]

    Returns the normalized base URL as ``scheme://host[:port]`` with no
    trailing slash. Malformed URLs raise :class:`LocalEndpointError`.
    """

    parsed, host, port = _local_url_parts(url, allowed_hosts=allowed_hosts)
    if parsed.query or parsed.fragment:
        raise LocalEndpointError("Endpoint URL must not include query strings or fragments.")
    if parsed.path not in {"", "/"}:
        raise LocalEndpointError("Endpoint URL must point to the local server root.")
    return urllib.parse.urlunsplit(
        (parsed.scheme, _normalized_netloc(host, port), "", "", "")
    ).rstrip("/")


def enforce_local_redirect_url(
    request_url: str,
    location: str,
    *,
    allowed_hosts: frozenset[str] = DEFAULT_ALLOWED_HOSTS,
) -> str:
    """Resolve and validate one HTTP redirect target.

    ``request_url`` is the URL that returned the redirect. ``location`` is
    the response's raw ``Location`` value. Relative redirects are resolved
    against the request URL. The returned URL may contain a path and query
    because it is a request target, not a server base URL. Its scheme and
    host must still be allowed, and embedded credentials are rejected.

    This function does not change an HTTP client's redirect policy. Callers
    must disable automatic redirects and invoke it before each follow-up
    request, or install an equivalent redirect hook in their client.
    """

    source, source_host, source_port = _local_url_parts(request_url, allowed_hosts=allowed_hosts)
    if (
        not isinstance(location, str)
        or not location
        or "\\" in location
        or any(
            character.isspace() or ord(character) < 32 or ord(character) == 127
            for character in location
        )
    ):
        raise LocalEndpointError("Redirect Location is missing or malformed.")
    source_url = urllib.parse.urlunsplit(
        (
            source.scheme,
            _normalized_netloc(source_host, source_port),
            source.path,
            source.query,
            "",
        )
    )
    target_url = urllib.parse.urljoin(source_url, location)
    target, host, port = _local_url_parts(target_url, allowed_hosts=allowed_hosts)
    return urllib.parse.urlunsplit(
        (
            target.scheme,
            _normalized_netloc(host, port),
            target.path,
            target.query,
            "",
        )
    )
