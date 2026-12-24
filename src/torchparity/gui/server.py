import errno
import http.server
import json
import math
import re
import signal
import socket
import sys
import threading
import traceback
import urllib.parse
import webbrowser
from collections.abc import Callable, Sequence
from pathlib import Path

from torchparity.gui.builds_table import builds_page
from torchparity.gui.finding_view import finding_page, report_page
from torchparity.gui.run_catalog import NotFound, RunCatalog

STATIC = Path(__file__).parent / "static"
STATIC_TYPES = {
    ".html": "text/html; charset=utf-8",
    ".js": "text/javascript; charset=utf-8",
    ".css": "text/css; charset=utf-8",
    ".svg": "image/svg+xml",
}
STATIC_NAME = re.compile(r"[a-z0-9][a-z0-9_-]*\.(html|js|css|svg)")
DEFAULT_PORT = 8766
LOOPBACK_HOSTS = frozenset({"localhost", "127.0.0.1", "::1"})
WILDCARD_HOSTS = frozenset({"", "0.0.0.0", "::"})
STOP_SIGNALS = tuple(getattr(signal, name) for name in ("SIGTERM", "SIGHUP") if hasattr(signal, name))
SECURITY_HEADERS = {
    "X-Content-Type-Options": "nosniff",
    "Referrer-Policy": "no-referrer",
    "Content-Security-Policy": (
        "default-src 'self'; img-src 'self' data:; base-uri 'none'; form-action 'none'; frame-ancestors 'none'"
    ),
}


def answer_get(catalog: RunCatalog, path: str, query: dict[str, str]) -> dict:
    """Return the JSON of one route of the API, or raise NotFound or ValueError."""
    if path == "/api/runs":
        return catalog.runs_page()
    if path == "/api/groups":
        return catalog.groups_page(_required(query, "run"))
    if path == "/api/finding":
        return finding_page(catalog, _required(query, "run"), _required(query, "folder"))
    if path == "/api/report":
        return report_page(catalog, _required(query, "run"), _required(query, "folder"))
    if path == "/api/builds":
        return builds_page(catalog)
    raise NotFound(f"no route {path}")


class GuiServer(http.server.ThreadingHTTPServer):
    """The HTTP server of the interface, with its runs and the host names it answers to."""

    daemon_threads = True

    def __init__(self, address: tuple[str, int], catalog: RunCatalog, allowed_hosts: Sequence[str] = ()) -> None:
        bound = address[0].strip("[]").lower()
        if ":" in bound:
            self.address_family = socket.AF_INET6
        super().__init__((bound, address[1]), GuiRequestHandler)
        self.catalog = catalog
        hosts = set(LOOPBACK_HOSTS) | {host.strip("[]").lower() for host in allowed_hosts}
        if bound not in WILDCARD_HOSTS:
            hosts |= {bound, str(self.server_address[0]).lower()}
        self.allowed_hosts = frozenset(hosts)

    @property
    def url(self) -> str:
        """Return the address of the page, on localhost for a server on every address."""
        host = str(self.server_address[0])
        if host in WILDCARD_HOSTS:
            host = "localhost"
        elif ":" in host:
            host = f"[{host}]"
        return f"http://{host}:{self.server_address[1]}/"


class GuiRequestHandler(http.server.BaseHTTPRequestHandler):
    """Routes of the interface: the page, its static files, and the read-only JSON API."""

    server_version = "TorchParity"

    @property
    def app(self) -> GuiServer:
        """Return the server with the runs and the allowed hosts."""
        assert isinstance(self.server, GuiServer)
        return self.server

    def do_GET(self) -> None:
        """Answer the page, a static file, or a route of the API."""
        self._respond(lambda: self._get(urllib.parse.urlsplit(self.path)))

    def log_message(self, format: str, *args) -> None:
        """Leave requests unlogged, since the page of a running campaign asks every few seconds."""

    def _get(self, url: urllib.parse.SplitResult) -> tuple[int, str, bytes]:
        if url.path in ("/", "/index.html"):
            return _static("index.html")
        if url.path.startswith("/static/"):
            return _static(url.path.removeprefix("/static/"))
        return _json_answer(answer_get(self.app.catalog, url.path, _query(url.query)))

    def _respond(self, route: Callable[[], tuple[int, str, bytes]]) -> None:
        if not self._host_allowed():
            self._send(403, *_error("this host name is unknown; torchparity gui --allow-host NAME adds it"))
            return
        if self.path.startswith("/api/") and not self._same_origin():
            self._send(403, *_error("the API answers only its own page"))
            return
        try:
            status, kind, payload = route()
        except NotFound as exc:
            status, kind, payload = 404, *_error(str(exc))
        except ValueError as exc:
            status, kind, payload = 400, *_error(str(exc))
        except Exception:  # noqa: BLE001 - the page needs an answer, the log keeps the cause
            traceback.print_exc(file=sys.stderr)
            status, kind, payload = 500, *_error("the server failed; its log has the cause")
        self._send(status, kind, payload)

    def _host_allowed(self) -> bool:
        host = self.headers.get("Host")
        if not host:
            return False
        try:
            name = urllib.parse.urlsplit(f"//{host}").hostname
        except ValueError:
            return False
        return name is not None and name.lower() in self.app.allowed_hosts

    def _same_origin(self) -> bool:
        # Browsers mark each request with the site of the page that sends it; another port counts as another site.
        if self.headers.get("Sec-Fetch-Site") in ("cross-site", "same-site"):
            return False
        origin = self.headers.get("Origin")
        return origin is None or origin == f"http://{self.headers.get('Host')}"

    def _send(self, status: int, kind: str, payload: bytes) -> None:
        try:
            self.send_response(status)
            self.send_header("Content-Type", kind)
            self.send_header("Content-Length", str(len(payload)))
            self.send_header("Cache-Control", "no-store")
            for name, value in SECURITY_HEADERS.items():
                self.send_header(name, value)
            self.end_headers()
            self.wfile.write(payload)
        except (BrokenPipeError, ConnectionResetError):
            self.close_connection = True


def serve(
    paths: Sequence[Path],
    host: str = "127.0.0.1",
    port: int = DEFAULT_PORT,
    allowed_hosts: Sequence[str] = (),
    open_browser: bool = False,
) -> None:
    """Serve the pages of the given run folders until the process is stopped."""
    catalog = RunCatalog(list(paths))
    try:
        server = GuiServer((host, port), catalog, allowed_hosts)
    except OSError as exc:
        if exc.errno == errno.EADDRINUSE:
            reason = f"port {port} is in use; start torchparity gui with another --port, or --port 0"
        else:
            reason = f"cannot listen on {host} at port {port}: {exc.strerror}"
        raise ValueError(reason) from None
    print(f"TorchParity interface on {server.url} (stop with Ctrl+C)", flush=True)
    if open_browser:
        webbrowser.open(server.url)
    # A stop by the process manager or a closed terminal ends the server as Ctrl+C does.
    if threading.current_thread() is threading.main_thread():
        for number in STOP_SIGNALS:
            if signal.getsignal(number) is signal.SIG_DFL:
                signal.signal(number, _interrupt)
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        server.server_close()


def _interrupt(signum: int, frame: object) -> None:
    for number in STOP_SIGNALS:
        signal.signal(number, signal.SIG_IGN)
    raise KeyboardInterrupt


def _query(text: str) -> dict[str, str]:
    try:
        pairs = urllib.parse.parse_qsl(text, keep_blank_values=True, strict_parsing=bool(text))
    except ValueError as exc:
        raise ValueError(f"the query is malformed ({exc})") from None
    return dict(pairs)


def _required(query: dict[str, str], name: str) -> str:
    value = query.get(name)
    if not value:
        raise ValueError(f"the route needs the parameter {name}")
    return value


def _static(name: str) -> tuple[int, str, bytes]:
    if not STATIC_NAME.fullmatch(name):
        raise NotFound(f"no static file {name}")
    path = STATIC / name
    if not path.is_file():
        raise NotFound(f"no static file {name}")
    return 200, STATIC_TYPES[path.suffix], path.read_bytes()


def json_safe(value: object) -> object:
    """Return a value with each NaN and infinity as its text, since JSON has no such numbers."""
    if isinstance(value, float) and not math.isfinite(value):
        return repr(value)
    if isinstance(value, dict):
        return {key: json_safe(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [json_safe(item) for item in value]
    return value


def _json_answer(data: object) -> tuple[int, str, bytes]:
    return 200, "application/json", json.dumps(json_safe(data), allow_nan=False, separators=(",", ":")).encode()


def _error(message: str) -> tuple[str, bytes]:
    return "application/json", json.dumps({"error": message}).encode()
