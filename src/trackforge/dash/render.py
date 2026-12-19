"""Write the training dashboard: one self-contained HTML file (data inlined, no network)."""

import json
from pathlib import Path

from trackforge.dash import collect as runs_page
from trackforge.dash import features as features_page

PAGE = Path(__file__).with_name("page.html")

FEATURES_PAGE = Path(__file__).with_name("features.html")


def render(data: dict, refresh: int = 0, template: Path = PAGE) -> str:
    blob = json.dumps({**data, "refresh": refresh}, separators=(",", ":")).replace("</", "<\\/")

    page = template.read_text().replace("/*__DATA__*/null", blob)

    meta = f'<meta http-equiv="refresh" content="{refresh}">' if refresh else ""

    return page.replace("<!--REFRESH-->", meta)


def write(run_dirs: list[Path], out: Path, refresh: int = 0, features: bool = False) -> dict:
    data = (features_page if features else runs_page).collect(run_dirs)

    out.parent.mkdir(parents=True, exist_ok=True)

    tmp = out.with_suffix(".tmp")

    tmp.write_text(render(data, refresh, FEATURES_PAGE if features else PAGE))

    tmp.replace(out)  # atomic, so a browser reload never sees a half-written page

    return data


def serve(page: Path, port: int, host: str = "127.0.0.1"):
    """Serve only the dashboard page at http://host:port/ from a daemon thread (no directory listing)."""
    import threading
    from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

    class Handler(BaseHTTPRequestHandler):
        def do_GET(self):
            if self.path.split("?")[0] not in ("/", "/index.html", "/dashboard.html") or not page.exists():
                self.send_error(404)

                return

            body = page.read_bytes()

            self.send_response(200)

            self.send_header("Content-Type", "text/html; charset=utf-8")

            self.send_header("Content-Length", str(len(body)))

            self.send_header("Cache-Control", "no-store")

            self.end_headers()

            self.wfile.write(body)

        def log_message(self, *args):
            pass

    server = ThreadingHTTPServer((host, port), Handler)

    threading.Thread(target=server.serve_forever, daemon=True).start()

    return server
