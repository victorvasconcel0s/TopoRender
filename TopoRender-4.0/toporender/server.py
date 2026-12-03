"""Minimal, fast local HTTP server for TopoRender 4.0 Studio (stdlib only)."""

from __future__ import annotations

import json
import os
import re
import secrets
import threading
import time
import urllib.parse
import webbrowser
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any, Dict

from PIL import Image

from . import VERSION
from .config import APP_HOME, catalog_payload, parse_spec
from .pipeline import RenderEngine

WEB_DIR = Path(__file__).resolve().parent / "web"
UPLOADS_DIR = APP_HOME / "uploads"
OUTPUTS_DIR = APP_HOME / "outputs"

MAX_UPLOAD_BYTES = 512 * 1024 * 1024
MAX_JSON_BYTES = 8 * 1024 * 1024
_SAFE_NAME = re.compile(r"[^A-Za-z0-9._-]+")
_ALLOWED_HOSTS = {"127.0.0.1", "localhost", "::1", "[::1]"}


def _sanitize_name(raw: str) -> str:
    base = os.path.basename(raw.replace("\\", "/")).strip()
    clean = _SAFE_NAME.sub("_", base).lstrip(".")
    return clean or "upload.tif"


class _StudioHandler(BaseHTTPRequestHandler):
    server_version = f"TopoRender/{VERSION}"
    engine = RenderEngine()
    _render_lock = threading.Lock()

    def log_message(self, fmt: str, *args: Any) -> None:
        return

    def _host_allowed(self) -> bool:
        hdr = (self.headers.get("Host") or "").strip().lower()
        if not hdr:
            return False
        host = hdr.split("]")[0] + "]" if hdr.startswith("[") else hdr.split(":")[0]
        return host in _ALLOWED_HOSTS

    def _send_headers(self, ctype: str, length: int, cache: str = "no-store") -> None:
        self.send_header("Content-Type", ctype)
        self.send_header("Content-Length", str(length))
        self.send_header("Cache-Control", cache)
        self.send_header("X-Content-Type-Options", "nosniff")

    def _send_json(self, obj: Any, status: int = 200) -> None:
        raw = json.dumps(obj, ensure_ascii=False).encode("utf-8")
        self.send_response(status)
        self._send_headers("application/json; charset=utf-8", len(raw))
        self.end_headers()
        self.wfile.write(raw)

    def _send_bytes(self, data: bytes, ctype: str, extra_headers: Dict[str, str] | None = None) -> None:
        self.send_response(HTTPStatus.OK)
        self._send_headers(ctype, len(data))
        if extra_headers:
            for k, v in extra_headers.items():
                self.send_header(k, v)
        self.end_headers()
        self.wfile.write(data)

    def _read_json(self) -> Dict[str, Any]:
        length = int(self.headers.get("Content-Length", "0") or 0)
        if length < 0 or length > MAX_JSON_BYTES:
            raise ValueError("Payload JSON excede o limite permitido")
        raw = self.rfile.read(length) if length > 0 else b"{}"
        data = json.loads(raw.decode("utf-8"))
        if not isinstance(data, dict):
            raise ValueError("Esperado objeto JSON")
        return data

    def do_GET(self) -> None:
        if not self._host_allowed():
            self._send_json({"error": "Host não permitido"}, 403)
            return

        path = urllib.parse.urlparse(self.path).path

        static_map = {
            "/": ("index.html", "text/html; charset=utf-8"),
            "/index.html": ("index.html", "text/html; charset=utf-8"),
            "/styles.css": ("styles.css", "text/css; charset=utf-8"),
            "/app.js": ("app.js", "text/javascript; charset=utf-8"),
        }
        if path in static_map:
            fname, ctype = static_map[path]
            asset = WEB_DIR / fname
            if not asset.is_file():
                self._send_json({"error": "Asset não encontrado"}, 404)
                return
            self._send_bytes(asset.read_bytes(), ctype)
            return

        if path == "/api/catalog":
            self._send_json(catalog_payload())
            return

        if path.startswith("/api/files/"):
            fname = os.path.basename(urllib.parse.unquote(path[len("/api/files/"):]))
            target = (OUTPUTS_DIR / fname).resolve()
            if not target.is_file() or OUTPUTS_DIR.resolve() not in target.parents:
                self._send_json({"error": "Arquivo não encontrado"}, 404)
                return
            self._send_bytes(
                target.read_bytes(),
                "image/png",
                {"Content-Disposition": f'attachment; filename="{fname}"'},
            )
            return

        self._send_json({"error": "Rota não encontrada"}, 404)

    def do_POST(self) -> None:
        if not self._host_allowed():
            self._send_json({"error": "Host não permitido"}, 403)
            return

        path = urllib.parse.urlparse(self.path).path
        UPLOADS_DIR.mkdir(parents=True, exist_ok=True)
        OUTPUTS_DIR.mkdir(parents=True, exist_ok=True)

        if path == "/api/upload":
            try:
                raw_name = urllib.parse.unquote(self.headers.get("X-Filename", "file.tif"))
                fname = _sanitize_name(raw_name)
                if not fname.lower().endswith((".tif", ".tiff", ".png", ".jpg", ".jpeg", ".webp")):
                    self._send_json({"error": "Use arquivos .tif, .tiff, .png, .jpg ou .webp"}, 400)
                    return
                length = int(self.headers.get("Content-Length", "0") or 0)
                if length <= 0 or length > MAX_UPLOAD_BYTES:
                    self._send_json({"error": "Tamanho de arquivo inválido"}, 400)
                    return
                dest = UPLOADS_DIR / f"{int(time.time() * 1000)}_{secrets.token_hex(3)}_{fname}"
                rem = length
                with open(dest, "wb") as fh:
                    while rem > 0:
                        chunk = self.rfile.read(min(1024 * 1024, rem))
                        if not chunk:
                            break
                        fh.write(chunk)
                        rem -= len(chunk)
                if rem > 0:
                    dest.unlink(missing_ok=True)
                    self._send_json({"error": "Upload incompleto"}, 400)
                    return

                dims = {}
                try:
                    if dest.suffix.lower() in (".tif", ".tiff"):
                        import rasterio
                        with rasterio.open(dest) as ds:
                            dims = {"width": ds.width, "height": ds.height}
                    else:
                        with Image.open(dest) as im:
                            dims = {"width": im.width, "height": im.height}
                except Exception:
                    pass

                self._send_json({
                    "path": str(dest),
                    "name": fname,
                    "bytes": dest.stat().st_size,
                    **dims,
                })
            except Exception as exc:  # noqa: BLE001
                self._send_json({"error": str(exc)}, 400)
            return

        if path == "/api/preview":
            try:
                body = self._read_json()
                spec = parse_spec(body)
                with self._render_lock:
                    res = self.engine.render(spec, fmt="jpg", fast_compress=True, use_cache=True)
                assert res.image_bytes is not None
                ctype = "image/png" if spec.floor.mode == "transparent" else "image/jpeg"
                self._send_bytes(
                    res.image_bytes,
                    ctype,
                    {
                        "X-Render-Ms": str(res.total_ms),
                        "X-Render-Width": str(res.width),
                        "X-Render-Height": str(res.height),
                        "X-Render-Exag": str(res.exaggeration),
                        "X-Render-Hits": ",".join(res.cache_hits),
                    },
                )
            except Exception as exc:  # noqa: BLE001
                self._send_json({"error": str(exc)}, 400)
            return

        if path == "/api/render":
            try:
                body = self._read_json()
                spec = parse_spec(body)
                fname = f"toporender_{spec.preset}_{spec.render.long_side}px_{int(time.time())}.png"
                out_file = OUTPUTS_DIR / fname
                with self._render_lock:
                    res = self.engine.render(spec, save_to=out_file, fmt="png", use_cache=True)
                self._send_json({
                    "url": f"/api/files/{fname}",
                    "filename": fname,
                    "width": res.width,
                    "height": res.height,
                    "exaggeration": res.exaggeration,
                    "bytes": out_file.stat().st_size,
                    "total_ms": res.total_ms,
                    "timings_ms": res.timings_ms,
                    "cache_hits": res.cache_hits,
                })
            except Exception as exc:  # noqa: BLE001
                self._send_json({"error": str(exc)}, 400)
            return

        self._send_json({"error": "Rota não encontrada"}, 404)


def run_studio(host: str = "127.0.0.1", port: int = 8765, open_browser: bool = True) -> None:
    """Start the local TopoRender Studio server."""
    print(f"TopoRender {VERSION} — aquecendo kernels Numba...", flush=True)
    t0 = time.perf_counter()
    RenderEngine.warmup()
    print(f"Kernels prontos em {(time.perf_counter() - t0) * 1000:.0f} ms.", flush=True)

    srv = ThreadingHTTPServer((host, port), _StudioHandler)
    url = f"http://{host}:{port}"
    print(f"TopoRender Studio rodando em {url} (Ctrl+C para encerrar)", flush=True)
    if open_browser:
        threading.Timer(0.4, lambda: webbrowser.open(url)).start()
    try:
        srv.serve_forever()
    except KeyboardInterrupt:
        print("\nEncerrando TopoRender Studio.")
    finally:
        srv.server_close()
