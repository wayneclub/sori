"""Resident generation: keep the TTS model loaded between requests.

Cold generation pays model load every time (measured 17-19 s on CPU).
`sori serve` keeps one engine in memory and answers JSON-lines requests
on localhost; `sori generate --resident` talks to it, starting it in
the background if needed. The server exits after an idle timeout so it
does not hold RAM forever. Switching character reuses the loaded model
when weights are identical and reloads only when they differ.
"""
import json
import socket
import subprocess
import sys
import threading
import time
import traceback
from pathlib import Path

from .errors import SoriError

DEFAULT_PORT = 18765
DEFAULT_IDLE_TIMEOUT_S = 900


class ResidentEngine:
    """Caches one loaded TTS model keyed by (dir, s1, s2, device)."""

    def __init__(self, loader=None, renderer=None):
        self._loader = loader          # (cfg, layout, device) -> tts
        self._renderer = renderer      # (cfg, layout, tts, text, lang) -> (sr, y)
        self._key = None
        self._tts = None
        self.loads = 0
        self.lock = threading.Lock()

    def _default_loader(self, cfg, layout, device):
        from .evaluate import _load
        g = cfg["generation"]
        return _load(cfg, layout, g["s1_weights"], g["s2_weights"], device)

    def _default_renderer(self, cfg, layout, tts, text, lang):
        from .evaluate import _render
        return _render(cfg, layout, tts, text, lang)

    def key_for(self, cfg, layout, device):
        g = cfg["generation"]
        return (str(cfg["paths"]["gptsovits_dir"]),
                str(layout.resolve(g["s1_weights"])),
                str(layout.resolve(g["s2_weights"])), device)

    def generate(self, cfg, layout, text, language, device=None):
        """Return (sr, samples, stats). Reloads only on weight change."""
        device = device or cfg["generation"]["device"]
        with self.lock:
            key = self.key_for(cfg, layout, device)
            load_s = 0.0
            if key != self._key:
                t0 = time.time()
                loader = self._loader or self._default_loader
                self._tts = loader(cfg, layout, device)
                self._key = key
                self.loads += 1
                load_s = time.time() - t0
            t0 = time.time()
            renderer = self._renderer or self._default_renderer
            sr, y = renderer(cfg, layout, self._tts, text, language)
            return sr, y, {"load_s": round(load_s, 2),
                           "gen_s": round(time.time() - t0, 2),
                           "loads": self.loads,
                           "resident": load_s == 0.0}


def _handle(engine, req):
    from .config import load_character
    from .evaluate import _save_output
    from .state import State
    if not isinstance(req, dict):
        raise SoriError(f"request must be a JSON object, got {req!r}")
    for field in ("character", "text", "output"):
        if not req.get(field):
            raise SoriError(f"request missing required field {field!r}")
    cfg, layout = load_character(req["character"])
    State(layout).require("generate", force=bool(req.get("force")))
    sr, y, stats = engine.generate(cfg, layout, req["text"],
                                   req.get("language", "ko"),
                                   device=req.get("device"))
    _save_output(req["output"], sr, y)
    return {"ok": True, "output": req["output"],
            "duration_s": round(len(y) / sr, 2), **stats}


def serve(port=DEFAULT_PORT, idle_timeout_s=DEFAULT_IDLE_TIMEOUT_S,
          engine=None, handler=None):
    """Foreground JSON-lines server on 127.0.0.1. One request per line:
    {"character","text","language","output","device"?,"force"?}
    Replies one JSON line. {"ping":true} -> {"ok":true,"pong":true}.
    Exits after idle_timeout_s without a request (0 = never)."""
    engine = engine or ResidentEngine()
    handler = handler or (lambda req: _handle(engine, req))
    srv = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
    srv.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
    srv.bind(("127.0.0.1", port))
    srv.listen(5)
    srv.settimeout(1.0)
    print(f"sori serve listening on 127.0.0.1:{port} "
          f"(idle timeout {idle_timeout_s}s)", flush=True)
    last = time.time()
    try:
        while True:
            try:
                conn, _ = srv.accept()
            except socket.timeout:
                if idle_timeout_s and time.time() - last > idle_timeout_s:
                    print("idle timeout; exiting", flush=True)
                    return 0
                continue
            with conn:
                conn.settimeout(600)  # a silent client must not wedge us
                try:
                    data = b""
                    while not data.endswith(b"\n"):
                        chunk = conn.recv(65536)
                        if not chunk:
                            break
                        data += chunk
                        if len(data) > 1_000_000:  # capped JSON line
                            raise SoriError("request too large (>1 MB)")
                    req = json.loads(data.decode("utf-8"))
                    if not isinstance(req, dict):
                        raise SoriError("request must be a JSON object")
                    if req.get("ping"):
                        resp = {"ok": True, "pong": True}
                        # ping does not reset the idle timer
                    elif req.get("shutdown"):
                        conn.sendall(b'{"ok": true, "shutdown": true}\n')
                        print("shutdown requested; exiting", flush=True)
                        return 0
                    else:
                        last = time.time()
                        resp = handler(req)
                        last = time.time()
                except Exception as e:  # report, keep serving
                    tb = traceback.format_exc(limit=5)
                    print(tb, flush=True)
                    resp = {"ok": False,
                            "error": f"{type(e).__name__}: {e}",
                            "traceback": tb[-2000:]}
                conn.sendall((json.dumps(resp) + "\n").encode("utf-8"))
    finally:
        srv.close()


def request(req, port=DEFAULT_PORT, timeout=600):
    with socket.create_connection(("127.0.0.1", port),
                                  timeout=timeout) as s:
        s.sendall((json.dumps(req) + "\n").encode("utf-8"))
        data = b""
        while not data.endswith(b"\n"):
            chunk = s.recv(65536)
            if not chunk:
                break
            data += chunk
            if len(data) > 1_000_000:
                raise SoriError("resident response too large (>1 MB)")
    return json.loads(data.decode("utf-8"))


def ensure_server(port=DEFAULT_PORT,
                  idle_timeout_s=DEFAULT_IDLE_TIMEOUT_S, wait_s=30):
    """Start `sori serve` detached if nothing answers on the port."""
    try:
        if request({"ping": True}, port=port, timeout=2).get("pong"):
            return False
    except OSError:
        pass
    kwargs = {}
    if sys.platform == "win32":
        # DETACHED_PROCESS so the server survives the launching
        # console/SSH session ending (CREATE_NEW_PROCESS_GROUP alone
        # was killed with the session on the training PC)
        kwargs["creationflags"] = (subprocess.DETACHED_PROCESS
                                   | subprocess.CREATE_NEW_PROCESS_GROUP)
    else:
        kwargs["start_new_session"] = True
    subprocess.Popen(
        [sys.executable, "-m", "sori", "serve", "--port", str(port),
         "--idle-timeout", str(idle_timeout_s)],
        stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
        stdin=subprocess.DEVNULL,
        cwd=str(Path(__file__).resolve().parent.parent), **kwargs)
    deadline = time.time() + wait_s
    while time.time() < deadline:
        try:
            if request({"ping": True}, port=port, timeout=2).get("pong"):
                return True
        except OSError:
            time.sleep(0.3)
    raise SoriError(f"resident server did not start on port {port}; "
                    f"run `sori serve --port {port}` to see the error")


def stop_server(port=DEFAULT_PORT):
    """Ask a running resident server to exit. True if it answered."""
    try:
        return bool(request({"shutdown": True}, port=port,
                            timeout=5).get("shutdown"))
    except OSError:
        return False
