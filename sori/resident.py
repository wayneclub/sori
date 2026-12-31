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
from .errors import SoriError

DEFAULT_PORT = 18765
DEFAULT_IDLE_TIMEOUT_S = 900


def _check_port(port):
    if not isinstance(port, int) or isinstance(port, bool) \
            or not (1 <= port <= 65535):
        raise SoriError(f"port must be an integer in [1, 65535], "
                        f"got {port!r}")
    return port


def _check_idle(idle_timeout_s):
    import math
    if not isinstance(idle_timeout_s, (int, float)) \
            or isinstance(idle_timeout_s, bool) \
            or not math.isfinite(idle_timeout_s) or idle_timeout_s < 0:
        raise SoriError(f"idle_timeout_s must be a number >= 0, "
                        f"got {idle_timeout_s!r}")
    return idle_timeout_s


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

        def sig(rel):
            # path alone is not enough: retraining overwrites the same
            # weights filename, and a resident server keyed only by
            # path would keep serving the old voice forever
            p = layout.resolve(rel)
            try:
                st = p.stat()
                return (str(p), st.st_size, st.st_mtime_ns)
            except OSError:
                return (str(p), None, None)
        return (str(cfg["paths"]["gptsovits_dir"]),
                sig(g["s1_weights"]), sig(g["s2_weights"]), device)

    def generate(self, cfg, layout, text, language, device=None):
        """Return (sr, samples, stats). Reloads only on weight change.

        Thread-safe: concurrent calls serialize on the engine lock
        (one model, one render at a time); a failed load/render
        leaves the previously loaded model usable."""
        if not isinstance(text, str) or not text.strip():
            raise SoriError("generate text must be non-empty")
        if not isinstance(language, str) or not language:
            raise SoriError(f"language is required, got {language!r}")
        device = device or cfg["generation"]["device"]
        if device not in ("cpu", "cuda"):
            raise SoriError(f"device must be 'cpu' or 'cuda', "
                            f"got {device!r}")
        with self.lock:
            key = self.key_for(cfg, layout, device)
            load_s = 0.0
            loaded = False
            if key != self._key:
                t0 = time.time()
                loader = self._loader or self._default_loader
                self._tts = loader(cfg, layout, device)
                self._key = key
                self.loads += 1
                loaded = True
                load_s = time.time() - t0
            t0 = time.time()
            renderer = self._renderer or self._default_renderer
            sr, y = renderer(cfg, layout, self._tts, text, language)
            return sr, y, {"load_s": round(load_s, 2),
                           "gen_s": round(time.time() - t0, 2),
                           "loads": self.loads,
                           "resident": not loaded}


def _handle(engine, req):
    from .config import load_character
    from .evaluate import _save_output
    from .state import State
    if not isinstance(req, dict):
        raise SoriError(f"request must be a JSON object, got {req!r}")
    for field in ("character", "text", "output"):
        if not req.get(field):
            raise SoriError(f"request missing required field {field!r}")
        if not isinstance(req[field], str):
            raise SoriError(f"request field {field!r} must be a string, "
                            f"got {req[field]!r}")
    if not req["text"].strip():
        raise SoriError("request field 'text' must be non-empty")
    for field in ("language", "device"):
        if req.get(field) is not None \
                and (not isinstance(req[field], str)
                     or not req[field]):
            raise SoriError(f"request field {field!r} must be a "
                            f"non-empty string, got {req[field]!r}")
    if req.get("force") is not None \
            and not isinstance(req["force"], bool):
        # bool("false") is True: a string force would bypass the
        # approval stage check
        raise SoriError(f"request field 'force' must be true/false, "
                        f"got {req['force']!r}")
    if req.get("device") not in (None, "cpu", "cuda"):
        raise SoriError(f"device must be 'cpu' or 'cuda', "
                        f"got {req['device']!r}")
    cfg, layout = load_character(req["character"])
    State(layout).require("generate", force=req.get("force") or False)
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
    Replies one JSON line. {"ping":true} -> {"ok":true,"pong":true,
    "root":<workspace>} (root lets clients detect a server started
    from a different workspace). {"shutdown":true} stops gracefully:
    in-flight generations finish first.
    Exits after idle_timeout_s without a request (0 = never; ping
    does not reset the timer).

    Each connection runs on its own thread, so ping/shutdown answer
    while a generation is running and a client that connects but
    never sends a line cannot wedge the server; generations
    themselves serialize on the engine lock."""
    from .config import workspace_root
    _check_port(port)
    _check_idle(idle_timeout_s)
    engine = engine or ResidentEngine()
    handler = handler or (lambda req: _handle(engine, req))
    srv = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
    srv.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
    try:
        srv.bind(("127.0.0.1", port))
    except OSError as e:
        srv.close()
        raise SoriError(f"cannot listen on 127.0.0.1:{port}: {e} "
                        f"(another resident server already running? "
                        f"stop it with: sori serve --stop --port {port})")
    srv.listen(16)
    srv.settimeout(0.5)
    print(f"sori serve listening on 127.0.0.1:{port} "
          f"(idle timeout {idle_timeout_s}s)", flush=True)
    state = {"last": time.time(), "active": 0, "shutdown": False}
    cond = threading.Condition()

    def reply(conn, resp):
        try:
            payload = (json.dumps(resp) + "\n").encode("utf-8")
        except (TypeError, ValueError):
            # a non-serializable handler reply used to kill the
            # whole server in the send path
            payload = b'{"ok": false, "error": "internal: reply ' \
                      b'not JSON serializable"}\n'
        try:
            conn.sendall(payload)
        except OSError:
            pass  # client went away; keep serving

    def handle_conn(conn):
        with conn:
            # the request line itself arrives immediately; 30 s is
            # generous and bounds a silent/partial-line client
            conn.settimeout(30)
            try:
                data = b""
                while b"\n" not in data:
                    chunk = conn.recv(65536)
                    if not chunk:
                        break
                    data += chunk
                    if len(data) > 1_000_000:  # capped JSON line
                        raise SoriError("request too large (>1 MB)")
                line = data.split(b"\n", 1)[0]
                req = json.loads(line.decode("utf-8"))
                if not isinstance(req, dict):
                    raise SoriError("request must be a JSON object")
                if req.get("ping") is True:
                    reply(conn, {"ok": True, "pong": True,
                                 "root": str(workspace_root())})
                    return  # ping does not reset the idle timer
                if req.get("shutdown") is True:
                    reply(conn, {"ok": True, "shutdown": True})
                    with cond:
                        state["shutdown"] = True
                        cond.notify_all()
                    return
                with cond:
                    state["active"] += 1
                    state["last"] = time.time()
                try:
                    resp = handler(req)
                finally:
                    with cond:
                        state["active"] -= 1
                        state["last"] = time.time()
                        cond.notify_all()
                if not isinstance(resp, dict):
                    resp = {"ok": False,
                            "error": f"handler reply is not an "
                                     f"object: {resp!r}"}
                reply(conn, resp)
            except Exception as e:  # report, keep serving
                tb = traceback.format_exc(limit=5)
                print(tb, flush=True)
                reply(conn, {"ok": False,
                             "error": f"{type(e).__name__}: {e}",
                             "traceback": tb[-2000:]})

    try:
        while True:
            with cond:
                if state["shutdown"] and state["active"] == 0:
                    print("shutdown requested; exiting", flush=True)
                    return 0
                idle_for = time.time() - state["last"]
                if idle_timeout_s and state["active"] == 0 \
                        and not state["shutdown"] \
                        and idle_for > idle_timeout_s:
                    print("idle timeout; exiting", flush=True)
                    return 0
            try:
                conn, _ = srv.accept()
            except socket.timeout:
                continue
            except OSError:
                if state["shutdown"]:
                    continue
                raise
            threading.Thread(target=handle_conn, args=(conn,),
                             daemon=True).start()
    finally:
        srv.close()

def request(req, port=DEFAULT_PORT, timeout=600):
    """One JSON-lines request. Connection errors stay OSError (callers
    probe with them); a malformed reply is a SoriError."""
    _check_port(port)
    import math
    if not isinstance(timeout, (int, float)) \
            or isinstance(timeout, bool) \
            or not math.isfinite(timeout) or timeout <= 0:
        raise SoriError(f"timeout must be a positive number, "
                        f"got {timeout!r}")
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
    if not data.strip():
        raise SoriError(f"resident server on port {port} closed the "
                        f"connection without replying (crashed? run "
                        f"`sori serve --port {port}` to see the error)")
    try:
        resp = json.loads(data.decode("utf-8"))
    except (ValueError, UnicodeDecodeError):
        raise SoriError(f"port {port} answered with non-JSON data; "
                        f"it is probably not a sori resident server")
    if not isinstance(resp, dict):
        raise SoriError(f"resident server reply is not a JSON object: "
                        f"{resp!r}")
    return resp


def ensure_server(port=DEFAULT_PORT,
                  idle_timeout_s=DEFAULT_IDLE_TIMEOUT_S, wait_s=30):
    """Start `sori serve` detached if nothing answers on the port."""
    _check_port(port)
    _check_idle(idle_timeout_s)  # else the spawned server dies at once
    import math
    if not isinstance(wait_s, (int, float)) \
            or isinstance(wait_s, bool) \
            or not math.isfinite(wait_s) or wait_s <= 0:
        # wait_s=nan spawned a server then immediately gave up on
        # it, leaking a resident process nobody tracked
        raise SoriError(f"wait_s must be positive, got {wait_s!r}")
    from .config import workspace_root
    root = str(workspace_root())

    def _pong_ok(resp):
        if not resp.get("pong"):
            return False
        if resp.get("root") != root:
            raise SoriError(
                f"resident server on port {port} serves a different "
                f"workspace ({resp.get('root')!r} != {root!r}); stop "
                f"it (sori serve --stop --port {port}) or choose "
                f"another --port")
        return True

    try:
        if _pong_ok(request({"ping": True}, port=port, timeout=2)):
            return False
        raise SoriError(f"port {port} answers but is not a sori "
                        f"resident server; choose another --port")
    except TimeoutError:
        # connected but no pong (ping answers even while a
        # generation runs, so this is wedged or not sori): spawning
        # a second server on the same port would just fail to bind
        raise SoriError(f"resident server on port {port} is not "
                        f"answering ping; stop it: "
                        f"sori serve --stop --port {port}")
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
    import os
    env = {**os.environ, "SORI_HOME": root}
    proc = subprocess.Popen(
        [sys.executable, "-m", "sori", "serve", "--port", str(port),
         "--idle-timeout", str(idle_timeout_s)],
        stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
        stdin=subprocess.DEVNULL, env=env,
        cwd=root, **kwargs)
    deadline = time.time() + wait_s
    while time.time() < deadline:
        try:
            if _pong_ok(request({"ping": True}, port=port,
                                timeout=2)):
                return True
        except OSError:
            if proc.poll() is not None:
                break  # spawned server died; do not wait out the clock
            time.sleep(0.3)
    raise SoriError(f"resident server did not start on port {port}; "
                    f"run `sori serve --port {port}` to see the error")


def stop_server(port=DEFAULT_PORT):
    """Ask a running resident server to exit. True if it answered."""
    _check_port(port)
    try:
        return bool(request({"shutdown": True}, port=port,
                            timeout=5).get("shutdown"))
    except OSError:
        return False
