"""Web app server: overview, dataset replay and live webcam test (multi-user).

Usage: python3 app_server.py [--host 127.0.0.1] [--port 8800] [--model models/dms01_system.pkl]
                             [--max-sessions 8] [--idle 300]
Open http://localhost:8800/ . Browsers allow camera access only on localhost or HTTPS, so for a
public deployment put this behind an HTTPS reverse proxy (see README).

Face landmarks run in the visitor's browser; only EAR numbers reach this server, and they are
kept in memory only for the visitor's live session.
"""
import argparse
import json
import threading
import time
from functools import partial
from http.server import SimpleHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

from dms01.live import LiveSession
from dms01.pipeline import DMSSystem

ap = argparse.ArgumentParser()
ap.add_argument('--host', default='127.0.0.1')
ap.add_argument('--port', type=int, default=8800)
ap.add_argument('--model', default='models/dms01_system.pkl')
ap.add_argument('--max-sessions', type=int, default=8)
ap.add_argument('--idle', type=float, default=300, help='seconds before an inactive session is dropped')
a = ap.parse_args()
ROOT = Path(__file__).resolve().parent
SYSTEM = DMSSystem.load(ROOT / a.model)          # loaded once, shared by all sessions
SESSIONS, SEEN, LOCK = {}, {}, threading.Lock()
MAX_BODY = 2_000_000


def get_session(sid, create=True):
    with LOCK:
        s = SESSIONS.get(sid)
        if s is None and create:
            if len(SESSIONS) >= a.max_sessions:
                return None
            s = SESSIONS[sid] = LiveSession(SYSTEM)
        SEEN[sid] = time.time()
        return s


def worker():
    while True:
        t = time.time()
        with LOCK:
            for sid in [k for k, v in SEEN.items() if t - v > a.idle]:
                SESSIONS.pop(sid, None)
                SEEN.pop(sid, None)
            live = list(SESSIONS.values())
        time.sleep(5.0)          # only drops idle sessions; scoring happens on each request (see do_POST)


class Handler(SimpleHTTPRequestHandler):
    extensions_map = {**SimpleHTTPRequestHandler.extensions_map, '.mjs': 'text/javascript', '.js': 'text/javascript',
                      '.wasm': 'application/wasm', '.task': 'application/octet-stream', '.json': 'application/json'}

    def log_message(self, *args):
        pass

    def end_headers(self):
        self.send_header('X-Content-Type-Options', 'nosniff')
        self.send_header('Referrer-Policy', 'no-referrer')
        if self.path.startswith('/assets/'):
            self.send_header('Cache-Control', 'public, max-age=86400')
        super().end_headers()

    def _json(self, obj, code=200):
        b = json.dumps(obj).encode()
        self.send_response(code)
        self.send_header('Content-Type', 'application/json')
        self.send_header('Cache-Control', 'no-store')
        self.send_header('Content-Length', str(len(b)))
        self.end_headers()
        self.wfile.write(b)

    def do_GET(self):
        if self.path == '/api/health':
            with LOCK:
                n = len(SESSIONS)
            return self._json(dict(status='ok', sessions=n, max_sessions=a.max_sessions))
        return super().do_GET()

    def do_POST(self):
        n = int(self.headers.get('Content-Length', 0))
        if n > MAX_BODY:
            return self._json(dict(error='payload too large'), 413)
        try:
            body = json.loads(self.rfile.read(n) or b'{}')
            sid = str(body.get('sid', ''))[:64]
        except (ValueError, AttributeError):
            return self._json(dict(error='bad request'), 400)
        if not sid:
            return self._json(dict(error='missing session id'), 400)
        if self.path == '/api/ear':
            s = get_session(sid)
            if s is None:
                return self._json(dict(error='too many live sessions'), 503)
            samples = body.get('samples', [])
            if isinstance(samples, list):
                s.add([x for x in samples[:2000] if isinstance(x, dict) and 't' in x])
            try:
                # score the new samples now and answer with the fresh state: the browser posts every 0.5 s, and a
                # background loop once per second made the shown state up to ~1.5 s late (live test: microsleep sirens)
                state = s.infer()
            except Exception as e:  # one bad session must not stop the others
                print('inference error:', repr(e))
                state = s.state
            return self._json(state)
        if self.path == '/api/reset':
            s = get_session(sid)
            if s is None:
                return self._json(dict(error='too many live sessions'), 503)
            s.reset()
            return self._json(dict(ok=True))
        return self._json(dict(error='not found'), 404)


threading.Thread(target=worker, daemon=True).start()
srv = ThreadingHTTPServer((a.host, a.port), partial(Handler, directory=str(ROOT / 'demo')))
print(f'DMS-01 web app: http://{"localhost" if a.host in ("127.0.0.1", "0.0.0.0") else a.host}:{a.port}/  '
      f'(max {a.max_sessions} live sessions; Ctrl+C to stop)')
srv.serve_forever()
