"""The Mac side of the typing demo. The demo server listens on the GPU machine's localhost only, so this page server on the
Mac's localhost passes every request to demo_type.py on the GPU machine through one ssh command (curl on the GPU machine, the status code appended to the body).
    uv run demo/demo_page.py     then open http://localhost:8899"""
import subprocess
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
class Relay(BaseHTTPRequestHandler):
    def relay(s, post):
        if not all(c.isalnum() or c in "/._" for c in s.path): return s.send_error(404)  # the path goes into a shell command on the GPU machine
        r = subprocess.run(["ssh", "-o", "ConnectTimeout=30", "gpu", "curl -s -m 600 -w %{http_code} " + ("-X POST --data-binary @- " if post else "") + "http://localhost:8765" + s.path],
                           input=s.rfile.read(int(s.headers["Content-Length"])) if post else b"", capture_output=True)
        out, code = r.stdout[:-3], int(r.stdout[-3:] or 0)
        if code < 100: out, code = b"The demo on the GPU machine does not answer (" + r.stderr[-200:] + b"). Start it on the GPU machine: (setsid nohup bash $HOME/backbone/amuse_ft/demo_type.sh > $HOME/backbone/amuse_ft/demo_type.out 2>&1 < /dev/null &)", 502
        s.send_response(code); s.send_header("Content-Type", "video/mp4" if s.path.endswith(".mp4") else "text/html" if s.path == "/" else "application/json")
        s.send_header("Content-Length", str(len(out))); s.end_headers(); s.wfile.write(out)
    def do_GET(s): s.relay(False)
    def do_POST(s): s.relay(True)
print("open http://localhost:8899", flush=True); ThreadingHTTPServer(("127.0.0.1", 8899), Relay).serve_forever()
