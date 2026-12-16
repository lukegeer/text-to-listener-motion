# ruff: noqa: F821  (names come from persona_steps.py executed below)
"""The typing demo: a page where a typed description of a listener becomes four clips. The text model reads the description into dials,
the plan generators and the diffuser generate on the partner audio of four held-out clips with a new random draw on every press, the
clips are rendered side by side and played in the page under the dials the text model set. One request at a time; every request is a
line in AMUSE_OUT/log.jsonl and a video AMUSE_OUT/<seed>.mp4. Runs on the GPU machine from hf/amuse-lpdm in the amuse env with the env of
persona_steps.py (AMUSE_TEXT required) plus DEMO_PORT, listening on the GPU machine's localhost only, so the page is opened on the Mac through demo_page.py, which passes each request on in an ssh command.
Launcher: ~/backbone/amuse_ft/demo_type.sh.
    check, on the GPU machine: curl -X POST --data "A calm listener." http://localhost:8765/gen     prints the dials and the video's path"""
import json, os, shutil, subprocess, time, traceback
from http.server import BaseHTTPRequestHandler, HTTPServer
from pathlib import Path
exec(compile(open(Path(__file__).resolve().parents[1] / "demo" / "persona_steps.py").read().split('dump(OUT / "real"')[0], "persona_steps_head", "exec"))  # data, model, text model, gen, dump
MUL = np.array([eval(os.environ.get("AMUSE_MUL", "{}")).get(n, 1) for n in DIAL_NAMES], np.float32); N = 4
idx = np.sort(idx)[::len(idx) // N][:N]; full = poses[idx].astype(np.float32)  # four of the 16 standard held-out clips; dump reads idx
def run(text):
    t0 = time.time(); seed = int(t0) % 100000; job = OUT / str(seed)
    with torch.no_grad():
        d = enc([text]).cpu().numpy()[0] * MUL; torch.manual_seed(seed); z, _ = gen(idx, d[None]); dump(job, "gen", to_aa(z, full))
    clips = sorted(job.glob("*_gen.npz"))
    subprocess.run([str(H / "miniconda3/envs/emage/bin/python"), str(Path(__file__).resolve().parent / "render_npz_hq.py"), *map(str, clips)], env=dict(os.environ, DEVICE="cpu", PYOPENGL_PLATFORM="egl"), check=True, capture_output=True, text=True)
    fc = "".join("[%d:v]scale=480:720[v%d];" % (i, i) for i in range(N)) + "".join("[v%d]" % i for i in range(N)) + "hstack=inputs=%d" % N
    subprocess.run(["ffmpeg", "-loglevel", "error", "-y", *[x for c in clips for x in ("-i", str(c.with_suffix(".mp4")))], "-filter_complex", fc, "-c:v", "h264_nvenc", "-pix_fmt", "yuv420p", "-cq", "20", "-b:v", "0", str(OUT / f"{seed}.mp4")], check=True, capture_output=True, text=True)
    shutil.rmtree(job)
    r = dict(text=text, seed=seed, video=f"/{seed}.mp4", secs=round(time.time() - t0), dials=", ".join("%s %+.1f" % (n.replace("_", " "), v) for n, v in zip(DIAL_NAMES, d) if abs(v) >= 0.5) or "none past 0.5, an average listener")
    open(OUT / "log.jsonl", "a").write(json.dumps(r) + "\n"); return r
PAGE = """<!doctype html><meta charset=utf-8><meta name=viewport content="width=device-width"><title>Listener demo</title>
<style>body{font:16px system-ui;max-width:1200px;margin:2em auto;padding:0 1em}textarea{width:100%;box-sizing:border-box;font:inherit}video{width:100%}small{color:#777}button{font:inherit;padding:.3em 1em}</style>
<h2>Describe a listener</h2>
<textarea id=t rows=3>A restless, fidgety listener. The hands never settle. Few nods.</textarea>
<p><button id=b onclick="go()">Generate</button> <span id=s></span></p>
<p><small>Four clips of one description, each listening to a different partner. Press again for a new draw.</small></p><div id=o></div>
<script>
async function go(){const t=document.getElementById('t').value,b=document.getElementById('b'),s=document.getElementById('s'),t0=Date.now();b.disabled=true
const tick=setInterval(()=>s.textContent='generating and rendering, '+Math.round((Date.now()-t0)/1000)+' s',500)
try{const q=await fetch('/gen',{method:'POST',body:t});if(!q.ok)throw await q.text();const r=await q.json(),v=URL.createObjectURL(await(await fetch(r.video)).blob())
const d=document.createElement('div');d.innerHTML='<hr><p><b></b><br><small></small></p><video controls loop autoplay muted playsinline></video>'
d.querySelector('b').textContent=r.text;d.querySelector('small').textContent='dials the text model set (0 is average, in standard deviations): '+r.dials+' | draw '+r.seed+', '+r.secs+' s'
d.querySelector('video').src=v;document.getElementById('o').prepend(d);clearInterval(tick);s.textContent=''}
catch(e){clearInterval(tick);s.textContent='failed: '+e}b.disabled=false}
</script>"""
class Handler(BaseHTTPRequestHandler):
    def out(s, code, ctype, body): s.send_response(code); s.send_header("Content-Type", ctype); s.send_header("Content-Length", str(len(body))); s.end_headers(); s.wfile.write(body)
    def do_GET(s):
        f = OUT / Path(s.path).name  # the name only, so nothing outside the demo folder is served
        if s.path == "/": s.out(200, "text/html", PAGE.encode())
        elif f.suffix == ".mp4" and f.is_file(): s.out(200, "video/mp4", f.read_bytes())
        else: s.out(404, "text/plain", b"not found")
    def do_POST(s):
        try: s.out(200, "application/json", json.dumps(run(s.rfile.read(int(s.headers["Content-Length"])).decode()[:2000].strip() or "A listener.")).encode())
        except Exception as e: s.out(500, "text/plain", (traceback.format_exc() + str(getattr(e, "stderr", "") or "")[-2000:]).encode())
PORT = int(os.environ.get("DEMO_PORT", 8765)); print("DEMO_READY http://localhost:%d" % PORT, flush=True); HTTPServer(("127.0.0.1", PORT), Handler).serve_forever()
