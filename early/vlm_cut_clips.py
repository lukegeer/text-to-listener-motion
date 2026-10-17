"""Cut clips.csv from video/ with PyAV (the GPU machine's ffmpeg cannot decode h264): 480p, 15 fps, 0.5 s pad."""
import csv, sys, av
from pathlib import Path
d = Path(sys.argv[1]); (d / "clips").mkdir(exist_ok=True)
rows = list(csv.DictReader(open(d / "clips.csv")))
by = {}
for r in rows: by.setdefault(r["file_id"], []).append(r)
codec = "libx264"
for fid, rs in by.items():
    for r in rs:
        s = max(0.0, float(r["start_s"]) - 0.5); e = float(r["end_s"]) + 0.5
        name = f'{r["kind"]}_{r["unit"]}.mp4'
        cin = av.open(str(d / "video" / f"{fid}.mp4")); vin = cin.streams.video[0]
        cin.seek(int(s / float(vin.time_base)), stream=vin, backward=True, any_frame=False)
        out = av.open(str(d / "clips" / name), "w"); 
        try:
            vo = out.add_stream(codec, rate=15)
        except Exception:
            codec = "mpeg4"; vo = out.add_stream(codec, rate=15)
        vo.pix_fmt = "yuv420p"; vo.height = 480; vo.width = int(round(vin.codec_context.width * 480 / vin.codec_context.height / 2) * 2); nxt = s; n = 0
        for f in cin.decode(vin):
            t = float(f.pts * vin.time_base)
            if t < nxt: continue
            if t > e: break
            img = f.reformat(width=vo.width, height=vo.height, format="yuv420p"); img.pts = n
            for p in vo.encode(img): out.mux(p)
            n += 1; nxt += 1 / 15
        for p in vo.encode(): out.mux(p)
        out.close(); cin.close(); print(name, n, "frames", codec, flush=True)
