"""Render an EMAGE-layout SMPL-X npz to a silent 480x720 mesh mp4 with PantoMatrix fast_render (no audio; muxed later)."""
import sys, os, shutil, numpy as np, torch, smplx
DEV = os.environ.get("DEVICE", "cuda")  # DEVICE=cpu keeps the GPU untouched
P = os.path.expanduser(os.environ.get("PANTOMATRIX", "~/PantoMatrix"))  # EMAGE's PantoMatrix checkout
sys.path.insert(0, P)
from emage_utils import fast_render
fast_render.args.update(render_video_width=960, render_video_height=1440)
import subprocess
def _conv(input_pattern, output_file, framerate=30):  # the GPU machine's ffmpeg has no libx264; use nvenc, mpeg4 fallback
    for enc in ("h264_nvenc", "mpeg4"):
        r = subprocess.run(["ffmpeg", "-loglevel", "error", "-framerate", str(framerate), "-i", input_pattern, "-c:v", enc, "-pix_fmt", "yuv420p", "-cq", "18", "-b:v", "0", "-preset", "p5", output_file, "-y"])
        if r.returncode == 0: return
    raise RuntimeError("ffmpeg failed")
fast_render.convert_img_to_mp4 = _conv
M = P + "/emage_evaltools/smplx_models/"
faces = np.load(M + "smplx/SMPLX_NEUTRAL_2020.npz", allow_pickle=True)["f"]
model = smplx.create(M, model_type="smplx", gender="NEUTRAL_2020", use_face_contour=False, num_betas=300, num_expression_coeffs=100, ext="npz", use_pca=False).to(DEV)
for p in sys.argv[1:]:
    d = np.load(p, allow_pickle=True); n = d["poses"].shape[0]
    pose = torch.from_numpy(d["poses"][:n]).float().to(DEV); beta = torch.from_numpy(d["betas"]).float().to(DEV).unsqueeze(0).repeat(n, 1)
    expr = torch.from_numpy(d["expressions"][:n]).float().to(DEV); transl = torch.from_numpy(d["trans"][:1]).float().to(DEV).repeat(n, 1)
    with torch.no_grad():
        out = model(betas=beta, transl=transl, expression=expr, jaw_pose=pose[:, 66:69], global_orient=pose[:, :3], body_pose=pose[:, 3:66], left_hand_pose=pose[:, 75:120], right_hand_pose=pose[:, 120:165], leye_pose=pose[:, 69:72], reye_pose=pose[:, 72:75], return_verts=True)
    V = out["vertices"].cpu().numpy()
    tmp = p + "_frames"; os.makedirs(tmp, exist_ok=True)
    sfile = fast_render.generate_silent_videos_no_gt(n, V, faces, tmp)
    shutil.move(sfile, p.replace(".npz", ".mp4")); shutil.rmtree(tmp, ignore_errors=True)
    print("rendered", p.replace(".npz", ".mp4"), n, "frames", flush=True)
