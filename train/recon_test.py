"""Push Seamless 10 s SMPL-X chunks (EMAGE npz layout) through AMUSE's frozen motion VAE, encode mu -> decode,
save the reconstruction in the same layout (*_rec.npz) and print per-chunk fidelity numbers.
Run from hf/amuse-lpdm with the amuse conda env, CPU only."""
import sys, json, numpy as np, torch
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent))
import infer_npz as I
from scipy.spatial.transform import Rotation as R
from scipy.signal import find_peaks

torch.set_num_threads(8)
_load = torch.load  # checkpoints were saved on CUDA; keep the GPU untouched
torch.load = lambda *a, **k: _load(*a, **{**k, "map_location": "cpu"})
repo = I.resolve_repo_root(Path(I.__file__).resolve(), None)
cfg = I.load_config(repo, "base_new.json")
lpdm_dir = I.locate_checkpoint_dir(repo, cfg["TRAIN_PARAM"]["latent_diffusion"]["pretrained_lpdm"], I.is_lpdm_checkpoint_dir, "lpdm")
audio_dir = I.locate_checkpoint_dir(Path(sys.argv[1]).resolve(), cfg["TRAIN_PARAM"]["latent_diffusion"]["pretrained_ast"], I.is_audio_checkpoint_dir, "audio")
cfg["TRAIN_PARAM"]["latent_diffusion"]["pretrained_lpdm"] = lpdm_dir.name
cfg["TRAIN_PARAM"]["latent_diffusion"]["pretrained_ast"] = audio_dir.name
out_dir = Path(sys.argv[2]).resolve(); out_dir.mkdir(parents=True, exist_ok=True)
proc = I.prepare_runtime_root(repo, lpdm_dir, audio_dir, out_dir / ".amuse_runtime")
dev = torch.device("cpu")
model, _ = I.build_model(repo, cfg, proc, dev)
vae = model.pretrained_vae.vae_base_arch
sys.path.insert(0, str(repo)); import pytorch3d.transforms as p3d

HEAD, NECK = 15, 12  # SMPL-X joint indices
def ang_speed(aa):  # aa [T,3] axis-angle -> deg/frame between consecutive frames
    r = R.from_rotvec(aa); d = r[1:] * r[:-1].inv(); return np.degrees(d.magnitude())
def hf_energy(x, fps=30, cut=1.0):  # fraction of variance above `cut` Hz
    x = x - x.mean(); F = np.abs(np.fft.rfft(x)) ** 2; f = np.fft.rfftfreq(len(x), 1 / fps)
    return float(F[f > cut].sum() / max(F.sum(), 1e-9))

rows = []
for p in sorted(Path(sys.argv[3]).glob("*_gt.npz")):
    d = np.load(p, allow_pickle=True); T = d["poses"].shape[0]
    aa = torch.from_numpy(d["poses"].reshape(T, 55, 3)).float()
    tr = torch.from_numpy(d["trans"]).float()
    rot6 = p3d.matrix_to_rotation_6d(p3d.axis_angle_to_matrix(aa)).reshape(T, 330)
    feats = torch.cat([rot6, tr], -1)[None]
    with torch.no_grad():
        z, dist = vae.encode(features=feats, lengths=[T])
        rec = vae.decode(z=dist.loc, lengths=[T])  # deterministic: use the mean latent
    if rec.shape[0] != 1: rec = rec.permute(1, 0, 2)
    rec = rec[0]
    aa_rec = p3d.matrix_to_axis_angle(p3d.rotation_6d_to_matrix(rec[:, :330].reshape(T, 55, 6))).numpy()
    tr_rec = rec[:, 330:].numpy()
    np.savez(out_dir / p.name.replace("_gt.npz", "_rec.npz"), betas=d["betas"], poses=aa_rec.reshape(T, 165).astype(np.float32),
             expressions=d["expressions"], trans=d["trans"], model=d["model"], gender=d["gender"], mocap_frame_rate=30)
    g = d["poses"].reshape(T, 55, 3)
    # per-joint geodesic error, body joints 0..21 only (hands are tiny, jaw/eyes zero in Seamless)
    err = np.degrees((R.from_rotvec(g[:, :22].reshape(-1, 3)) * R.from_rotvec(aa_rec[:, :22].reshape(-1, 3)).inv()).magnitude()).reshape(T, 22)
    hs_g, hs_r = ang_speed(g[:, HEAD]) + ang_speed(g[:, NECK]), ang_speed(aa_rec[:, HEAD]) + ang_speed(aa_rec[:, NECK])
    body_g = np.mean([ang_speed(g[:, j]) for j in range(1, 22)], 0); body_r = np.mean([ang_speed(aa_rec[:, j]) for j in range(1, 22)], 0)
    pk_g, _ = find_peaks(hs_g, height=hs_g.mean() + hs_g.std(), distance=8); pk_r, _ = find_peaks(hs_r, height=hs_g.mean() + hs_g.std(), distance=8)
    # how many real head peaks have a reconstructed peak within 5 frames (167 ms)
    hit = sum(any(abs(a - b) <= 5 for b in pk_r) for a in pk_g)
    rows.append(dict(clip=p.stem.replace("_gt", ""), body_err_deg=float(err.mean()), head_err_deg=float(err[:, [12, 15]].mean()),
        head_speed_corr=float(np.corrcoef(hs_g, hs_r)[0, 1]), head_speed_ratio=float(hs_r.mean() / max(hs_g.mean(), 1e-9)),
        body_speed_ratio=float(body_r.mean() / max(body_g.mean(), 1e-9)), head_hf_gt=hf_energy(hs_g), head_hf_rec=hf_energy(hs_r),
        head_peaks_gt=int(len(pk_g)), head_peaks_rec=int(len(pk_r)), head_peaks_hit=int(hit), trans_err_m=float(np.abs(tr_rec - d["trans"]).mean())))
    print(json.dumps(rows[-1]), flush=True)
json.dump(rows, open(out_dir / "recon_metrics.json", "w"), indent=1)
print("ALL_DONE")
