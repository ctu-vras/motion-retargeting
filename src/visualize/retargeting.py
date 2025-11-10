#!/usr/bin/env python3
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from matplotlib.animation import FuncAnimation, PillowWriter, FFMpegWriter

from src.utils import BODY_25, BODY_25_PAIRS  # BODY_25 can be list or dict

def _kp_names_from_BODY25():
    # BODY_25 could be a dict {"MidHip": idx, ...} or a list/tuple of names
    if isinstance(BODY_25, dict):
        # keep stable order by index if provided, else by name
        try:
            # sort by index value
            names = [k for k,_ in sorted(BODY_25.items(), key=lambda kv: kv[1])]
        except Exception:
            names = list(BODY_25.keys())
    else:
        names = list(BODY_25)
    return names

def _extract_xyz_df(df: pd.DataFrame, names: list[str]) -> np.ndarray:
    """
    Returns array of shape (T, K, 3) with NaNs where missing.
    Accepts either 'Name_x' or 'BODY_25:Name_x' column styles.
    """
    T = len(df)
    K = len(names)
    arr = np.full((T, K, 3), np.nan, dtype=float)
    for k, name in enumerate(names):
        # try no prefix first
        cols = [f"{name}_x", f"{name}_y", f"{name}_z"]
        if not all(c in df.columns for c in cols):
            cols = [f"BODY_25:{name}_x", f"BODY_25:{name}_y", f"BODY_25:{name}_z"]
            if not all(c in df.columns for c in cols):
                continue  # leave as NaN if columns are absent
        sub = df[cols].to_numpy(dtype=float, copy=True)
        arr[:, k, :] = sub
    return arr

def _compute_mae_series(A: np.ndarray, B: np.ndarray) -> np.ndarray:
    """
    A, B: (T, K, 3). Returns mae per frame over all K KPs with finite pairs.
    """
    diff = A - B
    mask = np.isfinite(A).all(axis=-1) & np.isfinite(B).all(axis=-1)  # (T,K)
    # point-wise Euclidean distance
    d = np.linalg.norm(diff, axis=-1)  # (T,K)
    d[~mask] = np.nan
    # mean over K present at each frame
    mae = np.nanmean(d, axis=1)  # (T,)
    return mae

def animate_two_keypoint_csvs(
    csv_a: str,
    csv_b: str,
    out_path: str | None = None,
    ignore_kps: list[str] | None = None,
    fps: int = 30,
    title_a: str = "A",
    title_b: str = "B",
    elev: float = 20.0,
    azim: float = -60.0,
    interval_ms: int | None = None,
):
    """
    Show/Save an animation overlaying two BODY_25 skeletons and plotting MAE(t).
    - out_path=None: show interactive window
    - out_path endswith .gif: saves GIF (no ffmpeg)
    - out_path endswith .mp4: saves MP4 (needs ffmpeg)
    """

    df_a = pd.read_csv(csv_a)
    df_b = pd.read_csv(csv_b)
    names = _kp_names_from_BODY25()
    if ignore_kps is not None and len(ignore_kps) > 0:
        ignore_kps = [x.strip() for x in ignore_kps[0].split(",")]
        print("[warn] Ignoring keypoints:", ignore_kps)
        names = [n for n in names if n not in ignore_kps]
        print(names)

    # Compute MAE from non-ignored KPs
    A = _extract_xyz_df(df_a, names)  # (T1,K,3)
    B = _extract_xyz_df(df_b, names)  # (T2,K,3)
    T = min(A.shape[0], B.shape[0])   # sync by min length
    A = A[:T]; B = B[:T]
    mae = _compute_mae_series(A, B)   # (T,)

    # For visualization, retain all KPs
    names = _kp_names_from_BODY25()
    A = _extract_xyz_df(df_a, names)  # (T1,K,3)
    B = _extract_xyz_df(df_b, names)  # (T2,K,3)
    T = min(A.shape[0], B.shape[0])   # sync by min length
    A = A[:T]; B = B[:T]

    # Compute axis limits from both sequences
    both = np.concatenate([A.reshape(T, -1, 3), B.reshape(T, -1, 3)], axis=1)  # (T, 2K, 3)
    finite = np.isfinite(both)
    if not finite.any():
        raise ValueError("No finite keypoint coordinates found in either CSV.")

    mins = np.nanmin(both.reshape(-1, 3), axis=0)
    maxs = np.nanmax(both.reshape(-1, 3), axis=0)
    # add small margin
    span = np.maximum(maxs - mins, 1e-6)
    center = (mins + maxs) / 2
    half = span * 0.55
    lims = np.stack([center - half, center + half], axis=1)  # (3,2)

    # Figure layout: top 3D axes; bottom MAE line
    plt.close("all")
    fig = plt.figure(figsize=(8, 9))
    ax3d = fig.add_subplot(2, 1, 1, projection="3d")
    axmae = fig.add_subplot(2, 1, 2)

    # Configure 3D axes
    ax3d.view_init(elev=elev, azim=azim)
    ax3d.set_xlim(lims[0,0], lims[0,1])
    ax3d.set_ylim(lims[1,0], lims[1,1])
    ax3d.set_zlim(lims[2,0], lims[2,1])
    ax3d.set_xlabel("X"); ax3d.set_ylabel("Y"); ax3d.set_zlabel("Z")
    ax3d.set_title(f"Overlay: {title_a} (solid) vs {title_b} (dashed)")

    # Prepare artists for points and skeleton lines
    # Points
    scat_a = ax3d.scatter([], [], [], s=12, depthshade=False)
    scat_b = ax3d.scatter([], [], [], s=12, depthshade=False)

    # Lines for skeleton connections (BODY_25_PAIRS is list of (name1, name2))
    lines_a = []
    lines_b = []
    for _ in BODY_25_PAIRS:
        la, = ax3d.plot([], [], [], '-', lw=1.5)   # solid for A
        lb, = ax3d.plot([], [], [], '--', lw=1.2)  # dashed for B
        lines_a.append(la)
        lines_b.append(lb)

    # Colors (use default cycle)
    scat_a.set_color('C0')
    scat_b.set_color('C1')
    for la in lines_a: la.set_color('C0')
    for lb in lines_b: lb.set_color('C1')

    # MAE plot
    axmae.set_xlim(0, T-1)
    axmae.set_ylim(0, np.nanmax(mae)*1.1 if np.isfinite(mae).any() else 1.0)
    axmae.set_xlabel("Frame")
    axmae.set_ylabel("MAE (m)")
    mae_line, = axmae.plot([], [], 'C3-')
    mae_pt,   = axmae.plot([], [], 'C3o', ms=4)
    axmae.grid(True, alpha=0.3)
    axmae.set_title("Per-frame MAE between matching keypoints")

    # Helper: get per-frame arrays with NaNs replaced for plotting lines
    name_to_idx = {n: i for i, n in enumerate(names)}

    def _frame_points(seq, t):
        return seq[t]  # (K,3)

    def _pair_coords(seq, t, pair):
        n1, n2 = pair
        if n1 not in name_to_idx or n2 not in name_to_idx:
            return None
        i, j = name_to_idx[n1], name_to_idx[n2]
        p1 = seq[t, i, :]
        p2 = seq[t, j, :]
        if not (np.isfinite(p1).all() and np.isfinite(p2).all()):
            return None
        return np.stack([p1, p2], axis=0)  # (2,3)

    # Init function for FuncAnimation
    def init():
        scat_a._offsets3d = ([], [], [])
        scat_b._offsets3d = ([], [], [])
        for la, lb in zip(lines_a, lines_b):
            la.set_data_3d([], [], [])
            lb.set_data_3d([], [], [])
        mae_line.set_data([], [])
        mae_pt.set_data([], [])
        return [scat_a, scat_b, *lines_a, *lines_b, mae_line, mae_pt]

    # Update per frame
    def update(t):
        Pa = _frame_points(A, t)  # (K,3)
        Pb = _frame_points(B, t)
        # scatter updates
        xa, ya, za = Pa[:,0], Pa[:,1], Pa[:,2]
        xb, yb, zb = Pb[:,0], Pb[:,1], Pb[:,2]
        # handle NaNs in scatter (matplotlib ignores NaNs)
        scat_a._offsets3d = (xa, ya, za)
        scat_b._offsets3d = (xb, yb, zb)

        # lines
        for idx, pair in enumerate(BODY_25_PAIRS):
            seg_a = _pair_coords(A, t, pair)
            seg_b = _pair_coords(B, t, pair)
            if (seg_a is not None) and (seg_b is not None):
                lines_a[idx].set_data_3d(seg_a[:,0], seg_a[:,1], seg_a[:,2])
                lines_b[idx].set_data_3d(seg_b[:,0], seg_b[:,1], seg_b[:,2])
            else:
                lines_a[idx].set_data_3d([], [], [])
                lines_b[idx].set_data_3d([], [], [])

        # MAE time series up to t
        xs = np.arange(t+1)
        ys = mae[:t+1]
        mae_line.set_data(xs, ys)
        mae_pt.set_data([t], [mae[t] if np.isfinite(mae[t]) else np.nan])
        return [scat_a, scat_b, *lines_a, *lines_b, mae_line, mae_pt]

    if interval_ms is None:
        interval_ms = int(1000 / max(1, fps))

    ani = FuncAnimation(fig, update, frames=T, init_func=init,
                        interval=interval_ms, blit=False)

    if out_path is None:
        plt.show()
    else:
        ext = out_path.lower().split('.')[-1]
        if ext == "gif":
            ani.save(out_path, writer=PillowWriter(fps=fps))
        else:
            # mp4 requires ffmpeg; if unavailable, fall back to GIF
            try:
                ani.save(out_path, writer=FFMpegWriter(fps=fps, bitrate=1800))
            except Exception:
                fallback = out_path.rsplit('.', 1)[0] + ".gif"
                ani.save(fallback, writer=PillowWriter(fps=fps))
                print(f"[warn] ffmpeg unavailable; wrote GIF instead → {fallback}")

    print("[OK] animation complete.")

if __name__ == "__main__":
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", required=True, help="First BODY_25 CSV (e.g., data)")
    ap.add_argument("--retargeted", required=True, help="Second BODY_25 CSV (e.g., simulator)")
    ap.add_argument("--out", default=None, help="Output path (.gif or .mp4) or omit to show window")
    ap.add_argument("--ignore_kps", nargs="*", help="Names of keypoints to ignore.")
    ap.add_argument("--fps", type=int, default=30)
    ap.add_argument("--title_a", default="Data")
    ap.add_argument("--title_b", default="Sim")
    ap.add_argument("--elev", type=float, default=20.0)
    ap.add_argument("--azim", type=float, default=-60.0)
    args = ap.parse_args()

    animate_two_keypoint_csvs(
        args.data, args.retargeted, out_path=args.out,
        ignore_kps=args.ignore_kps, fps=args.fps,
        title_a=args.title_a, title_b=args.title_b,
        elev=args.elev, azim=args.azim
    )
