#!/usr/bin/env python3
"""
visualize_tk25_motion.py

Visualize the evolution of TK25 keypoints (e.g., after canonicalization).
Saves an MP4 animation showing the 3D motion.
"""

import argparse
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.animation import FuncAnimation, FFMpegWriter
from typing import Dict, List, Tuple, Optional
from src.utils import BODY_25, BODY_25_PAIRS

def visualize_body_25(csv_path, out_path="animation.gif", fps=30, frames=None):
    """Load BODY_25 canonical CSV, render animated 3D scatter + skeleton."""
    df = pd.read_csv(csv_path)
    T = frames if frames else len(df)

    # Stack into (T, K, 3)
    K = len(BODY_25)
    xyz = np.full((T, K, 3), np.nan, dtype=float)
    for k, name in enumerate(BODY_25):
        for i, ax in enumerate("xyz"):
            col = f"{name}_{ax}"
            if col in df.columns:
                xyz[:, k, i] = df[col].to_numpy(float)[:T]

    # Center camera around canonical body
    fig = plt.figure(figsize=(6,6))
    ax = fig.add_subplot(111, projection="3d")

    sc = ax.scatter([], [], [], s=30, color="tab:blue")
    lines = [ax.plot([], [], [], "k-", lw=1, alpha=0.7)[0] for _ in BODY_25_PAIRS]

    # Set fixed limits for readability
    ax.set_xlim(-1.0, 1.0)
    ax.set_ylim(-2.0, 1.0)
    ax.set_zlim(-1.0, 1.0)
    ax.set_xlabel("X")
    ax.set_ylabel("Y")
    ax.set_zlabel("Z")
    ax.set_title("BODY_25 Motion (Canonicalized)")
    ax.view_init(elev=45, azim=-75)

    def init():
        sc._offsets3d = ([], [], [])
        for line in lines:
            line.set_data([], [])
            line.set_3d_properties([])
        return [sc, *lines]

    def update(frame):
        pts = xyz[frame]
        xs, ys, zs = pts[:,0], pts[:,1], pts[:,2]
        sc._offsets3d = (xs, ys, zs)

        # Update skeleton lines
        for j, (a,b) in enumerate(BODY_25_PAIRS):
            if a in BODY_25 and b in BODY_25:
                ia, ib = BODY_25.index(a), BODY_25.index(b)
                xa, ya, za = pts[ia]
                xb, yb, zb = pts[ib]
                if np.isfinite([xa,ya,za,xb,yb,zb]).all():
                    lines[j].set_data([xa, xb], [ya, yb])
                    lines[j].set_3d_properties([za, zb])
                else:
                    lines[j].set_data([], [])
                    lines[j].set_3d_properties([])
        ax.set_title(f"Frame {frame+1}/{T}")
        return [sc, *lines]

    print(f"Saving animation to {out_path} ...")
    ani = FuncAnimation(fig, update, frames=T, init_func=init, blit=False, interval=1000/fps)
    ani.save(out_path, writer="pillow", fps=fps)
    plt.close(fig)
    print("Done.")


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description="Visualize BODY_25 motion as a 3D animation")
    ap.add_argument("--input", required=True, help="Path to canonicalized BODY_25 CSV")
    ap.add_argument("--output", default="animation.mp4", help="Output MP4 path")
    ap.add_argument("--fps", type=int, default=30)
    ap.add_argument("--frames", type=int, default=None)
    args = ap.parse_args()
    visualize_body_25(args.input, args.output, args.fps, args.frames)
