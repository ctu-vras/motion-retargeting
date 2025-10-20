#!/usr/bin/env python3
import os
import math
import argparse
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from src.utils import BODY_25, BODY_25_PAIRS  # your project constants

# ---------- helpers ----------

def kp_names_from_BODY25():
    if isinstance(BODY_25, dict):
        # keep index order if provided, else name order
        try:
            return [k for k,_ in sorted(BODY_25.items(), key=lambda kv: kv[1])]
        except Exception:
            return list(BODY_25.keys())
    return list(BODY_25)

def extract_xyz(df: pd.DataFrame, names: list[str]) -> np.ndarray:
    """
    Return (T, K, 3) array with NaNs where missing.
    Accepts 'Name_x' or 'BODY_25:Name_x' columns.
    """
    T, K = len(df), len(names)
    arr = np.full((T, K, 3), np.nan, dtype=float)
    for k, name in enumerate(names):
        cols = [f"{name}_x", f"{name}_y", f"{name}_z"]
        if not all(c in df.columns for c in cols):
            cols = [f"BODY_25:{name}_x", f"BODY_25:{name}_y", f"BODY_25:{name}_z"]
            if not all(c in df.columns for c in cols):
                continue
        sub = df[cols].to_numpy(dtype=float, copy=True)
        arr[:, k, :] = sub
    return arr

def get_time_vector(df: pd.DataFrame, fps: float | None) -> np.ndarray:
    if "time" in df.columns:
        return df["time"].to_numpy(dtype=float, copy=True)
    if "timestep" in df.columns:
        return df["timestep"].to_numpy(dtype=float, copy=True)
    if fps and fps > 0:
        T = len(df)
        return np.arange(T, dtype=float) / float(fps)
    # fallback: frame index
    return np.arange(len(df), dtype=float)

def euclidean(a: np.ndarray, b: np.ndarray, axis: int = -1) -> np.ndarray:
    return np.sqrt(np.sum((a - b) ** 2, axis=axis))

# ---------- plotting ----------

def small_multiples_time_series(time, D, names, out_path, title, ylabel="Distance (m)"):
    """
    D: (T,K) distances per keypoint; NaNs allowed.
    """
    K = D.shape[1]
    cols = 5
    rows = math.ceil(K / cols)
    plt.close("all")
    fig, axes = plt.subplots(rows, cols, figsize=(cols*3.0, rows*2.2), sharex=True)
    axes = np.asarray(axes).reshape(rows, cols)

    tmin, tmax = float(time[0]), float(time[-1])
    ymax = np.nanmax(D) if np.isfinite(D).any() else 1.0

    for i in range(rows*cols):
        r, c = divmod(i, cols)
        ax = axes[r, c]
        if i < K:
            y = D[:, i]
            ax.plot(time, y, lw=1.0)
            ax.set_title(names[i], fontsize=9)
            ax.set_xlim(tmin, tmax)
            ax.set_ylim(0, ymax*1.05 if np.isfinite(y).any() else 1.0)
            ax.grid(True, alpha=0.25)
        else:
            ax.axis("off")

    fig.suptitle(title, fontsize=12)
    fig.text(0.5, 0.04, "Time (s)", ha="center")
    fig.text(0.02, 0.5, ylabel, va="center", rotation="vertical")
    fig.tight_layout(rect=[0.03, 0.05, 1.0, 0.95])
    os.makedirs(os.path.dirname(out_path) or ".", exist_ok=True)
    fig.savefig(out_path, dpi=150)
    print(f"[OK] saved {out_path}")

def small_multiples_histograms(data_list, labels, out_path, bins=30, xlab="Δ length (m)", suptitle=""):
    """
    data_list: list of 1D arrays (one per pair)
    labels: list of pair labels (same length)
    """
    K = len(data_list)
    cols = 5
    rows = math.ceil(K / cols)
    plt.close("all")
    fig, axes = plt.subplots(rows, cols, figsize=(cols*3.0, rows*2.2), sharex=True, sharey=True)
    axes = np.asarray(axes).reshape(rows, cols)

    # common symmetric x-lims across all histograms
    all_vals = np.concatenate([d[np.isfinite(d)] for d in data_list if d is not None and np.isfinite(d).any()], axis=0)
    if all_vals.size == 0:
        all_vals = np.array([0.0])
    xabs = np.nanmax(np.abs(all_vals))
    xlim = (-xabs*1.05, xabs*1.05)

    for i in range(rows*cols):
        r, c = divmod(i, cols)
        ax = axes[r, c]
        if i < K and data_list[i] is not None:
            vals = data_list[i][np.isfinite(data_list[i])]
            ax.hist(vals, bins=bins, alpha=0.85)
            ax.set_title(labels[i], fontsize=9)
            ax.set_xlim(xlim)
            ax.grid(True, alpha=0.25)
            if c == 0:
                ax.set_ylabel("Count", fontsize=8)
            if r == rows - 1:
                ax.set_xlabel(xlab, fontsize=8)
        else:
            ax.axis("off")

    if suptitle:
        fig.suptitle(suptitle, fontsize=12)
    fig.tight_layout(rect=[0.02, 0.03, 1.0, 0.95])
    os.makedirs(os.path.dirname(out_path) or ".", exist_ok=True)
    fig.savefig(out_path, dpi=150)
    print(f"[OK] saved {out_path}")

# ---------- main ----------

if __name__ == "__main__":

    ap = argparse.ArgumentParser(description="Small multiples: keypoint distances and pair length diffs.")
    ap.add_argument("--data", required=True, help="Experimental BODY_25 CSV")
    ap.add_argument("--retargeted", required=True, help="Retargeted BODY_25 CSV")
    ap.add_argument("--outdir", required=True, help="Output directory")
    ap.add_argument("--fps", type=float, default=None, help="FPS (only used if time column missing)")
    ap.add_argument("--bins", type=int, default=30, help="Histogram bins")
    args = ap.parse_args()

    dfA = pd.read_csv(args.data)
    dfB = pd.read_csv(args.retargeted)

    # sync by min length
    T = min(len(dfA), len(dfB))
    if T == 0:
        raise RuntimeError("One of the CSVs is empty.")
    dfA = dfA.iloc[:T].reset_index(drop=True)
    dfB = dfB.iloc[:T].reset_index(drop=True)

    time = get_time_vector(dfA, args.fps)[:T]

    names = kp_names_from_BODY25()
    A = extract_xyz(dfA, names)  # (T,K,3)
    B = extract_xyz(dfB, names)

    # --- per-keypoint 3D distance over time ---
    D = euclidean(A, B, axis=-1)  # (T,K), NaNs where either missing
    dist_path = os.path.join(args.outdir, "keypoint_distance_small_multiples.png")
    small_multiples_time_series(time, D, names, dist_path,
                                title="Per-keypoint 3D distance: retargeted vs data")

    # --- per-pair segment length difference histograms ---
    # For each pair (i,j): diff(t) = |Bi-Bj| - |Ai-Aj|
    name_to_idx = {n: i for i, n in enumerate(names)}
    pair_vals = []
    pair_labels = []

    for (na, nb) in BODY_25_PAIRS:
        ia = name_to_idx.get(na, None)
        ib = name_to_idx.get(nb, None)
        if ia is None or ib is None:
            pair_vals.append(None); pair_labels.append(f"{na}-{nb}")
            continue

        # lengths
        lenA = euclidean(A[:, ia, :], A[:, ib, :], axis=-1)  # (T,)
        lenB = euclidean(B[:, ia, :], B[:, ib, :], axis=-1)
        diff = lenB - lenA  # retargeted − data
        pair_vals.append(diff)
        pair_labels.append(f"{na}–{nb}")

    hist_path = os.path.join(args.outdir, "pair_length_diff_histograms.png")
    small_multiples_histograms(pair_vals, pair_labels, hist_path,
                               bins=args.bins,
                               xlab="Δ length (retargeted − data) [m]",
                               suptitle="Segment length differences per pair")

