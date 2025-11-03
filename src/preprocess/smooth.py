#!/usr/bin/env python3
# -*- coding: utf-8 -*-

import json
import os
import argparse
from typing import Dict, List, Tuple

import numpy as np
import pandas as pd
from scipy.signal import butter, filtfilt, lfilter

# If these are available in your repo, import them to keep joint ordering consistent.
# Otherwise, you can hardcode BODY_25 here.
from src.utils import BODY_25, BODY_25_PAIRS  # BODY_25: List[str], BODY_25_PAIRS: List[Tuple[str,str]]


# ----------------------------- Filters -----------------------------

def median_filter_1d(x, k=3):
    k2 = k // 2
    pad = np.pad(x, (k2, k2), mode='edge')
    return np.array([np.median(pad[i:i + k]) for i in range(len(x))])


def butter_lowpass_safe(x: np.ndarray, fs: float, fc: float, order: int = 3) -> np.ndarray:
    """
    Safely low-pass 1D signal x:
      - interpolates NaNs at ends and in the middle,
      - adapts padlen for short sequences,
      - falls back to lfilter or identity if too short.
    """
    x = np.asarray(x, float)

    # 1) if all nan/inf -> return zeros (or unchanged)
    finite = np.isfinite(x)
    if not finite.any():
        return np.zeros_like(x)

    # 2) interpolate internal NaNs; extend edges
    xi = np.arange(x.size)
    x_filled = x.copy()
    if finite.sum() == 1:
        # only one finite sample -> constant series
        x_filled[:] = x[finite][0]
    else:
        # fill interior by linear interp, then extend edges with nearest finite
        x_filled[~finite] = np.interp(xi[~finite], xi[finite], x[finite])
        # already handles edges by nearest extrapolation

    # 3) build filter
    Wn = fc / (0.5 * fs)
    Wn = min(max(Wn, 1e-6), 0.999999)  # clamp
    b, a = butter(order, Wn, btype='low', analog=False)

    # 4) choose a safe padlen
    maxab = max(len(a), len(b))
    default_padlen = 3 * maxab
    n = x_filled.size

    try:
        if n > default_padlen:
            return filtfilt(b, a, x_filled, axis=0, method="gust", padlen=default_padlen)
        elif n > maxab + 1:
            # shorter series: reduce padlen and use 'pad' method
            padlen = maxab  # minimal reasonable
            return filtfilt(b, a, x_filled, axis=0, method="pad", padlen=padlen)
        elif n > 2:
            # too short for filtfilt; at least apply forward lfilter twice
            y = lfilter(b, a, x_filled)
            y = y[::-1]
            y = lfilter(b, a, y)
            return y[::-1]
        else:
            # length <= 2: return filled series
            return x_filled
    except Exception:
        # last-resort fallback: just return the filled series
        return x_filled

def _finite_segments(mask: np.ndarray):
    """Yield (start, end) indices of contiguous True runs in mask."""
    n = mask.size
    i = 0
    while i < n:
        if mask[i]:
            j = i + 1
            while j < n and mask[j]:
                j += 1
            yield i, j  # [i, j)
            i = j
        else:
            i += 1

def smooth_positions(X, fs=30.0, fc=5.0, median_win=5, conf=None, conf_thresh=0.3):
    """
    Smooth only what's truly present.
    - Do NOT invent values for permanently-missing keypoints.
    - Only inpaint samples that were originally finite but were dropped by low confidence.
    - Apply median + low-pass per contiguous finite segment; leave NaNs untouched elsewhere.
    """
    T, J, D = X.shape
    Y = X.copy()

    # Record which samples existed in the original data (do not override these NaNs)
    orig_finite = np.isfinite(X)

    # (1) Confidence-aware inpainting ONLY for originally-finite samples
    #     We only touch positions where original was finite AND now considered "bad".
    if conf is not None:
        bad_joint = conf < conf_thresh  # (T, J)
        xi = np.arange(T)
        for j in range(J):
            keep = orig_finite[:, j, 0] & (~bad_joint[:, j])  # "good" timesteps for joint j
            if keep.sum() >= 2:
                for d in range(D):
                    to_fill = orig_finite[:, j, d] & bad_joint[:, j]
                    if to_fill.any():
                        x = Y[:, j, d].astype(float)
                        Y[to_fill, j, d] = np.interp(xi[to_fill], xi[keep], x[keep])
            # else: not enough anchors to interpolate — leave bad samples as-is (don’t invent values)

    # (2) Segment-wise median + safe low-pass (only inside finite runs)
    for j in range(J):
        for d in range(D):
            x = Y[:, j, d].astype(float)
            finite = np.isfinite(x)

            for s, e in _finite_segments(finite):
                seg = x[s:e]

                # median filter on the finite segment (no NaNs inside)
                if median_win and median_win > 1 and seg.size > 1:
                    k2 = median_win // 2
                    pad = np.pad(seg, (k2, k2), mode='edge')
                    seg = np.array([np.median(pad[i:i + median_win]) for i in range(seg.size)])

                # low-pass on the finite segment; no interpolation outside this run
                seg = butter_lowpass_safe(seg, fs=fs, fc=fc, order=3)

                x[s:e] = seg

            Y[:, j, d] = x

    return Y

# ----------------------- Skeleton enforcement -----------------------

def enforce_skeleton(Y: np.ndarray, parents: List[int], seglen: np.ndarray) -> np.ndarray:
    """
    Enforce target bone lengths along a kinematic tree (single parent per joint),
    but skip frames where parent or child is NaN.
    """
    T, J, D = Y.shape
    assert D == 3, "Bone-length projection expects 3D positions."
    Z = Y.copy()

    for t in range(T):
        for j in range(J):
            p = parents[j]
            if p < 0:
                continue
            pj = Z[t, p]
            cj = Z[t, j]
            if not (np.isfinite(pj).all() and np.isfinite(cj).all()):
                # leave as-is if either is NaN at this frame
                continue
            v = cj - pj
            n = np.linalg.norm(v)
            if n < 1e-8 or seglen[j] <= 0:
                continue
            Z[t, j] = pj + (v / n) * seglen[j]
    return Z



# ----------------------- CSV / Skeleton I/O -------------------------

def detect_dim(columns: List[str]) -> int:
    return 3 if any(c.endswith("_z") for c in columns) else 2

def load_csv_body25(path: str) -> tuple[pd.DataFrame, np.ndarray, np.ndarray, int]:
    """
    Load BODY_25 CSV, return:
      df (original),
      X: (T,J,D) coords,
      C: (T,J) confidences or None if not present,
      D: dimensionality (2 or 3)
    """
    df = pd.read_csv(path)
    D = detect_dim(df.columns)
    J = len(BODY_25)
    T = len(df)

    # Build position tensor
    X = np.zeros((T, J, D), dtype=float)
    for j, name in enumerate(BODY_25):
        cols = [f"{name}_x", f"{name}_y"] + ([f"{name}_z"] if D == 3 else [])
        for k, col in enumerate(cols):
            if col in df.columns:
                X[:, j, k] = df[col].astype(float).to_numpy()
            else:
                X[:, j, k] = np.nan  # in case column missing

    # Optional confidence matrix (T,J)
    C = None
    has_any_conf = any(f"{name}_conf" in df.columns for name in BODY_25)
    if has_any_conf:
        C = np.zeros((T, J), dtype=float)
        for j, name in enumerate(BODY_25):
            col = f"{name}_conf"
            if col in df.columns:
                C[:, j] = df[col].astype(float).to_numpy()
            else:
                C[:, j] = 1.0  # assume good
    return df, X, C, D

def write_csv_body25(df_template: pd.DataFrame, Y: np.ndarray, out_path: str):
    """
    Write positions from Y back into df_template, preserving original column order and extra columns.
    Y shape must match positions in df_template (2D or 3D).
    """
    df = df_template.copy()
    T, J, D = Y.shape
    for j, name in enumerate(BODY_25):
        cols = [f"{name}_x", f"{name}_y"] + ([f"{name}_z"] if D == 3 else [])
        for k, col in enumerate(cols):
            if col in df.columns:
                df[col] = Y[:, j, k]
            else:
                # if the original didn't have z, we won't add it
                pass
    os.makedirs(os.path.dirname(out_path) or ".", exist_ok=True)
    df.to_csv(out_path, index=False)

def load_skeleton_json(path: str) -> Dict[str, float]:
    """
    Expects a JSON like:
      { "median_bone_lengths": { "A-B": distance, ... }, ... }
    Returns the dict mapping "A-B" -> distance.
    """
    with open(path, "r", encoding="utf-8") as f:
        payload = json.load(f)
    bones = payload.get("median_bone_lengths", {})
    # Normalize keys (remove spaces if any)
    return {k.replace(" ", ""): float(v) for k, v in bones.items()}

def build_tree_from_pairs(bone_lengths: dict) -> tuple[list[int], np.ndarray]:
    name_to_idx = {name: i for i, name in enumerate(BODY_25)}
    J = len(BODY_25)
    parents = [-1] * J
    seglen = np.zeros(J, dtype=float)

    for child, parent in BODY_25_PAIRS:
        if child not in name_to_idx or parent not in name_to_idx:
            continue
        cj, pj = name_to_idx[child], name_to_idx[parent]
        length = bone_lengths.get(f"{child}-{parent}", bone_lengths.get(f"{parent}-{child}", float("nan")))
        if not np.isfinite(length) or length <= 0:
            # skip invalid bone; keep parent=-1 so it won't be projected
            continue
        parents[cj] = pj
        seglen[cj] = float(length)
    return parents, seglen

# ------------------------------- CLI -------------------------------

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--input", required=True, help="Path to input BODY_25 CSV")
    ap.add_argument("--output", required=True, help="Path to output CSV")
    ap.add_argument("--skeleton", required=True, help="Path to skeleton JSON (median_bone_lengths)")
    ap.add_argument("--fs", type=float, default=30.0, help="Sampling frequency (Hz)")
    ap.add_argument("--fc", type=float, default=5.0, help="Low-pass cutoff (Hz)")
    ap.add_argument("--median-win", type=int, default=5, help="Median filter window (odd)")
    ap.add_argument("--conf-threshold", type=float, default=0.3, help="Confidence threshold (if *_conf columns exist)")
    args = ap.parse_args()

    # 1) Load data and (optional) confidence
    df, X, C, _ = load_csv_body25(args.input)
    bone_lengths = load_skeleton_json(args.skeleton)
    num_edges = int(np.isfinite(list(bone_lengths.values())).sum())
    print(f"[info] Loaded skeleton: {num_edges} edges (finite lengths).")
    parents, seglen = build_tree_from_pairs(bone_lengths)


    # 3) Smooth
    Y = smooth_positions(X, fs=args.fs, fc=args.fc, median_win=args.median_win, conf=C, conf_thresh=args.conf_threshold)

    # 4) Enforce bone lengths
    Y = enforce_skeleton(Y, parents, seglen)

    # 5) Write back to CSV with identical columns/order
    write_csv_body25(df, Y, args.output)
    print(f"[OK] wrote smoothed (+ skeleton-enforced) CSV → {args.output}")

if __name__ == "__main__":
    main()
