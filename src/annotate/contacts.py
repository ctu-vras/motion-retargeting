import logging
import numpy as np
import pandas as pd
import yaml
from pathlib import Path

from src.logging_utils import setup_logging

logger = logging.getLogger(__name__)

# ==========================
# 1. Define body parts & location mapping
# ==========================

# 6 body parts (you can rename these to something meaningful)
BODY_PART_NAMES = ['LeftLeg','RightLeg','LeftArm','RightArm','Torso','Head']
N_BODY_PARTS = len(BODY_PART_NAMES)

# Each token in the 'locations' column (after splitting on '/')
# should map to a list of body-part indices in [0..5].
LOCATION_TOKEN_TO_BODYPARTS = {
    "A": 'LeftLeg',
    "B": 'RightLeg',
    "C": 'LeftLeg',
    "D": 'RightLeg',
    "E": 'LeftLeg',
    "F": 'RightLeg',
    "G": 'LeftLeg',
    "H": 'RightLeg',
    "I": 'Torso',
    "J": 'Torso',
    "K": 'Torso',
    "L": 'Torso',
    "M": 'LeftArm',
    "N": 'RightArm',
    "O": 'LeftArm',
    "P": 'RightArm',
    "Q": 'LeftArm',
    "R": 'RightArm',
    "S": 'LeftArm',
    "T": 'RightArm',
    "U": 'Head',
    "V": 'Head',
    "W": 'Head',
    "X": 'Head',
    "Y": 'Head',
    "Z": 'Head',
}

BODY_NAME_TO_IDX = {name: i for i, name in enumerate(BODY_PART_NAMES)}

def locations_to_many_hot(loc_str: str) -> np.ndarray:
    """
    Map a 'locations' string (e.g. 'G/IG/E', 'N/P', 'UV', 'CAA', 'UUV')
    to a 6-dim boolean vector (many-hot over BODY_PART_NAMES).
    """
    y = np.zeros(N_BODY_PARTS, dtype=bool)
    if pd.isna(loc_str) or str(loc_str).strip() == "":
        return y

    # Split by '/' into annotation chunks
    chunks = [chunk.strip() for chunk in str(loc_str).split("/") if chunk.strip()]

    for chunk in chunks:
        # Each chunk may contain multiple simultaneous locations, e.g. 'UV', 'AG', 'CAA'
        for ch in chunk:
            if ch not in LOCATION_TOKEN_TO_BODYPARTS:
                # You can warn here if you want to catch unexpected characters
                # print(f"WARNING: unknown location character '{ch}' in '{loc_str}'")
                continue

            body_name = LOCATION_TOKEN_TO_BODYPARTS[ch]
            bp_idx = BODY_NAME_TO_IDX[body_name]
            y[bp_idx] = True

    return y


# ==========================
# 2. Helper to get video name from config.yml
# ==========================

def extract_video_name_from_input_file(input_file: str) -> str:
    """
    Given the full path in 'input_file', extract the video name that
    matches the 'FileNames' column in the annotations.

    Example:
      /.../AA/AA_st-3_s_s01_8w-4d_supine/results_focale_400/points_cleared.csv
      -> 'AA_st-3_s_s01_8w-4d_supine'
    """
    p = Path(input_file)
    # parent is 'results_focale_400', parent.parent is 'AA_st-3_s_s01_8w-4d_supine'
    video_name = p.parent.parent.name
    return video_name

def find_annotations_for_video(df_ann: pd.DataFrame, video_name: str) -> pd.DataFrame:
    """
    Try to find rows in df_ann corresponding to this video_name, being robust
    to a possible '.csv' suffix in the FileNames column.
    """

    # 1) direct matches on FileNames
    candidates = [video_name, f"{video_name}.csv"]
    df_video = df_ann[df_ann["FileNames"].isin(candidates)]

    if not df_video.empty:
        return df_video

    # 2) as a fallback, strip a trailing '.csv' from FileNames and compare
    if "FileNames" in df_ann.columns:
        fn_stripped = df_ann["FileNames"].astype(str).str.replace(r"\.csv$", "", regex=True)
        mask = fn_stripped == video_name
        df_video = df_ann[mask]
        if not df_video.empty:
            return df_video

    # If still empty, just return empty and let caller warn
    return df_video


# ==========================
# 3. Build many-hot labels for a single video
# ==========================

def parse_orig_frame_index(index_str: str) -> int:
    """
    Parse 'rea_00041_000' -> 41.
    Assumes pattern 'something_<number>_something'.
    """
    parts = str(index_str).split("_")
    if len(parts) < 3:
        raise ValueError(f"Unexpected index format: {index_str}")
    return int(parts[1])

def build_many_hot_labels_for_video_with_orig_idx(df_video: pd.DataFrame,
                                                  fps: float,
                                                  orig_indices: np.ndarray) -> np.ndarray:
    """
    df_video: annotations for a single video (already filtered for limb etc.)
    fps: assumed frame rate (30 if missing)
    orig_indices: array of shape (T',) giving the original frame index
                  for each row in points_cleared.csv (and qpos).

    Returns:
        labels: (T', N_BODY_PARTS) int array (0/1)
    """
    n_frames_ret = len(orig_indices)
    labels = np.zeros((n_frames_ret, N_BODY_PARTS), dtype=bool)

    for _, row in df_video.iterrows():
        onset_ms = float(row["onset"])
        offset_ms = float(row["offset"])
        loc_str = row["locations"]

        # Convert ms -> ORIGINAL frame indices
        start_orig = int(np.floor(onset_ms * fps / 1000.0))
        end_orig   = int(np.ceil(offset_ms * fps / 1000.0))

        if end_orig <= start_orig:
            continue

        y_event = locations_to_many_hot(loc_str)

        # Vectorized mask: which retargeted frames correspond to original
        # indices in [start_orig, end_orig) ?
        mask = (orig_indices >= start_orig) & (orig_indices < end_orig)
        labels[mask] |= y_event

    return labels.astype(int)


# ==========================
# 4. Top-level per-session processing
# ==========================

def process_sessions_to_many_hot(
    data_root: str,
    session_ids,
    annotations_csv: str,
    hands_only: bool = True,
    qpos_relpath: str = "retargeted/qpos.csv",
):
    """
    For each session (e.g. 'AA_08'):
      - Read config.yml -> get input_file (points_cleared.csv)
      - Extract video name -> find annotations
      - Read points_cleared.csv, parse original frame indices from the index
      - (Optionally read qpos.csv just to sanity-check length)
      - Use fps (30 if missing) to convert annotations ms -> original frame indices
      - Use orig_indices to map those annotations to retargeted timesteps
      - Save labels to data/<SESSION>/annotated/contacts.csv

    Output CSV columns:
        frame, orig_frame, LeftLeg, RightLeg, LeftArm, RightArm, Torso, Head
    """
    data_root = Path(data_root)
    annotations_csv = Path(annotations_csv)

    # Load global annotations once
    df_ann = pd.read_csv(annotations_csv)

    if hands_only:
        df_ann = df_ann[df_ann["limb"].isin([1, 2])]

    for session_id in session_ids:
        session_dir = data_root / session_id
        config_path = session_dir / "config.yml"
        qpos_path = session_dir / qpos_relpath

        if not config_path.exists():
            logger.warning("%s: no config.yml found, skipping.", session_id)
            continue

        # Load config.yml
        with open(config_path, "r") as f:
            cfg = yaml.safe_load(f)

        if "input_file" not in cfg:
            logger.warning("%s: 'input_file' missing in config.yml, skipping.", session_id)
            continue

        input_file = cfg["input_file"]
        points_path = Path(input_file)

        if not points_path.exists():
            logger.warning("%s: points file '%s' not found, skipping.", session_id, points_path)
            continue

        # Read points_cleared.csv and parse original frame indices
        df_points = pd.read_csv(points_path, index_col=0)
        orig_index_strings = df_points.index.astype(str)
        orig_indices = np.array(
            [parse_orig_frame_index(s) for s in orig_index_strings],
            dtype=int,
        )

        # (Optional) sanity-check with qpos
        if qpos_path.exists():
            df_qpos = pd.read_csv(qpos_path)
            n_qpos = df_qpos.shape[0]
            n_points = len(orig_indices)

            if n_points == n_qpos:
                # Perfect, nothing to do
                pass
            elif n_points == n_qpos + 1:
                # Common case you observed: drop the extra frame from points_cleared
                logger.info(
                    "%s: points_cleared has one extra frame (%d) vs qpos (%d) -> trimming to match qpos.",
                    session_id, n_points, n_qpos,
                )
                orig_indices = orig_indices[:n_qpos]
            else:
                logger.warning(
                    "%s: qpos frames (%d) != points_cleared frames (%d) by more than 1; proceeding with min length.",
                    session_id, n_qpos, n_points,
                )
                n_min = min(n_qpos, n_points)
                orig_indices = orig_indices[:n_min]
        else:
            logger.warning(
                "%s: qpos file not found at %s; labels will still be built without qpos alignment.",
                session_id, qpos_path,
            )

        # Video name & annotations
        video_name = extract_video_name_from_input_file(input_file)
        df_video = find_annotations_for_video(df_ann, video_name).copy()

        if df_video.empty:
            logger.warning(
                "%s: no annotations found for '%s' (tried with and without .csv), skipping.",
                session_id, video_name,
            )
            continue

        # Now orig_indices is final and aligned
        n_frames_ret = len(orig_indices)

        # FPS logic (as you already have it)
        fps_values = df_video["frame_ffprobe_rate"].dropna().unique()
        if len(fps_values) == 0:
            fps = 30.0
            logger.info("%s: fps missing in annotations -> using default fps=30.", session_id)
        else:
            if len(fps_values) > 1:
                logger.warning("%s: multiple fps values %s, using the first.", session_id, fps_values)
            fps = float(fps_values[0])

        # Build labels aligned with retargeted timesteps
        df_video_left  = df_video[df_video["limb"] == 1].copy()
        df_video_right = df_video[df_video["limb"] == 2].copy()

        # Build labels for LEFT hand
        labels_left = build_many_hot_labels_for_video_with_orig_idx(
            df_video_left, fps=fps, orig_indices=orig_indices
        )
        assert labels_left.shape[0] == n_frames_ret

        # Build labels for RIGHT hand
        labels_right = build_many_hot_labels_for_video_with_orig_idx(
            df_video_right, fps=fps, orig_indices=orig_indices
        )
        assert labels_right.shape[0] == n_frames_ret

        # Common frame / orig_frame columns
        frames_ret = np.arange(n_frames_ret, dtype=int)

        # Prepare LEFT-hand output DataFrame
        df_left = pd.DataFrame(labels_left, columns=BODY_PART_NAMES)
        df_left.insert(0, "orig_frame", orig_indices)
        df_left.insert(0, "frame", frames_ret)

        # Prepare RIGHT-hand output DataFrame
        df_right = pd.DataFrame(labels_right, columns=BODY_PART_NAMES)
        df_right.insert(0, "orig_frame", orig_indices)
        df_right.insert(0, "frame", frames_ret)

        out_dir = session_dir / "annotated"
        out_dir.mkdir(parents=True, exist_ok=True)

        out_path_left = out_dir / "contacts_left_hand.csv"
        out_path_right = out_dir / "contacts_right_hand.csv"

        df_left.to_csv(out_path_left, index=False)
        df_right.to_csv(out_path_right, index=False)

        logger.info(
            "%s: video '%s', fps=%.3f, retargeted_frames=%d, saved %s & %s",
            session_id, video_name, fps, n_frames_ret, out_path_left.name, out_path_right.name,
        )



if __name__ == "__main__":
    setup_logging()
    # Example usage:
    DATA_ROOT = "data"
    ANNOTATIONS_CSV = "data/annotated_contacts.csv"  # path to your global annotations file

    # List of sessions you want to process:
    SESSION_IDS = [
        "AA_08",
        "AA_11",
        "AA_13",
        "AA_17",
        "AA_19",
        "AA_22",
        "AA_23",
        "AA_25",
        "CA_09",
        "CA_10",
        "CA_12",
        "CA_14",
        "CA_16",
        "CA_18",
        "CA_22",
        "CA_24",
        "CA_30",
        "TH_06",
        "TH_07",
        "TH_08",
        "TH_10",
        "TH_13",
        "TH_15",
        "TH_16",
        "TH_18",
        "TH_19",
        "TH_20",
        "TH_21",
        "TH_22",
        "TH_23",
        "TH_25",
        "RT_17",
        "RT_20",
        "RT_22",
    ]

    process_sessions_to_many_hot(
        data_root=DATA_ROOT,
        session_ids=SESSION_IDS,
        annotations_csv=ANNOTATIONS_CSV,
        hands_only=True,
        qpos_relpath="retargeted/qpos.csv",  # adjust if different
    )
