"""Shared loader and geometry constants for Wagner et al. (2023), Zenodo 6573835.

One data row is one gaze shift, 66 comma-separated columns, no header.
Column numbers below are 0-based indices into that row.
"""

import math

import pandas as pd

# ---------------------------------------------------------------- column indices
COL = {
    "condition": 0,
    "participant": 1,
    "onset_index": 2,      # datapoint index at shift onset, 1-based from array onset
    "offset_index": 3,
    "onset_time": 6,       # ms, tracker clock
    "onset_x": 7,          # deg
    "onset_y": 8,
    "offset_time": 9,
    "offset_x": 10,
    "offset_y": 11,
    "shift_duration": 12,
    "latency": 13,
    "shift_type": 14,      # 1 saccade, 2 blink
    "fix_mean_x": 15,      # mean position of the fixation that follows the shift
    "fix_sd_x": 16,
    "fix_mean_y": 17,
    "fix_sd_y": 18,
    "target_kind": 19,     # 1 easy, 2 difficult
    "n_easy": 20,
    "n_difficult": 21,
    "gap_easy": 22,        # 1 lower, 2 upper, 3 left, 4 right
    "gap_difficult": 23,
    "gap_reported": 24,
    "correct": 25,
    "score": 26,
    "array_onset": 27,
    "array_offset": 28,
    "trial": 29,
    "stim_x": (30, 48),    # 18 slots, degrees; NaN where empty
    "stim_y": (48, 66),
}

# slot 1 easy target, slot 2 difficult target, 3-10 easy distractors, 11-18 difficult
SLOT_ROLE = {0: "easy_target", 1: "difficult_target"}
for _i in range(2, 10):
    SLOT_ROLE[_i] = "easy_distractor"
for _i in range(10, 18):
    SLOT_ROLE[_i] = "difficult_distractor"

# ------------------------------------------------------------------- display spec
SCREEN_W_PX = 1920
SCREEN_H_PX = 1080
SCREEN_W_CM = 90.70
VIEW_DIST_CM = 106.0
SCREEN_W_DEG = 2.0 * math.degrees(math.atan(SCREEN_W_CM / 2.0 / VIEW_DIST_CM))
# Pixels per degree at the projection point (screen centre). Items were drawn at a
# fixed pixel size, so this single scale also sets ring, rectangle and gap size.
CM_PER_PX = SCREEN_W_CM / SCREEN_W_PX
PX_PER_DEG = VIEW_DIST_CM * math.tan(math.radians(1.0)) / CM_PER_PX

# The physical display subtends SCREEN_W_DEG across its full width, but a position
# given in degrees from centre maps through tan, not through a constant scale:
# 10 deg is 396 px from centre, not 414. The evidence for the projection is that
# recorded fixations reach |y| = 13.78 deg, above the linear half-height of 13.03
# deg and just above the projected half-height of 13.53 deg.
SCREEN_HALF_W_DEG = math.degrees(math.atan((SCREEN_W_PX / 2.0) * CM_PER_PX / VIEW_DIST_CM))
SCREEN_HALF_H_DEG = math.degrees(math.atan((SCREEN_H_PX / 2.0) * CM_PER_PX / VIEW_DIST_CM))

BACKGROUND = (128, 128, 128)
RECT_GREY = (109, 109, 109)
RING_RED = (255, 0, 0)
RING_BLUE = (0, 0, 255)

RING_DIAMETER_DEG = 1.20
RING_THICKNESS_DEG = 0.10
RECT_LONG_DEG = 0.69
RECT_SHORT_DEG = 0.23
RECT_THICKNESS_DEG = 0.03
GAP_EASY_DEG = 0.08
GAP_DIFFICULT_DEG = 0.05


def ring_colour(participant):
    """Even participants: easy set red, difficult set blue. Odd: reversed (paper p. 4)."""
    easy_red = (int(participant) % 2) == 0
    return {True: (RING_RED if easy_red else RING_BLUE),
            False: (RING_BLUE if easy_red else RING_RED)}


def load_trial(csv_path, participant, trial):
    """Return the rows of one trial plus the per-trial fields."""
    frame = pd.read_csv(csv_path, header=None)
    rows = frame[(frame[COL["participant"]] == participant) &
                 (frame[COL["trial"]] == trial)].copy()
    if rows.empty:
        raise SystemExit(f"no rows for participant {participant}, trial {trial}")
    rows = rows.sort_values(COL["onset_index"]).reset_index(drop=True)

    first = rows.iloc[0]
    xs = first.iloc[COL["stim_x"][0]:COL["stim_x"][1]].astype(float).tolist()
    ys = first.iloc[COL["stim_y"][0]:COL["stim_y"][1]].astype(float).tolist()

    items = []
    for slot in range(18):
        if math.isnan(xs[slot]) or math.isnan(ys[slot]):
            continue
        items.append({"slot": slot + 1,
                      "role": SLOT_ROLE[slot],
                      "x": xs[slot],
                      "y": ys[slot]})

    return {
        "participant": int(participant),
        "trial": int(trial),
        "condition": int(first.iloc[COL["condition"]]),
        "target_kind": int(first.iloc[COL["target_kind"]]),
        "gap_easy": _as_int(first.iloc[COL["gap_easy"]]),
        "gap_difficult": _as_int(first.iloc[COL["gap_difficult"]]),
        "gap_reported": _as_int(first.iloc[COL["gap_reported"]]),
        "correct": _as_int(first.iloc[COL["correct"]]),
        "array_onset": float(first.iloc[COL["array_onset"]]),
        "array_offset": float(first.iloc[COL["array_offset"]]),
        "items": items,
        "rows": rows,
    }


def _as_int(value):
    if pd.isna(value):
        return None
    return int(value)


def deg_to_px(x_deg, y_deg):
    """Degrees from screen centre, y positive upwards, to pixel coordinates."""
    return (SCREEN_W_PX / 2.0 + VIEW_DIST_CM * math.tan(math.radians(x_deg)) / CM_PER_PX,
            SCREEN_H_PX / 2.0 - VIEW_DIST_CM * math.tan(math.radians(y_deg)) / CM_PER_PX)
