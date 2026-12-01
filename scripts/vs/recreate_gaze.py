"""Rebuild a 1 kHz gaze trajectory for one trial from the recorded gaze shifts.

    python "Recreate Wagner Trajectory.py" --participant 3 --trial 22 --out traj.csv

Output: one row per millisecond from array onset to array offset, with columns
t_ms, x_deg, y_deg, state (0 fixation, 1 saccade, 2 blink).

Reconstruction rules
  fixation  held at the mean position recorded for that interval (cols 16, 18)
  saccade   straight line from the recorded onset position to the recorded
            offset position (cols 8-9 to 11-12)
  pre-array held at the position where the first shift started (the fixation cross)

What is not recoverable: the curved path inside a saccade, and any movement
below the detection threshold (drift, microsaccades). The reconstructed signal
is therefore smoother than the original samples.
"""

import os
import argparse

import numpy as np

import wagner_trial as wt


def build(trial):
    rows = trial["rows"]
    start = trial["array_onset"]
    n_samples = int(round(trial["array_offset"] - trial["array_onset"]))

    t_ms = np.arange(n_samples)
    x_deg = np.full(n_samples, np.nan)
    y_deg = np.full(n_samples, np.nan)
    state = np.full(n_samples, 0, dtype=int)

    first = rows.iloc[0]
    x_deg[0:] = float(first.iloc[wt.COL["onset_x"]])
    y_deg[0:] = float(first.iloc[wt.COL["onset_y"]])

    shifts = []
    for _, row in rows.iterrows():
        onset_i = int(row.iloc[wt.COL["onset_index"]]) - 1
        offset_i = int(row.iloc[wt.COL["offset_index"]])
        onset_i = max(0, min(n_samples - 1, onset_i))
        offset_i = max(onset_i, min(n_samples, offset_i))
        shifts.append({
            "onset_i": onset_i,
            "offset_i": offset_i,
            "onset_x": float(row.iloc[wt.COL["onset_x"]]),
            "onset_y": float(row.iloc[wt.COL["onset_y"]]),
            "offset_x": float(row.iloc[wt.COL["offset_x"]]),
            "offset_y": float(row.iloc[wt.COL["offset_y"]]),
            "fix_x": float(row.iloc[wt.COL["fix_mean_x"]]),
            "fix_y": float(row.iloc[wt.COL["fix_mean_y"]]),
            "type": int(row.iloc[wt.COL["shift_type"]]),
        })

    for index, shift in enumerate(shifts):
        a = shift["onset_i"]
        b = shift["offset_i"]
        if b > a:
            ramp = np.linspace(0.0, 1.0, b - a)
            x_deg[a:b] = shift["onset_x"] + ramp * (shift["offset_x"] - shift["onset_x"])
            y_deg[a:b] = shift["onset_y"] + ramp * (shift["offset_y"] - shift["onset_y"])
            state[a:b] = 2 if shift["type"] == 2 else 1

        fix_end = n_samples
        if index + 1 < len(shifts):
            fix_end = shifts[index + 1]["onset_i"]
        fix_end = max(fix_end, b)
        x_deg[b:fix_end] = shift["fix_x"]
        y_deg[b:fix_end] = shift["fix_y"]
        state[b:fix_end] = 0

    x_deg = np.nan_to_num(x_deg, nan=0.0)
    y_deg = np.nan_to_num(y_deg, nan=0.0)
    return t_ms, x_deg, y_deg, state, shifts


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--data", default="data/vs/wagner/data/dat_cond1.csv")
    parser.add_argument("--participant", type=int, required=True)
    parser.add_argument("--trial", type=int, required=True)
    args = parser.parse_args()

    trial = wt.load_trial(args.data, args.participant, args.trial)
    t_ms, x_deg, y_deg, state, shifts = build(trial)

    out_dir = f"{os.path.dirname(args.data)}/gaze"
    os.makedirs(out_dir, exist_ok = True)
    out = f"{out_dir}/{trial['participant']}_{trial['trial']}.csv"

    with open(out, "w") as handle:
        handle.write("t_ms,x_deg,y_deg,state\n")
        for i in range(len(t_ms)):
            handle.write(f"{t_ms[i]},{x_deg[i]:.4f},{y_deg[i]:.4f},{state[i]}\n")

    print(f"participant {trial['participant']}, trial {trial['trial']}: "
          f"{len(t_ms)} samples, {len(shifts)} shifts")
    print(f"x range {x_deg.min():.2f} to {x_deg.max():.2f} deg, "
          f"y range {y_deg.min():.2f} to {y_deg.max():.2f} deg")
    for shift in shifts:
        print(f"  shift {shift['onset_i']:4d}-{shift['offset_i']:4d} ms, "
              f"type {shift['type']}, "
              f"({shift['onset_x']:.2f},{shift['onset_y']:.2f}) -> "
              f"({shift['offset_x']:.2f},{shift['offset_y']:.2f})")
    print(f"wrote {out}")


if __name__ == "__main__":
    main()
