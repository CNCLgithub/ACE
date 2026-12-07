"""Overlay a reconstructed gaze trajectory on the recreated display.

    python "Overlay Wagner Gaze.py" --stimulus stim.png --trajectory traj.csv --out overlay.png

The two inputs share a coordinate system already: stimulus positions and gaze
positions are both in degrees from screen center, so there is no registration
step. Fixations are numbered in order and scaled by duration.
"""

import os
import csv
import math
import argparse

from PIL import Image, ImageDraw

import wagner_trial as wt

GAZE = (255, 0, 255)
HALO = (255, 255, 255)
FIXATION = (255, 140, 0)


def read_trajectory(path):
    samples = []
    with open(path) as handle:
        reader = csv.DictReader(handle)
        for row in reader:
            samples.append((int(row["t_ms"]), float(row["x_deg"]),
                            float(row["y_deg"]), int(row["state"])))
    return samples


def find_fixations(samples):
    fixations = []
    start = None
    for index, sample in enumerate(samples):
        if sample[3] == 0 and start is None:
            start = index
        if sample[3] != 0 and start is not None:
            fixations.append((start, index))
            start = None
    if start is not None:
        fixations.append((start, len(samples)))
    return fixations


def draw_overlay(image, samples, scale=1.0, jobs=None):
    draw = ImageDraw.Draw(image)
    fixations = find_fixations(samples)

    points = []
    for _, x, y, _state in samples:
        px, py = wt.deg_to_px(x, y)
        points.append((px, py))

    # Path: white halo underneath, magenta on top.
    if len(points) > 1:
        draw.line(points, fill=HALO, width=6)
        draw.line(points, fill=GAZE, width=3)

    for number, (a, b) in enumerate(fixations, start=1):
        mid = samples[(a + b) // 2]
        duration = b - a
        px, py = wt.deg_to_px(mid[1], mid[2])
        radius = 4 + 0.02 * duration
        draw.ellipse([px - radius, py - radius, px + radius, py + radius],
                     outline=FIXATION, width=2)

    return image, fixations


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--data", default="data/vs/wagner/data")
    parser.add_argument("--participant", type=int, required=True)
    parser.add_argument("--trial", type=int, required=True)
    parser.add_argument("--zoom", type=float, default=0.0,
                        help="if > 0, also write a crop around the gaze path at this magnification")
    parser.add_argument("--shift-x", type=float, default=0.0,
                        help="add to every gaze x, for a measured per-subject offset")
    parser.add_argument("--shift-y", type=float, default=0.0,
                        help="add to every gaze y, for a measured per-subject offset")
    args = parser.parse_args()

    img_path = f"{args.data}/stim/{args.participant}_{args.trial}.png"
    gaze_path = f"{args.data}/gaze/{args.participant}_{args.trial}.csv"

    image = Image.open(img_path).convert("RGB")
    samples = read_trajectory(gaze_path)
    samples = [(t, x + args.shift_x, y + args.shift_y, state)
               for t, x, y, state in samples]


    out_dir = f"{args.data}/overlay"
    os.makedirs(out_dir, exist_ok = True)
    out = f"{out_dir}/{args.participant}_{args.trial}.png"

    image, fixations = draw_overlay(image, samples)
    image.save(out)

    xs = [sample[1] for sample in samples]
    ys = [sample[2] for sample in samples]
    print(f"{len(samples)} samples, {len(fixations)} fixations")
    for number, (a, b) in enumerate(fixations, start=1):
        mid = samples[(a + b) // 2]
        print(f"  fixation {number}: {b - a:4d} ms at ({mid[1]:.2f}, {mid[2]:.2f}) deg")
    print(f"gaze bounding box x [{min(xs):.2f}, {max(xs):.2f}], "
          f"y [{min(ys):.2f}, {max(ys):.2f}] deg")

    if args.zoom > 0:
        x0, y0 = wt.deg_to_px(min(xs) - 2, max(ys) + 2)
        x1, y1 = wt.deg_to_px(max(xs) + 2, min(ys) - 2)
        box = (max(0, int(x0)), max(0, int(y0)),
               min(image.width, int(x1)), min(image.height, int(y1)))
        crop = image.crop(box)
        crop = crop.resize((int(crop.width * args.zoom), int(crop.height * args.zoom)),
                           Image.LANCZOS)
        zoom_path = out.replace(".png", " zoom.png")
        crop.save(zoom_path)
        print(f"wrote {zoom_path}")

    print(f"wrote {out}")


if __name__ == "__main__":
    main()
