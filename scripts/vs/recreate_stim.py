"""Recreate the search display that one participant saw on one trial.

    python "Recreate Wagner Stimulus.py" --participant 3 --trial 22 --out out.png

Stimulus geometry, colours and gap sizes come from Wagner et al. (2023),
pp. 3-4. Item positions come from the data file (columns 31-66).

Targets are axis-aligned rectangles with a gap on one long side; distractors
are diagonal rectangles with no gap; the mask is all orientations superimposed
(p. 3). The only thing not in the release is which diagonal each distractor
took, 45 or 135 deg, drawn from a seeded random choice. The two are mirror
images with identical luminance and spatial frequency, so they do not change
the salience of the display, only its exact pixels.

Ring colour follows the paper's counterbalancing by participant parity, which
assumes the file's participant column is the experiment's participant number.
"""

import os
import math
import random
import argparse

from PIL import Image, ImageDraw

import wagner_trial as wt

SUPERSAMPLE = 3


def rectangle_segments(center_deg, gap_side, long_deg, short_deg, gap_deg):
    """Return the four sides of a rectangle as degree-space segments.

    Local frame: long axis on x, short axis on y. The gap sits on one long side.
    gap_side: 1 lower, 2 upper, 3 left, 4 right.
    """
    half_long = long_deg / 2.0
    half_short = short_deg / 2.0
    half_gap = gap_deg / 2.0

    # Left and right gaps need the long axis vertical.
    theta = 0.0 if gap_side in (1, 2) else 90.0
    # After a 90 deg rotation the local top side faces screen left.
    gap_on_top = gap_side in (2, 3)

    corners = {
        "tl": (-half_long, half_short),
        "tr": (half_long, half_short),
        "bl": (-half_long, -half_short),
        "br": (half_long, -half_short),
    }

    # Every gap sits on a long side, so there are only two cases: the gap is on
    # the local top long side, or on the local bottom one. The other long side is
    # drawn whole, and it must be the opposite one, never the gapped side again.
    segments = []
    gapped_side = "top" if gap_on_top else "bottom"
    if gapped_side == "top":
        segments.append(((-half_long, half_short), (-half_gap, half_short)))
        segments.append(((half_gap, half_short), (half_long, half_short)))
        segments.append((corners["bl"], corners["br"]))   # bottom, intact
    else:
        segments.append(((-half_long, -half_short), (-half_gap, -half_short)))
        segments.append(((half_gap, -half_short), (half_long, -half_short)))
        segments.append((corners["tl"], corners["tr"]))   # top, intact

    segments.append((corners["tl"], corners["bl"]))   # left
    segments.append((corners["tr"], corners["br"]))   # right

    angle = math.radians(theta)
    cos_a = math.cos(angle)
    sin_a = math.sin(angle)

    out = []
    for start, end in segments:
        pair = []
        for lx, ly in (start, end):
            x = lx * cos_a - ly * sin_a + center_deg[0]
            y = lx * sin_a + ly * cos_a + center_deg[1]
            pair.append((x, y))
        out.append(tuple(pair))
    return out


def plain_segments(center_deg, theta_deg, long_deg, short_deg):
    """Return the four sides of a gapless rectangle rotated by theta_deg."""
    half_long = long_deg / 2.0
    half_short = short_deg / 2.0

    corners = [(-half_long, -half_short), (half_long, -half_short),
               (half_long, half_short), (-half_long, half_short)]

    angle = math.radians(theta_deg)
    cos_a = math.cos(angle)
    sin_a = math.sin(angle)

    out = []
    for index in range(4):
        pair = []
        for lx, ly in (corners[index], corners[(index + 1) % 4]):
            x = lx * cos_a - ly * sin_a + center_deg[0]
            y = lx * sin_a + ly * cos_a + center_deg[1]
            pair.append((x, y))
        out.append(tuple(pair))
    return out


def draw_ring(draw, item, colour, scale):
    px_per_deg = wt.PX_PER_DEG * scale

    cx, cy = wt.deg_to_px(item["x"], item["y"])
    cx *= scale
    cy *= scale

    radius = wt.RING_DIAMETER_DEG / 2.0 * px_per_deg
    ring_width = max(1, int(round(wt.RING_THICKNESS_DEG * px_per_deg)))
    draw.ellipse([cx - radius, cy - radius, cx + radius, cy + radius],
                 outline=colour, width=ring_width)


def draw_rect(draw, segments, scale, offset=0.0):
    """Draw rectangle sides; offset shifts every point by that many pixels."""
    px_per_deg = wt.PX_PER_DEG * scale
    line_width = max(1, int(round(wt.RECT_THICKNESS_DEG * px_per_deg)))

    for start, end in segments:
        sx, sy = wt.deg_to_px(start[0], start[1])
        ex, ey = wt.deg_to_px(end[0], end[1])
        draw.line([sx * scale + offset, sy * scale + offset,
                   ex * scale + offset, ey * scale + offset],
                  fill=wt.RECT_GREY, width=line_width)


def draw_crisp_rect(image, segments):
    """Draw a target rectangle at 1 px on the finished frame, without anti-aliasing.

    The paper applied anti-aliasing to the circle outline and the rectangle, but
    not to a target's long sides or to the two edges confining the gap (p. 26),
    because smoothing there would blur the 0.08 vs 0.05 deg difference.
    """
    draw = ImageDraw.Draw(image)
    for start, end in segments:
        sx, sy = wt.deg_to_px(start[0], start[1])
        ex, ey = wt.deg_to_px(end[0], end[1])
        draw.line([round(sx), round(sy), round(ex), round(ey)],
                  fill=wt.RECT_GREY, width=1)


def render(trial, seed=0):
    rng = random.Random(seed)
    scale = SUPERSAMPLE
    crisp_rects = []

    image = Image.new("RGB",
                      (wt.SCREEN_W_PX * scale, wt.SCREEN_H_PX * scale),
                      wt.BACKGROUND)
    draw = ImageDraw.Draw(image)

    colours = wt.ring_colour(trial["participant"])
    easy = trial["target_kind"] == 1

    # Fixation cross at screen center, 0.60 deg overall.
    px_per_deg = wt.PX_PER_DEG * scale
    cx = wt.SCREEN_W_PX / 2.0 * scale
    cy = wt.SCREEN_H_PX / 2.0 * scale
    reach = 0.30 * px_per_deg
    width = max(1, int(round(0.02 * px_per_deg)))
    draw.line([cx - reach, cy, cx + reach, cy], fill=(0, 0, 0), width=width)
    draw.line([cx, cy - reach, cx, cy + reach], fill=(0, 0, 0), width=width)

    for item in trial["items"]:
        role = item["role"]
        is_easy_set = role.startswith("easy")
        colour = colours[is_easy_set]
        gap_deg = wt.GAP_EASY_DEG if is_easy_set else wt.GAP_DIFFICULT_DEG
        role = item["role"]
        is_easy_set = role.startswith("easy")
        colour = colours[is_easy_set]
        gap_deg = wt.GAP_EASY_DEG if is_easy_set else wt.GAP_DIFFICULT_DEG

        center = (item["x"], item["y"])
        draw_ring(draw, item, colour, scale)

        if role.endswith("target"):
            gap_side = trial["gap_easy"] if role == "easy_target" else trial["gap_difficult"]
            gap_side = gap_side or 1
            segments = rectangle_segments(center, gap_side, wt.RECT_LONG_DEG,
                                          wt.RECT_SHORT_DEG, gap_deg)
            crisp_rects.append(segments)
        else:
            # Not recorded: which diagonal the distractor took.
            theta = rng.choice([45.0, 135.0])
            segments = plain_segments(center, theta, wt.RECT_LONG_DEG,
                                      wt.RECT_SHORT_DEG)
            draw_rect(draw, segments, scale)

    image = image.resize((wt.SCREEN_W_PX, wt.SCREEN_H_PX), Image.LANCZOS)
    for segments in crisp_rects:
        draw_crisp_rect(image, segments)
    return image


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--data", default="data/vs/wagner/data/dat_cond1.csv")
    parser.add_argument("--participant", type=int, required=True)
    parser.add_argument("--trial", type=int, required=True)
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args()

    trial = wt.load_trial(args.data, args.participant, args.trial)
    image = render(trial, seed=args.seed)

    out_dir = f"{os.path.dirname(args.data)}/stim"
    os.makedirs(out_dir, exist_ok=True)
    out = f"{out_dir}/{trial['participant']}_{trial['trial']}.png"
    
    image.save(out)

    target = [i for i in trial["items"] if "target" in i["role"]][0]
    print(f"participant {trial['participant']}, trial {trial['trial']}, "
          f"condition {trial['condition']}, {len(trial['items'])} items")
    print(f"target {target['role']} at ({target['x']:.2f}, {target['y']:.2f}) deg, "
          f"gap {trial['gap_easy'] if trial['target_kind'] == 1 else trial['gap_difficult']}")
    print(f"wrote {out}")


if __name__ == "__main__":
    main()
