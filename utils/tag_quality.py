"""Compare detection quality between visible tags, e.g. a blurry print against sharp ones.

For each tag it reports detection rate, decision margin, corner jitter, pose jitter,
and the blur width of the black square's outer edge measured in the image. Tags at
similar distances from the camera can be compared directly.

Run from the repository root:
    python -m utils.tag_quality --config config/mediumtags.yaml --seconds 10
"""

import argparse
import time
from pathlib import Path

import cv2
import numpy as np

from src.camera import RealSenseCamera
from src.config import load_config
from src.detection import TagPipeline, has_valid_pose

# tag36h11: the black square is 8 modules across (6 data + 1 black border each side).
MODULES_ACROSS_BLACK_SQUARE = 8
PIXEL_CENTRE_OFFSET = 0.5


def edge_profiles(gray, corners, samples_per_edge=40, half_width_modules=0.6, steps=49):
    """Sample intensity profiles across each of the black square's four edges.

    Profiles run along the edge normal, from inside the black border (negative
    offsets) to the white border outside (positive offsets), and are averaged
    along the middle 60% of each edge to avoid the corners.

    Returns:
        offsets_px: (steps,) offsets from the detected edge line, in pixels.
        profiles:   (4, steps) mean intensity profile per edge.
    """
    # The detector's corners put pixel centres at +0.5; cv2.remap puts them at 0.
    corners = np.asarray(corners, dtype=np.float64) - PIXEL_CENTRE_OFFSET
    centre = corners.mean(axis=0)
    side_px = np.mean([np.linalg.norm(corners[i] - corners[(i + 1) % 4]) for i in range(4)])
    module_px = side_px / MODULES_ACROSS_BLACK_SQUARE
    offsets_px = np.linspace(-half_width_modules, half_width_modules, steps) * module_px

    profiles = []
    for i in range(4):
        start, end = corners[i], corners[(i + 1) % 4]
        direction = (end - start) / np.linalg.norm(end - start)
        normal = np.array([-direction[1], direction[0]])
        if np.dot(normal, (start + end) / 2 - centre) < 0:
            normal = -normal  # point outward, toward the white border
        t = np.linspace(0.2, 0.8, samples_per_edge)
        points = start + np.outer(t, end - start)  # (samples, 2)
        grid = points[:, None, :] + offsets_px[None, :, None] * normal[None, None, :]
        map_x = grid[..., 0].astype(np.float32)
        map_y = grid[..., 1].astype(np.float32)
        sampled = cv2.remap(gray, map_x, map_y, cv2.INTER_LINEAR)
        profiles.append(sampled.astype(np.float64).mean(axis=0))
    return offsets_px, np.asarray(profiles)


def edge_metrics(offsets_px, profile):
    """Return (10-90% rise width px, 50% crossing offset px, contrast) of one edge profile.

    The crossing offset says where the image's edge sits relative to the detector's
    fitted edge line: positive means the edge in the image lies outside it.
    """
    dark = np.median(profile[: len(profile) // 5])
    bright = np.median(profile[-len(profile) // 5:])
    contrast = bright - dark
    if contrast <= 5:
        return np.nan, np.nan, contrast
    normalised = np.maximum.accumulate((profile - dark) / contrast)  # force monotonic

    def crossing(level):
        """Interpolated offset where the normalised profile first reaches level."""
        index = np.searchsorted(normalised, level)
        index = np.clip(index, 1, len(normalised) - 1)
        x0, x1 = offsets_px[index - 1], offsets_px[index]
        y0, y1 = normalised[index - 1], normalised[index]
        return x0 if y1 == y0 else x0 + (level - y0) * (x1 - x0) / (y1 - y0)

    return crossing(0.9) - crossing(0.1), crossing(0.5), contrast


def rotation_spread_deg(rotations):
    """Return the RMS angle in degrees of each rotation from their chordal mean."""
    mean = np.mean(rotations, axis=0)
    u, _, vt = np.linalg.svd(mean)
    mean = u @ vt
    angles = []
    for rotation in rotations:
        cos_angle = (np.trace(mean.T @ rotation) - 1) / 2
        angles.append(np.degrees(np.arccos(np.clip(cos_angle, -1, 1))))
    return float(np.sqrt(np.mean(np.square(angles))))


def main():
    """Capture frames, collect per-tag statistics, and print a comparison table."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", required=True)
    parser.add_argument("--seconds", type=float, default=10.0)
    parser.add_argument("--out-dir", default=None, help="Save an annotated frame and tag crops here")
    args = parser.parse_args()

    config = load_config(args.config)
    trackers = config.build_trackers()
    camera = RealSenseCamera(config.camera)
    pipeline = TagPipeline(
        trackers,
        camera.camera_params,
        config.tag_size_m,
        tag_family=config.tag_family,
        decision_margin=config.decision_margin,
        reference_id=config.reference_tag,
        tag_sizes_m=config.tag_sizes_m,
    )

    stats = {}
    frames = 0
    last_frame = None
    last_tags = {}
    try:
        for _ in range(15):  # let exposure settle
            camera.read()
        end_time = time.monotonic() + args.seconds
        while time.monotonic() < end_time:
            frame = camera.read()
            if frame is None:
                continue
            frames += 1
            gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
            raw = pipeline.detector.detect(
                gray, estimate_tag_pose=True,
                camera_params=pipeline.camera_params, tag_size=pipeline.tag_size_m,
            )
            frame_tags = {}
            for tag in raw:
                if tag.tag_id not in pipeline.allowed_ids:
                    continue
                s = stats.setdefault(tag.tag_id, {
                    "seen": 0, "accepted": 0, "margin": [], "hamming": [], "corners": [],
                    "pos": [], "rot": [], "pose_err": [], "blur": [], "offset": [],
                    "contrast": [], "side_px": [],
                })
                s["seen"] += 1
                s["margin"].append(tag.decision_margin)
                s["hamming"].append(tag.hamming)
                if tag.decision_margin <= pipeline.decision_margin or not has_valid_pose(tag):
                    continue
                s["accepted"] += 1
                frame_tags[tag.tag_id] = tag
                scale = pipeline.tag_sizes_m.get(tag.tag_id, pipeline.tag_size_m) / pipeline.tag_size_m
                s["corners"].append(np.asarray(tag.corners, dtype=np.float64))
                s["pos"].append(np.asarray(tag.pose_t, dtype=np.float64).reshape(3) * scale)
                s["rot"].append(np.asarray(tag.pose_R, dtype=np.float64))
                s["pose_err"].append(tag.pose_err)
                offsets, profiles = edge_profiles(gray, tag.corners)
                widths, crossings, contrasts = zip(*(edge_metrics(offsets, p) for p in profiles))
                s["blur"].append(widths)
                s["offset"].append(crossings)
                s["contrast"].append(np.mean(contrasts))
                c = np.asarray(tag.corners)
                s["side_px"].append(np.mean([np.linalg.norm(c[i] - c[(i + 1) % 4]) for i in range(4)]))
            last_frame, last_tags = frame, frame_tags
    finally:
        camera.close()

    print(f"{frames} frames, decision margin threshold {pipeline.decision_margin}\n")
    header = (f"{'tag':>3} {'dist':>6} {'side':>5} {'det%':>5} {'margin':>11} {'ham':>4} "
              f"{'crnr':>5} {'pos jit':>8} {'z jit':>6} {'rot':>5} {'blur':>5} {'blur':>5} "
              f"{'edge':>6} {'contr':>5}")
    units = (f"{'':>3} {'m':>6} {'px':>5} {'':>5} {'mean±sd':>11} {'':>4} "
             f"{'px':>5} {'mm':>8} {'mm':>6} {'deg':>5} {'px':>5} {'mod':>5} "
             f"{'px':>6} {'':>5}")
    print(header)
    print(units)
    for tag_id in sorted(stats):
        s = stats[tag_id]
        margin = np.asarray(s["margin"])
        if s["accepted"] < 2:
            print(f"{tag_id:>3} {'':>6} {'':>5} {100 * s['accepted'] / frames:>5.0f} "
                  f"{margin.mean():>5.1f}±{margin.std():<5.1f} (too few accepted detections)")
            continue
        corners = np.asarray(s["corners"])
        corner_jitter = np.linalg.norm(corners.std(axis=0), axis=1).mean()
        pos = np.asarray(s["pos"])
        side_px = np.mean(s["side_px"])
        blur = np.nanmean(np.asarray(s["blur"]))
        module_px = side_px / MODULES_ACROSS_BLACK_SQUARE
        print(f"{tag_id:>3} {np.linalg.norm(pos.mean(axis=0)):>6.3f} {side_px:>5.0f} "
              f"{100 * s['accepted'] / frames:>5.0f} {margin.mean():>5.1f}±{margin.std():<5.1f} "
              f"{np.mean(s['hamming']):>4.2f} {corner_jitter:>5.3f} "
              f"{np.linalg.norm(pos.std(axis=0)) * 1000:>8.3f} {pos[:, 2].std() * 1000:>6.3f} "
              f"{rotation_spread_deg(s['rot']):>5.2f} {blur:>5.2f} {blur / module_px:>5.2f} "
              f"{np.nanmean(np.asarray(s['offset'])):>+6.2f} {np.mean(s['contrast']):>5.0f}")

    print("\nPer-edge blur width (px) and 50% edge offset from detected line (px), "
          "edges in detector corner order:")
    for tag_id in sorted(stats):
        s = stats[tag_id]
        if s["accepted"] < 2:
            continue
        blur = np.nanmean(np.asarray(s["blur"]), axis=0)
        offset = np.nanmean(np.asarray(s["offset"]), axis=0)
        print(f"  tag {tag_id}: blur " + " ".join(f"{b:5.2f}" for b in blur)
              + "   offset " + " ".join(f"{o:+5.2f}" for o in offset))

    if args.out_dir and last_frame is not None:
        out_dir = Path(args.out_dir)
        out_dir.mkdir(parents=True, exist_ok=True)
        annotated = last_frame.copy()
        for tag_id, tag in last_tags.items():
            corners = np.asarray(tag.corners)
            cv2.polylines(annotated, [corners.astype(np.int32)], True, (0, 255, 0), 1)
            cv2.putText(annotated, str(tag_id), tuple(corners.mean(axis=0).astype(int)),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 0, 255), 2)
            x0, y0 = np.floor(corners.min(axis=0) - 0.4 * np.ptp(corners, axis=0)).astype(int)
            x1, y1 = np.ceil(corners.max(axis=0) + 0.4 * np.ptp(corners, axis=0)).astype(int)
            crop = last_frame[max(y0, 0):y1, max(x0, 0):x1]
            if crop.size:
                crop = cv2.resize(crop, None, fx=6, fy=6, interpolation=cv2.INTER_NEAREST)
                cv2.imwrite(str(out_dir / f"tag_{tag_id}_crop.png"), crop)
        cv2.imwrite(str(out_dir / "annotated.png"), annotated)
        print(f"\nSaved images to {out_dir}")


if __name__ == "__main__":
    main()
