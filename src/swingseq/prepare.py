"""Convert GolfDB's golfDB.mat into data/annotations.json and check it against the clips.

Event frame numbers in the .mat refer to the original YouTube video. The
preprocessed clips start at the first of the 10 numbers, so we subtract it.
"""

from __future__ import annotations

import argparse
import json
from collections import Counter
from pathlib import Path

import cv2
from scipy.io import loadmat


def parse_mat(path: str | Path) -> list[dict]:
    rows = loadmat(str(path))["golfDB"][0]
    records = []
    for r in rows:
        events = [int(e) for e in r["events"][0]]
        records.append(
            {
                "id": int(r["id"][0, 0]),
                "youtube_id": str(r["youtube_id"][0]),
                "player": str(r["player"][0]),
                "sex": str(r["sex"][0]),
                "club": str(r["club"][0]),
                "view": str(r["view"][0]),
                "slow": int(r["slow"][0, 0]),
                "events": [e - events[0] for e in events],
                "bbox": [float(b) for b in r["bbox"][0]],
                "split": int(r["split"][0, 0]),
            }
        )
    return records


def frame_count(path: Path) -> int:
    cap = cv2.VideoCapture(str(path))
    n = 0
    while cap.grab():
        n += 1
    cap.release()
    return n


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--mat", default="data/raw/golfDB.mat")
    p.add_argument("--videos", default="data/videos_160")
    p.add_argument("--out", default="data/annotations.json")
    args = p.parse_args()

    records = parse_mat(args.mat)
    missing, mismatched = [], []
    for rec in records:
        path = Path(args.videos) / f"{rec['id']}.mp4"
        if not path.exists():
            missing.append(rec["id"])
            continue
        rec["frames"] = frame_count(path)
        expected = rec["events"][-1] + 1
        if abs(rec["frames"] - expected) > 1:
            mismatched.append((rec["id"], rec["frames"], expected))
        if rec["events"] != sorted(rec["events"]):
            mismatched.append((rec["id"], "events not in order", rec["events"]))

    Path(args.out).write_text(json.dumps(records))
    print(f"{len(records)} videos -> {args.out}")
    print("per split:", dict(sorted(Counter(r["split"] for r in records).items())))
    print("slow motion:", sum(r["slow"] for r in records))
    print("views:", dict(Counter(r["view"] for r in records)))
    frames = sorted(r["frames"] for r in records if "frames" in r)
    print(f"frames per clip: min {frames[0]}, median {frames[len(frames) // 2]}, max {frames[-1]}")
    print(f"missing videos: {len(missing)}; frame-count or order problems: {len(mismatched)}")
    for m in mismatched[:10]:
        print("  ", m)


if __name__ == "__main__":
    main()
