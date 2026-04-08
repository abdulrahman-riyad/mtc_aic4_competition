import argparse
import json
import os
from collections import OrderedDict

import _init_paths
from lib.mtc_utils import count_prepared_frames, get_frame_path, get_sequence_frame_dir, load_split_entries


def parse_args():
    parser = argparse.ArgumentParser(description="Extract MTC videos into indexed frame folders.")
    parser.add_argument("--data_root", type=str, required=True, help="Path to the MTC competition data root.")
    parser.add_argument("--frames_dir", type=str, required=True, help="Directory used to cache extracted frames.")
    parser.add_argument(
        "--metadata_path",
        type=str,
        default=None,
        help="Path to dataset_metadata.json. Defaults to <data_root>/metadata/dataset_metadata.json.",
    )
    parser.add_argument(
        "--splits",
        nargs="+",
        default=["train", "public_lb"],
        choices=["train", "public_lb"],
        help="Dataset splits to preprocess.",
    )
    parser.add_argument("--overwrite", action="store_true", help="Re-extract sequences even if cached frames exist.")
    parser.add_argument("--limit", type=int, default=None, help="Optional limit on the number of sequences per split.")
    parser.add_argument("--jpg_quality", type=int, default=95, help="JPEG quality used when writing frames.")
    parser.add_argument("--strict", action="store_true", help="Stop on the first extraction failure.")
    return parser.parse_args()


def extract_sequence_frames(data_root, frames_dir, split, sequence_key, entry, overwrite=False, jpg_quality=95):
    try:
        import cv2
    except ImportError as exc:
        raise ImportError("OpenCV is required for MTC frame extraction. Install opencv-python in the SUTrack env.") from exc

    video_path = os.path.join(data_root, entry["video_path"].replace("/", os.sep))
    if not os.path.isfile(video_path):
        raise FileNotFoundError("Missing MTC video: {}".format(video_path))

    frame_dir = get_sequence_frame_dir(frames_dir, split, sequence_key)
    expected_frames = entry["n_frames"]

    if (not overwrite) and count_prepared_frames(frame_dir) == expected_frames:
        return {
            "sequence_key": sequence_key,
            "split": split,
            "frame_dir": frame_dir,
            "n_frames_expected": expected_frames,
            "n_frames_extracted": expected_frames,
            "video_path": video_path,
            "cached": True,
        }

    os.makedirs(frame_dir, exist_ok=True)
    if overwrite:
        existing = [name for name in os.listdir(frame_dir) if name.lower().endswith(".jpg")]
        for name in existing:
            os.remove(os.path.join(frame_dir, name))

    capture = cv2.VideoCapture(video_path)
    if not capture.isOpened():
        raise RuntimeError("Unable to open video: {}".format(video_path))

    frame_id = 0
    try:
        while True:
            ok, frame = capture.read()
            if not ok:
                break
            frame_path = get_frame_path(frame_dir, frame_id)
            if not cv2.imwrite(frame_path, frame, [int(cv2.IMWRITE_JPEG_QUALITY), int(jpg_quality)]):
                raise RuntimeError("Failed to write frame: {}".format(frame_path))
            frame_id += 1
    finally:
        capture.release()

    if frame_id != expected_frames:
        raise RuntimeError(
            "Frame count mismatch for {}: expected {}, extracted {}".format(sequence_key, expected_frames, frame_id)
        )

    return {
        "sequence_key": sequence_key,
        "split": split,
        "frame_dir": frame_dir,
        "n_frames_expected": expected_frames,
        "n_frames_extracted": frame_id,
        "video_path": video_path,
        "cached": False,
    }


def main():
    args = parse_args()
    data_root = os.path.realpath(args.data_root)
    frames_dir = os.path.realpath(args.frames_dir)
    metadata_path = (
        os.path.realpath(args.metadata_path)
        if args.metadata_path is not None
        else os.path.join(data_root, "metadata", "dataset_metadata.json")
    )

    os.makedirs(frames_dir, exist_ok=True)
    manifest = OrderedDict()
    failures = []

    for split in args.splits:
        entries = load_split_entries(metadata_path, split)
        if args.limit is not None:
            limited_keys = list(entries.keys())[: args.limit]
            entries = OrderedDict((sequence_key, entries[sequence_key]) for sequence_key in limited_keys)

        split_manifest = []
        for index, (sequence_key, entry) in enumerate(entries.items(), start=1):
            try:
                result = extract_sequence_frames(
                    data_root,
                    frames_dir,
                    split,
                    sequence_key,
                    entry,
                    overwrite=args.overwrite,
                    jpg_quality=args.jpg_quality,
                )
                split_manifest.append(result)
                status = "cached" if result["cached"] else "extracted"
                print("[{}/{}] {} {}".format(index, len(entries), status, sequence_key))
            except Exception as exc:
                failure = {
                    "split": split,
                    "sequence_key": sequence_key,
                    "video_path": entry["video_path"],
                    "error": str(exc),
                }
                failures.append(failure)
                print("[{}/{}] failed {} :: {}".format(index, len(entries), sequence_key, exc))
                if args.strict:
                    manifest[split] = split_manifest
                    failures_path = os.path.join(frames_dir, "failures.json")
                    with open(failures_path, "w", encoding="utf-8") as f:
                        json.dump(failures, f, indent=2)
                    raise
        manifest[split] = split_manifest

    manifest_path = os.path.join(frames_dir, "manifest.json")
    with open(manifest_path, "w", encoding="utf-8") as f:
        json.dump(manifest, f, indent=2)
    print("Wrote manifest to {}".format(manifest_path))
    failures_path = os.path.join(frames_dir, "failures.json")
    with open(failures_path, "w", encoding="utf-8") as f:
        json.dump(failures, f, indent=2)
    if failures:
        print("Completed with {} failed sequences. Details written to {}".format(len(failures), failures_path))
    else:
        print("No extraction failures.")


if __name__ == "__main__":
    main()
