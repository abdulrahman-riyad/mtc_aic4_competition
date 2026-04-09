import argparse
import json
import os

import cv2
import numpy as np

import _init_paths
from lib.mtc_utils import load_split_entries
from lib.test.evaluation import get_dataset
from lib.test.evaluation.environment import env_settings
from lib.test.evaluation.tracker import Tracker


def parse_args():
    parser = argparse.ArgumentParser(description="Render MTC tracking results to frames and videos.")
    parser.add_argument("tracker_name", type=str, help="Tracker name, e.g. sutrack.")
    parser.add_argument("tracker_param", type=str, help="Tracker config name, e.g. sutrack_mtc_rtl_b224.")
    parser.add_argument("--runid", type=int, default=None, help="Optional tracker run id.")
    parser.add_argument("--dataset_name", type=str, default="mtc_val", help="Dataset alias to render.")
    parser.add_argument(
        "--output_dir",
        type=str,
        default=None,
        help="Directory where rendered frames and videos are saved. Defaults to <save_dir>/test/rendered/<dataset>_<tracker>_<param>.",
    )
    parser.add_argument("--fps_override", type=float, default=None, help="Override output video FPS.")
    parser.add_argument("--skip_videos", action="store_true", help="Only save rendered frames.")
    return parser.parse_args()


def load_prediction_boxes(result_path):
    boxes = np.loadtxt(result_path, delimiter="\t", ndmin=2)
    return boxes.reshape(-1, 4)


def result_path_for_sequence(results_dir, seq):
    return os.path.join(results_dir, *seq.name.split("/")) + ".txt"


def load_native_fps_map(dataset_name, metadata_path):
    if dataset_name == "mtc_public_lb":
        split = "public_lb"
    else:
        split = "train"
    entries = load_split_entries(metadata_path, split)
    return {sequence_key: float(entry.get("native_fps", 30.0)) for sequence_key, entry in entries.items()}


def draw_box(image, box, color, label):
    x, y, w, h = [int(round(float(v))) for v in box]
    cv2.rectangle(image, (x, y), (x + w, y + h), color, 2)
    cv2.putText(image, label, (x, max(18, y - 6)), cv2.FONT_HERSHEY_SIMPLEX, 0.55, color, 2)


def render_sequence(seq, pred_boxes, fps, output_dir, save_video=True):
    frames_root = os.path.join(output_dir, "frames", *seq.name.split("/"))
    os.makedirs(frames_root, exist_ok=True)

    writer = None
    video_path = None

    if save_video:
        video_path = os.path.join(output_dir, "videos", *seq.name.split("/")) + ".mp4"
        os.makedirs(os.path.dirname(video_path), exist_ok=True)

    gt_boxes = None if seq.ground_truth_rect is None else np.asarray(seq.ground_truth_rect)
    frame_count = min(len(seq.frames), pred_boxes.shape[0])

    written_frames = []
    for frame_idx in range(frame_count):
        frame = cv2.imread(seq.frames[frame_idx], cv2.IMREAD_COLOR)
        if frame is None:
            raise FileNotFoundError("Failed to read frame {}".format(seq.frames[frame_idx]))

        draw_box(frame, pred_boxes[frame_idx], (0, 255, 0), "pred")
        if gt_boxes is not None:
            draw_box(frame, gt_boxes[frame_idx], (0, 0, 255), "gt")
        cv2.putText(
            frame,
            "frame {:05d}".format(frame_idx),
            (16, 28),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.7,
            (255, 255, 255),
            2,
        )

        frame_path = os.path.join(frames_root, "{:08d}.jpg".format(frame_idx))
        if not cv2.imwrite(frame_path, frame):
            raise RuntimeError("Failed to write rendered frame {}".format(frame_path))
        written_frames.append(frame_path)

        if save_video:
            if writer is None:
                height, width = frame.shape[:2]
                writer = cv2.VideoWriter(
                    video_path,
                    cv2.VideoWriter_fourcc(*"mp4v"),
                    float(fps),
                    (width, height),
                )
                if not writer.isOpened():
                    raise RuntimeError("Failed to open video writer for {}".format(video_path))
            writer.write(frame)

    if writer is not None:
        writer.release()

    return {
        "sequence_name": seq.name,
        "frame_count": frame_count,
        "frames_dir": frames_root,
        "video_path": video_path,
        "fps": fps,
    }


def main():
    args = parse_args()
    settings = env_settings()
    tracker = Tracker(args.tracker_name, args.tracker_param, args.dataset_name, args.runid)
    dataset = get_dataset(args.dataset_name)

    output_dir = args.output_dir or os.path.join(
        settings.save_dir,
        "test",
        "rendered",
        "{}_{}_{}".format(args.dataset_name, args.tracker_name, args.tracker_param),
    )
    output_dir = os.path.realpath(output_dir)
    os.makedirs(output_dir, exist_ok=True)

    fps_map = load_native_fps_map(args.dataset_name, settings.mtc_metadata_path)
    render_manifest = []

    for seq in dataset:
        result_path = result_path_for_sequence(tracker.results_dir, seq)
        if not os.path.isfile(result_path):
            raise FileNotFoundError("Missing tracking result for {} at {}".format(seq.name, result_path))

        pred_boxes = load_prediction_boxes(result_path)
        fps = args.fps_override or fps_map.get(seq.name, 30.0)
        sequence_summary = render_sequence(
            seq,
            pred_boxes,
            fps=fps,
            output_dir=output_dir,
            save_video=not args.skip_videos,
        )
        render_manifest.append(sequence_summary)
        print("Rendered {}".format(seq.name))

    manifest_path = os.path.join(output_dir, "render_manifest.json")
    with open(manifest_path, "w", encoding="utf-8") as f:
        json.dump(render_manifest, f, indent=2)

    print("Wrote {}".format(manifest_path))


if __name__ == "__main__":
    main()
