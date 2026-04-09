import argparse
import glob
import json
import os
import subprocess
import sys
from datetime import datetime

import _init_paths
import yaml


def parse_args():
    parser = argparse.ArgumentParser(description="Run the end-to-end MTC RTL training/evaluation/render pipeline.")
    parser.add_argument("--workspace_dir", type=str, default=None, help="Workspace root. Defaults to the repository root.")
    parser.add_argument("--data_dir", type=str, default=None, help="MTC data root. Defaults to <workspace_dir>/data.")
    parser.add_argument("--save_dir", type=str, default=None, help="Artifact root. Defaults to <workspace_dir>.")
    parser.add_argument("--script_name", type=str, default="sutrack", help="Training script name.")
    parser.add_argument("--config_name", type=str, default="sutrack_mtc_rtl_b224", help="Experiment config name.")
    parser.add_argument("--tracker_name", type=str, default="sutrack", help="Tracker name for test/eval/render.")
    parser.add_argument("--dataset_name", type=str, default="mtc_val", help="Dataset alias for post-training evaluation.")
    parser.add_argument(
        "--steps",
        nargs="+",
        default=["prepare", "split", "train", "plot", "test", "eval", "render"],
        choices=["prepare", "split", "train", "plot", "test", "eval", "render"],
        help="Subset of pipeline steps to execute.",
    )
    parser.add_argument("--val_ratio", type=float, default=0.2, help="Validation ratio passed to create_mtc_splits.py.")
    parser.add_argument("--seed", type=int, default=2026, help="Random seed for split generation and training.")
    parser.add_argument("--train_mode", type=str, default="single", choices=["single", "multiple"], help="Training launch mode.")
    parser.add_argument("--nproc_per_node", type=int, default=1, help="Number of GPUs for distributed training.")
    parser.add_argument("--threads", type=int, default=0, help="Number of test worker processes.")
    parser.add_argument("--num_gpus", type=int, default=1, help="GPU count visible to the testing launcher.")
    parser.add_argument("--prepare_limit", type=int, default=None, help="Optional limit for prepare_mtc.py.")
    parser.add_argument("--overwrite_frames", action="store_true", help="Re-extract frames even if they already exist.")
    parser.add_argument("--force_split", action="store_true", help="Recreate split files even if they already exist.")
    parser.add_argument("--report_name", type=str, default=None, help="Optional evaluation report name.")
    parser.add_argument("--render_name", type=str, default=None, help="Optional render directory name.")
    parser.add_argument("--skip_videos", action="store_true", help="Save rendered frames only.")
    return parser.parse_args()


def run_command(command, cwd, log_path):
    command_str = " ".join('"{}"'.format(arg) if " " in arg else arg for arg in command)
    with open(log_path, "a", encoding="utf-8") as f:
        f.write(command_str + "\n")
    print(command_str)
    subprocess.run(command, cwd=cwd, check=True)


def load_json_file(path):
    if not os.path.isfile(path):
        return None
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)


def read_nonempty_lines(path):
    if not os.path.isfile(path):
        return []
    with open(path, "r", encoding="utf-8") as f:
        return [line.strip() for line in f.readlines() if line.strip()]


def resolve_pretrained_encoder_path(workspace_dir, script_name, config_name):
    config_path = os.path.join(workspace_dir, "experiments", script_name, "{}.yaml".format(config_name))
    if not os.path.isfile(config_path):
        raise FileNotFoundError("Missing experiment config at {}".format(config_path))

    with open(config_path, "r", encoding="utf-8") as f:
        exp_config = yaml.safe_load(f) or {}

    pretrain_value = (
        exp_config.get("MODEL", {})
        .get("ENCODER", {})
        .get("PRETRAIN_TYPE")
    )
    if not pretrain_value:
        return None, config_path, []

    candidate_paths = []
    if os.path.isabs(pretrain_value):
        candidate_paths.append(pretrain_value)
    else:
        candidate_paths.append(os.path.realpath(os.path.join(workspace_dir, pretrain_value)))
        candidate_paths.append(os.path.realpath(os.path.join(workspace_dir, os.path.basename(pretrain_value))))

    existing_candidates = [path for path in candidate_paths if os.path.isfile(path)]
    if existing_candidates:
        return existing_candidates[0], config_path, []

    basename = os.path.basename(pretrain_value)
    suggestions = []
    for pattern in [
        os.path.join(workspace_dir, "pretrained", "**", basename),
        os.path.join(workspace_dir, "checkpoints", "**", basename),
    ]:
        suggestions.extend(glob.glob(pattern, recursive=True))

    return None, config_path, sorted(set(os.path.realpath(path) for path in suggestions if os.path.isfile(path)))


def main():
    args = parse_args()
    workspace_dir = os.path.realpath(args.workspace_dir or os.path.join(os.path.dirname(__file__), ".."))
    data_dir = os.path.realpath(args.data_dir or os.path.join(workspace_dir, "data"))
    save_dir = os.path.realpath(args.save_dir or workspace_dir)
    frames_dir = os.path.join(data_dir, "mtc_frames")
    splits_dir = os.path.join(data_dir, "metadata", "splits")
    frames_manifest_path = os.path.join(frames_dir, "manifest.json")
    frames_failures_path = os.path.join(frames_dir, "failures.json")
    train_split_path = os.path.join(splits_dir, "mtc_train_split.txt")
    val_split_path = os.path.join(splits_dir, "mtc_val_split.txt")
    split_summary_path = os.path.join(splits_dir, "mtc_split_summary.json")
    report_name = args.report_name or "{}_{}_{}".format(args.dataset_name, args.tracker_name, args.config_name)
    render_name = args.render_name or "{}_{}_{}".format(args.dataset_name, args.tracker_name, args.config_name)

    pipeline_root = os.path.join(save_dir, "pipelines", "mtc_rtl", args.config_name)
    os.makedirs(pipeline_root, exist_ok=True)
    timestamp = datetime.utcnow().strftime("%Y%m%dT%H%M%SZ")
    run_dir = os.path.join(pipeline_root, timestamp)
    os.makedirs(run_dir, exist_ok=True)
    command_log_path = os.path.join(run_dir, "commands.log")

    manifest = {
        "workspace_dir": workspace_dir,
        "data_dir": data_dir,
        "save_dir": save_dir,
        "script_name": args.script_name,
        "config_name": args.config_name,
        "tracker_name": args.tracker_name,
        "dataset_name": args.dataset_name,
        "steps": args.steps,
        "val_ratio": args.val_ratio,
        "seed": args.seed,
        "train_mode": args.train_mode,
        "nproc_per_node": args.nproc_per_node,
        "threads": args.threads,
        "num_gpus": args.num_gpus,
        "run_dir": run_dir,
    }
    manifest_path = os.path.join(run_dir, "pipeline_manifest.json")
    with open(manifest_path, "w", encoding="utf-8") as f:
        json.dump(manifest, f, indent=2)

    # Keep train/test environment files aligned with the chosen save_dir.
    run_command(
        [
            sys.executable,
            os.path.join("tracking", "create_default_local_file.py"),
            "--workspace_dir",
            workspace_dir,
            "--data_dir",
            data_dir,
            "--save_dir",
            save_dir,
        ],
        cwd=workspace_dir,
        log_path=command_log_path,
    )

    existing_train_split = read_nonempty_lines(train_split_path)
    existing_val_split = read_nonempty_lines(val_split_path)
    if existing_train_split and existing_val_split:
        print(
            "Using existing split files: {} train sequences, {} val sequences.".format(
                len(existing_train_split), len(existing_val_split)
            )
        )

    if "prepare" in args.steps:
        if os.path.isfile(frames_manifest_path) and (not args.overwrite_frames):
            print("Reusing existing prepared frames manifest at {}".format(frames_manifest_path))
        else:
            prepare_cmd = [
                sys.executable,
                os.path.join("tracking", "prepare_mtc.py"),
                "--data_root",
                data_dir,
                "--frames_dir",
                frames_dir,
                "--splits",
                "train",
            ]
            if args.prepare_limit is not None:
                prepare_cmd.extend(["--limit", str(args.prepare_limit)])
            if args.overwrite_frames:
                prepare_cmd.append("--overwrite")
            run_command(prepare_cmd, cwd=workspace_dir, log_path=command_log_path)

        prepare_failures = load_json_file(frames_failures_path) or []
        if prepare_failures:
            print("Prepared frames contain {} failed sequence(s); split generation will exclude them.".format(len(prepare_failures)))
            manifest["prepare_failures"] = prepare_failures

    if "split" in args.steps:
        if existing_train_split and existing_val_split and os.path.isfile(split_summary_path) and (not args.force_split):
            print("Reusing existing split files at {}".format(splits_dir))
        else:
            run_command(
                [
                    sys.executable,
                    os.path.join("tracking", "create_mtc_splits.py"),
                    "--data_root",
                    data_dir,
                    "--frames_dir",
                    frames_dir,
                    "--output_dir",
                    splits_dir,
                    "--val_ratio",
                    str(args.val_ratio),
                    "--seed",
                    str(args.seed),
                ],
                cwd=workspace_dir,
                log_path=command_log_path,
            )
            existing_train_split = read_nonempty_lines(train_split_path)
            existing_val_split = read_nonempty_lines(val_split_path)

        manifest["train_split_path"] = train_split_path
        manifest["val_split_path"] = val_split_path
        manifest["train_split_count"] = len(existing_train_split)
        manifest["val_split_count"] = len(existing_val_split)
        with open(manifest_path, "w", encoding="utf-8") as f:
            json.dump(manifest, f, indent=2)

    if "train" in args.steps:
        pretrained_encoder_path, config_path, suggested_pretrained = resolve_pretrained_encoder_path(
            workspace_dir, args.script_name, args.config_name
        )
        if pretrained_encoder_path:
            print("Using pretrained encoder at {}".format(pretrained_encoder_path))
        else:
            with open(config_path, "r", encoding="utf-8") as f:
                expected_pretrained = (
                    (yaml.safe_load(f) or {}).get("MODEL", {}).get("ENCODER", {}).get("PRETRAIN_TYPE")
                )
            message_lines = [
                "Configured pretrained encoder is missing for {}.".format(config_path),
                "Expected path: {}".format(expected_pretrained),
                "Your existing MTC split files are still intact and will be reused once a valid pretrained encoder is available.",
            ]
            if suggested_pretrained:
                message_lines.append("Found similarly named candidate(s):")
                message_lines.extend(["  - {}".format(path) for path in suggested_pretrained])
            raise FileNotFoundError("\n".join(message_lines))

        if args.train_mode == "single":
            train_cmd = [
                sys.executable,
                os.path.join("lib", "train", "run_training.py"),
                "--script",
                args.script_name,
                "--config",
                args.config_name,
                "--save_dir",
                save_dir,
                "--seed",
                str(args.seed),
            ]
        else:
            train_cmd = [
                sys.executable,
                "-m",
                "torch.distributed.launch",
                "--nproc_per_node",
                str(args.nproc_per_node),
                os.path.join("lib", "train", "run_training.py"),
                "--script",
                args.script_name,
                "--config",
                args.config_name,
                "--save_dir",
                save_dir,
                "--seed",
                str(args.seed),
            ]
        run_command(train_cmd, cwd=workspace_dir, log_path=command_log_path)

    if "plot" in args.steps:
        run_command(
            [
                sys.executable,
                os.path.join("tracking", "plot_training_curves.py"),
                "--save_dir",
                save_dir,
                "--script_name",
                args.script_name,
                "--config_name",
                args.config_name,
            ],
            cwd=workspace_dir,
            log_path=command_log_path,
        )

    if "test" in args.steps:
        run_command(
            [
                sys.executable,
                os.path.join("tracking", "test.py"),
                args.tracker_name,
                args.config_name,
                "--dataset_name",
                args.dataset_name,
                "--threads",
                str(args.threads),
                "--num_gpus",
                str(args.num_gpus),
            ],
            cwd=workspace_dir,
            log_path=command_log_path,
        )

    if "eval" in args.steps:
        run_command(
            [
                sys.executable,
                os.path.join("tracking", "eval_mtc.py"),
                args.tracker_name,
                args.config_name,
                "--dataset_name",
                args.dataset_name,
                "--report_name",
                report_name,
            ],
            cwd=workspace_dir,
            log_path=command_log_path,
        )

    if "render" in args.steps:
        render_output_dir = os.path.join(save_dir, "test", "rendered", render_name)
        render_cmd = [
            sys.executable,
            os.path.join("tracking", "render_mtc_results.py"),
            args.tracker_name,
            args.config_name,
            "--dataset_name",
            args.dataset_name,
            "--output_dir",
            render_output_dir,
        ]
        if args.skip_videos:
            render_cmd.append("--skip_videos")
        run_command(render_cmd, cwd=workspace_dir, log_path=command_log_path)

    print("Wrote {}".format(manifest_path))
    print("Wrote {}".format(command_log_path))


if __name__ == "__main__":
    main()
