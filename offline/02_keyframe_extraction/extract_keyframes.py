"""CLI for the competition's single keyframe extractor: Pipeline G."""

import argparse
import sys
from pathlib import Path

import yaml


def load_config(path: str) -> dict:
    with open(path, encoding="utf-8") as handle:
        return yaml.safe_load(handle)


def build_pipeline_g(cfg: dict, args: argparse.Namespace):
    from src.extractors.pipeline_g import PipelineG

    beit3 = cfg.get("beit3", {})
    dake = cfg.get("dake", {})
    semantic = cfg.get("semantic", {})
    diversity = cfg.get("diversity", {})
    transition = cfg.get("transition", {})
    veto = cfg.get("veto", {})
    sharpness = cfg.get("sharpness", {})
    return PipelineG(
        checkpoint_path=args.checkpoint_path or beit3.get("checkpoint_path", ""),
        spm_path=args.spm_path or beit3.get("spm_path", ""),
        candidate_ratio=args.candidate_ratio or dake.get("candidate_ratio", 0.05),
        window_size=dake.get("window_size", 3),
        min_frame_distance=args.min_distance or cfg.get("min_frame_distance", 5),
        similarity_threshold=args.threshold or semantic.get("similarity_threshold", 0.90),
        redundancy_threshold=args.redundancy_threshold or diversity.get("redundancy_threshold", 0.88),
        peak_prominence_window=transition.get("prominence_window", 3),
        peak_percentile=transition.get("peak_percentile", 90.0),
        min_keyframes_per_shot=diversity.get("min_keyframes_per_shot", 1),
        enable_transition=transition.get("enabled", True),
        max_history_size=semantic.get("max_history_size", 512),
        gap_decay_start_frames=semantic.get("gap_decay_start_frames", 150),
        max_gap_frames=semantic.get("max_gap_frames", 300),
        enable_veto=veto.get("enabled", True),
        veto_min_brightness=veto.get("min_brightness", 15.0),
        veto_max_brightness=veto.get("max_brightness", 240.0),
        veto_min_variance=veto.get("min_variance", 15.0),
        enable_sharpness=sharpness.get("enabled", True),
        sharpness_window_radius=sharpness.get("window_radius", 4),
        device=args.device or beit3.get("device"),
        batch_size=args.batch_size or beit3.get("batch_size", 32),
    )


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="AI Challenge 2026 Pipeline G")
    parser.add_argument("--pipeline", default="pipeline_g", choices=["pipeline_g"])
    parser.add_argument("--config", default="configs/pipeline_g.yaml")
    parser.add_argument("--video_dir", default="dataset/raw_video")
    parser.add_argument("--shots_dir", default="dataset/shots")
    parser.add_argument("--output_dir", default="benchmark")
    parser.add_argument("--videos", help="Comma-separated video filenames")
    parser.add_argument("--no-shots", action="store_true")
    parser.add_argument("--checkpoint_path")
    parser.add_argument("--spm_path")
    parser.add_argument("--device")
    parser.add_argument("--batch_size", type=int)
    parser.add_argument("--threshold", type=float)
    parser.add_argument("--candidate_ratio", type=float)
    parser.add_argument("--min_distance", type=int)
    parser.add_argument("--redundancy_threshold", type=float)
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    video_dir = Path(args.video_dir)
    if not video_dir.is_dir():
        print(f"[CLI] ERROR: video_dir does not exist: {video_dir}", file=sys.stderr)
        return 1
    videos = sorted(video_dir.rglob("*.mp4"))
    if args.videos:
        wanted = set(args.videos.split(","))
        videos = [path for path in videos if path.name in wanted]
    if not videos:
        print(f"[CLI] ERROR: no .mp4 files under {video_dir}", file=sys.stderr)
        return 1
    config_path = Path(args.config)
    cfg = load_config(str(config_path)).get("keyframe", {}) if config_path.exists() else {}
    from src.core.runner import KeyframeBenchmarkRunner

    KeyframeBenchmarkRunner(output_dir=Path(args.output_dir)).run(
        build_pipeline_g(cfg, args), videos,
        None if args.no_shots or not Path(args.shots_dir).exists() else Path(args.shots_dir),
    )
    print(f"[CLI] Pipeline G complete: {Path(args.output_dir).resolve()}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
