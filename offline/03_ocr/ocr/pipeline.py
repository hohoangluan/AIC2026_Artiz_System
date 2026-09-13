"""PaddleOCR + VietOCR extraction with local normalization and resumable output."""

from __future__ import annotations

import json
from collections import defaultdict
from pathlib import Path

from tqdm import tqdm

from . import frame_skip
from .corrector import correct_record_locally
from .formatter import load_checkpoint, save_output
from .loader import load_frames
from .paddle_engine import PaddleEngine


def _process_video_frames(
    group: list[tuple[str, str]],
    engine: PaddleEngine,
    preprocess: bool,
) -> tuple[list[dict], list[dict]]:
    """Run the same per-frame processing loop as run_paddle_pipeline, but
    scoped to one video's frames -- used by the claims-dir path where each
    video is processed and checkpointed in isolation."""
    records: list[dict] = []
    records_origin: list[dict] = []

    for frame_id, path in group:
        source = path
        if preprocess:
            bgr = frame_skip.read_frame(path)
            if bgr is None:
                records.append({"frame_id": frame_id, "texts": []})
                records_origin.append({"frame_id": frame_id, "texts": []})
                continue
            source = frame_skip.preprocess(bgr)
        texts, texts_origin = engine.run(source)
        record = correct_record_locally({"frame_id": frame_id, "texts": texts})
        record_origin = {"frame_id": frame_id, "texts": texts_origin}
        records.append(record)
        records_origin.append(record_origin)

    return records, records_origin


def _run_paddle_claimed(frames: list[tuple[str, str]], claims_dir: str, cfg: dict) -> None:
    """Worker-pool mode for parallel shards: each video is claimed atomically
    (O_EXCL file create, safe across concurrent containers/NFS) before
    processing, and its result written to claims_dir/done/<video>.json.
    A video already claimed or done is skipped -- so any number of these can
    run concurrently against the same claims_dir, and adding/removing one
    doesn't require restarting the others or recomputing what's done."""
    preprocess: bool = cfg.get("preprocess", False)
    engine_cfg = cfg.get("ocr", {})

    claimed_dir = Path(claims_dir) / "claimed"
    done_dir = Path(claims_dir) / "done"
    claimed_dir.mkdir(parents=True, exist_ok=True)
    done_dir.mkdir(parents=True, exist_ok=True)

    by_video: dict[str, list[tuple[str, str]]] = defaultdict(list)
    for frame_id, path in frames:
        by_video[Path(path).parent.name].append((frame_id, path))

    engine: PaddleEngine | None = None
    n_processed = 0
    for video_id, group in tqdm(by_video.items(), desc="claim", unit="video"):
        if (done_dir / f"{video_id}.json").exists():
            continue
        try:
            (claimed_dir / video_id).touch(exist_ok=False)
        except FileExistsError:
            continue

        if engine is None:
            engine = PaddleEngine(
                lang=engine_cfg.get("lang", "vi"),
                ocr_version=engine_cfg.get("ocr_version"),
                unclip_ratio=engine_cfg.get("unclip_ratio"),
            )

        records, records_origin = _process_video_frames(group, engine, preprocess)
        done_marker = done_dir / f"{video_id}.json"
        tmp = done_marker.with_suffix(".json.tmp")
        tmp.write_text(
            json.dumps({"vietocr": records, "paddle_origin": records_origin}, ensure_ascii=False, indent=2),
            encoding="utf-8",
        )
        tmp.replace(done_marker)
        n_processed += 1

    print(f"[->] Claimed+processed {n_processed}/{len(by_video)} video this run "
          f"(rest already done or claimed by another shard).")


def run_paddle_pipeline(cfg: dict) -> None:
    input_dir: str = cfg["input_dir"]
    output_file: str = cfg["output_file"]
    output_file_paddle_origin: str = cfg["output_file_paddle_origin"]
    limit: int = cfg.get("limit", 0) or None
    checkpoint_every: int = cfg.get("checkpoint_every", 0)
    preprocess: bool = cfg.get("preprocess", False)
    claims_dir: str | None = cfg.get("claims_dir")

    frames = load_frames(input_dir)[:limit] if limit else load_frames(input_dir)

    if claims_dir:
        _run_paddle_claimed(frames, claims_dir, cfg)
        return

    done = load_checkpoint(output_file) if checkpoint_every else {}
    done_origin = load_checkpoint(output_file_paddle_origin) if checkpoint_every else {}
    if done:
        print(f"[->] Resume: {len(done)}/{len(frames)} frames already done, skipping.")

    engine_cfg = cfg.get("ocr", {})
    print(f"[->] {len(frames)} frames, lang={engine_cfg.get('lang', 'vi')}, preprocess={preprocess}")
    engine = PaddleEngine(
        lang=engine_cfg.get("lang", "vi"),
        ocr_version=engine_cfg.get("ocr_version"),
        unclip_ratio=engine_cfg.get("unclip_ratio"),
    )

    records: list[dict] = []
    records_origin: list[dict] = []

    for idx, (frame_id, path) in enumerate(tqdm(frames, desc="paddle", unit="frame")):
        if checkpoint_every and idx > 0 and idx % checkpoint_every == 0:
            save_output(records, output_file)
            save_output(records_origin, output_file_paddle_origin)

        if frame_id in done:
            records.append(done[frame_id])
            records_origin.append(done_origin.get(frame_id, {"frame_id": frame_id, "texts": []}))
            continue

        source = path
        if preprocess:
            bgr = frame_skip.read_frame(path)
            if bgr is None:
                records.append({"frame_id": frame_id, "texts": []})
                records_origin.append({"frame_id": frame_id, "texts": []})
                continue
            source = frame_skip.preprocess(bgr)

        texts, texts_origin = engine.run(source)
        record = correct_record_locally({"frame_id": frame_id, "texts": texts})
        record_origin = {"frame_id": frame_id, "texts": texts_origin}
        records.append(record)
        records_origin.append(record_origin)

    save_output(records, output_file)
    save_output(records_origin, output_file_paddle_origin)
    print(f"[->] Saved {len(records)} records -> {Path(output_file).resolve()}")
    print(f"[->] Saved {len(records_origin)} records -> {Path(output_file_paddle_origin).resolve()}")
