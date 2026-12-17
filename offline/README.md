# Offline preparation

`run_pipeline.sh` runs every stage for one batch in dependency order and then ingests the result. Each stage is resumable, so after a failure run the same command again.

```bash
BATCH=batch1 ./run_pipeline.sh
05_gemma_ocr_caption/run_caption.sh     # after every batch is ingested
```

| Stage | Reads | Writes (under `output/<batch>/`) |
| --- | --- | --- |
| `01_av_preprocessing` TransNetV2 shots, Silero VAD + ChunkFormer ASR | videos | `layer_1/shots.jsonl`, `layer_1/whisper.jsonl` |
| `02_keyframe_extraction` Pipeline G, transcript-to-shot mapping | videos, `layer_1/` | `layer_2/keyframes/pipeline_g/<video>/`, `layer_2/shot_transcripts.jsonl` |
| `03_ocr` DeepSolo + PARSeq-VN on a local GPU | keyframes | `layer_3/ocr/output_ocr.json` |
| `04_embedding_extraction` SigLIP2 | keyframes | `siglip/<video>.npy`, `siglip/<video>_ids.json` |
| `05_gemma_ocr_caption` Gemma 4 OCR and captions over HTTP | keyframes | `layer_3/gemma/gemma_ocr.jsonl`, `layer_3/gemma/caption_p3.jsonl` |

`run_pipeline.sh` uses Gemma for OCR. `03_ocr` is optional: run it with `03_ocr/run_shards.sh` to cover frames that Gemma missed. The ingest loads its output into the separate `ocr_api` field.

## Paths

`paths.sh` defines the locations for every stage. Override them with environment variables:

| Variable | Default |
| --- | --- |
| `BATCH` | `batch1` |
| `DATA_ROOT` | repository root |
| `VIDEO_DIR` | `$DATA_ROOT/dataset/$BATCH/videos` |
| `OUT` | `$DATA_ROOT/output/$BATCH` |
