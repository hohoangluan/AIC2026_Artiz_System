# Architecture and data contracts

Artiz separates expensive offline work from latency-sensitive online retrieval. Every boundary produces a file or database contract that the next stage can consume independently.

## Offline data flow

1. `offline/01_av_preprocessing` emits TransNetV2 shot boundaries and ChunkFormer Vietnamese transcripts segmented with Silero VAD. `offline/02_keyframe_extraction` maps speech text to shot IDs.
2. `offline/02_keyframe_extraction` runs the single production Pipeline G: DAKE candidates, transition peaks, blank veto, BEiT-3 semantic filtering, diversity NMS and local sharpness reselection. Each output preserves original `frame_idx` and a stable `keyframe_id`.
3. `offline/05_gemma_ocr_caption` reads on-screen text with Gemma 4 over HTTP. `offline/03_ocr` is the local alternative: DeepSolo detection, PARSeq-VN recognition and diacritic correction.
4. `offline/04_embedding_extraction` maps each keyframe image into the SigLIP2 shared image/text space. Artifacts are float32, row-wise L2-normalized, and paired with an IDs JSON in the exact row order.
5. `services/indexing` writes MongoDB metadata, Milvus cosine vectors and Elasticsearch OCR/ASR text. Its HTTP Read API exposes those stores to clients.
6. `offline/05_gemma_ocr_caption/run_caption.sh` captions keyframes with Gemma 4, adds the text to MongoDB and Elasticsearch, and builds the Milvus collections `caption_bge` and `caption_viemb`.

All stages share one layout under `DATA_ROOT`: `dataset/<batch>/` is the input and `output/<batch>/` holds every generated file.

## Online data flow

`services/retrieval_app/backend/routers` validates a request and delegates to `core/search.py`. The core encodes text queries and sample images, adds a local Vietnamese-to-English translation, and searches SigLIP2 vectors, captions, OCR and ASR concurrently. ASR ranking in `core/csar_ranking.py` orders transcripts by token coverage, then by word order and compactness. `core/fusion.py` applies weighted RRF; `core/align.py` builds temporally ordered chains for multi-stage requests. Mongo hydrates frame details and `image_main.py` serves media without blocking search. nginx is the only public port: it serves the UI and mp4 files directly and caches frame images.

## Contracts that must not drift

- frame_idx is an original MP4 frame and is the value used in a competition answer.
- keyframe_id is an internal key joining Mongo, Elasticsearch and Milvus.
- The active collection is siglip2_frames and its vector dimension is 1152. Caption collections use 1024 dimensions.
- Stage queries contain the primary query and equal-weight hints; empty hints do not increase min_match.
- RRF combines rank positions, not raw cosine/BM25 values.
- A failed retrieval branch raises a 503 instead of returning a misleading partial result.
