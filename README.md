# Artiz — AIC2026 multimodal video retrieval system

Artiz is an end-to-end video search system built for AI Challenge 2026. It turns raw videos into searchable visual, spoken-word and on-screen-text indexes, then gives team members one interface for natural-language search, temporal chains, frame inspection and submission preparation.

The main application is `services/retrieval_app/`. The `offline/` stages prepare the data and `services/indexing/` builds the searchable stores. The supplied Artiz_TechnicalReport.docx is the project summary used to document this repository.

![System overview](docs/assets/system-overview.png)

## System map

    raw .mp4
      |
      +-- offline/01_av_preprocessing       TransNetV2 shots + ChunkFormer ASR
      +-- offline/02_keyframe_extraction   Pipeline G + transcript mapping
      +-- offline/03_ocr                    DeepSolo + PARSeq-VN (local GPU)
      +-- offline/04_embedding_extraction  SigLIP2 vectors (1152-d)
      +-- offline/05_gemma_ocr_caption     Gemma 4 OCR + captions (HTTP API)
      +-- services/indexing                MongoDB + Elasticsearch + Milvus
                             |
                             +-- services/retrieval_app: nginx + FastAPI + React UI
                                  vector/OCR/ASR/caption -> weighted RRF ->
                                  temporal alignment -> inspection/submission

The online path runs vector, OCR, ASR and caption retrieval in parallel. Caption retrieval has three branches: BM25, bge-m3 and Vietnamese_Embedding. Weighted Reciprocal Rank Fusion combines their rankings without adding incompatible cosine and BM25 scores. A multi-stage query retrieves each event independently and aligns candidates in video time. The API keeps frame_idx (the original MP4 frame submitted to the challenge) separate from keyframe_id (the internal database join key).

## Repository layout

| Path | Purpose |
| --- | --- |
| offline/01_av_preprocessing/ | GPU shot detection and Vietnamese ASR |
| offline/02_keyframe_extraction/ | Production Pipeline G keyframes and transcript mapping |
| offline/03_ocr/ | Local GPU OCR (DeepSolo + PARSeq-VN) with diacritic correction |
| offline/04_embedding_extraction/ | SigLIP2 embedding artifacts |
| offline/05_gemma_ocr_caption/ | Gemma 4 OCR and captions, caption vectors and their Milvus collections |
| offline/run_pipeline.sh | Runs stages 01-05 and the ingest for one batch, resumable |
| services/indexing/ | Dockerized Milvus, Elasticsearch, MongoDB and Read API |
| services/retrieval_app/backend/ | FastAPI routes, retrieval core, temporal alignment and submission stores |
| services/retrieval_app/ui/ | React 19 + Vite search and review UI |
| services/retrieval_app/nginx/ | Single public port: UI, media files and load balancing of /search |
| docs/ | Architecture, setup, portfolio notes and verification evidence |

## What is intentionally absent

This snapshot contains only the competition path. Alternative keyframe pipelines A–F, the legacy search_module, independent detector experiments, OCR experiments, ranking evaluations, generated datasets/indexes, caches, logs and credentials are excluded. Model weights are downloaded by scripts, except the small TransNetV2 weights (about 35 MB), which are vendored because the upstream copy can no longer be cloned. Optional object metadata fields remain in the index contract because the online API can consume external detections.

## Quick start

Read docs/setup.md, prepare external videos and model checkpoints, start the indexing stack, run the offline stages in order, build the UI, and start the retrieval app. Source-only checks are documented in docs/verification.md.

## Portfolio context

The system was built as a team project. docs/portfolio.md contains evidence-based CV wording and explains how to state an individual contribution without claiming every team component.

## License

See THIRD_PARTY_NOTICES.md. Dataset files, challenge credentials and model weights remain subject to their original terms and are not redistributed here.
