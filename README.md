# Artiz — AIC2026 multimodal video retrieval system

Artiz is an end-to-end video search system built for AI Challenge 2026. It turns raw videos into searchable visual, spoken-word and on-screen-text indexes, then gives team members one interface for natural-language search, temporal chains, frame inspection and submission preparation.

The main application is `services/retrieval_app/`. The `offline/` stages prepare the data and `services/indexing/` builds the searchable stores. The supplied Artiz_TechnicalReport.docx is the project summary used to document this repository.

![System overview](docs/assets/system-overview.png)

## System map

    raw .mp4
      |
      +-- offline/01_av_preprocessing       shots + ASR
      +-- offline/02_keyframe_extraction   Pipeline G + transcript mapping
      +-- offline/03_ocr                    PaddleOCR + VietOCR
      +-- offline/04_embedding_extraction  SigLIP2 vectors (1152-d)
      +-- services/indexing                MongoDB + Elasticsearch + Milvus
                             |
                             +-- services/retrieval_app: FastAPI + React UI
                                  vector/OCR/ASR -> weighted RRF ->
                                  temporal alignment -> inspection/submission

The online path runs vector, OCR and ASR retrieval in parallel. Weighted Reciprocal Rank Fusion combines their rankings without adding incompatible cosine and BM25 scores. A multi-stage query retrieves each event independently and aligns candidates in video time. The API keeps frame_idx (the original MP4 frame submitted to the challenge) separate from keyframe_id (the internal database join key).

## Repository layout

| Path | Purpose |
| --- | --- |
| offline/01_av_preprocessing/ | GPU shot detection and Vietnamese ASR |
| offline/02_keyframe_extraction/ | Production Pipeline G keyframes and transcript mapping |
| offline/03_ocr/ | OCR recognition, local correction and recognizer merge |
| offline/04_embedding_extraction/ | SigLIP2 embedding artifacts |
| services/indexing/ | Dockerized Milvus, Elasticsearch, MongoDB and Read API |
| services/retrieval_app/backend/ | FastAPI routes, retrieval core, temporal alignment and submission stores |
| services/retrieval_app/ui/ | React 19 + Vite search and review UI |
| docs/ | Architecture, setup, portfolio notes and verification evidence |

## What is intentionally absent

This snapshot contains only the competition path. Alternative keyframe pipelines A–F, the legacy search_module, independent detector experiments, OCR experiments, generated datasets/indexes, model weights, caches, logs and credentials are excluded. Optional object metadata fields remain in the index contract because the online API can consume external detections.

## Quick start

Read docs/setup.md, prepare external videos and model checkpoints, start the indexing stack, run the offline stages in order, build the UI, and start the retrieval app. Source-only checks are documented in docs/verification.md.

## Portfolio context

The system was built as a team project. docs/portfolio.md contains evidence-based CV wording and explains how to state an individual contribution without claiming every team component.

## License

See THIRD_PARTY_NOTICES.md. Dataset files, challenge credentials and model weights remain subject to their original terms and are not redistributed here.
