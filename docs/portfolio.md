# Portfolio and CV notes

## Short project description

Artiz is a multimodal video retrieval platform for AI Challenge 2026. Its offline pipeline combines shot detection, Vietnamese ASR, representative keyframe selection, OCR and SigLIP2 embeddings, then indexes vectors, text and metadata in Milvus, Elasticsearch and MongoDB. The online FastAPI/React application performs parallel vector/OCR/ASR retrieval, weighted Reciprocal Rank Fusion and temporal event alignment before exposing inspectable frames and submission workflows.

## CV bullet template

Built and deployed an end-to-end multimodal video search system for AI Challenge 2026, connecting GPU offline preprocessing (shot/ASR, Pipeline G keyframes, OCR and SigLIP2) to Milvus, Elasticsearch and MongoDB; implemented parallel retrieval, weighted Reciprocal Rank Fusion, temporal chain alignment and a FastAPI/React review UI.

Replace implemented with the components you personally owned. Backend contributions can mention core/fusion.py, stage schemas, temporal alignment, frame inspection and submission APIs. Offline contributions can mention Pipeline G, OCR normalization or SigLIP2 artifact generation.

## Evidence to show

- docs/assets/system-overview.png
- docs/assets/search-workflow.png
- A short recording using anonymized or permitted sample frames.
- Unit-test output and explicit limitations in docs/verification.md.

Do not publish challenge videos, answer keys, DRES passwords, API keys, database dumps or model weights. Label team work as team work and state your own role separately.
