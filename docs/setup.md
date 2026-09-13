# Local setup

These commands describe the reproducible source workflow. GPU inference, large model downloads, video files and database volumes are external prerequisites.

## Prerequisites

- Linux with Docker Compose, NVIDIA Container Toolkit and a CUDA-capable GPU for GPU layers.
- Python 3.10+ for Layer 2 and Layer 4; Python 3.11 is used by Layer 5 images.
- Node 20.19+ and pnpm 11 for the React UI.
- External weights: TransNetV2, vinai/PhoWhisper-large, BEiT-3 Large plus tokenizer, and google/siglip2-so400m-patch14-384.
- Raw challenge videos and writable directories for generated artifacts.

Copy `services/retrieval_app/.env.example` to `services/retrieval_app/.env`. Copy `services/indexing/.env.example` to `services/indexing/.env` when using the Read API. Never commit either file.

## Run preparation layers

    cd offline/01_av_preprocessing
    ./run_batch1.sh
    cd ../02_keyframe_extraction/shot_transcript
    ./run_batch1.sh
    cd ..
    ./run.sh pipeline_g
    cd ../../03_ocr
    ./run_batch1.sh
    cd ../04_embedding_extraction
    ./run_batch1.sh

The wrappers choose a GPU with available memory unless GPU_ID is set. Outputs, caches and model files are ignored by Git.

## Build indexes and run the app

    cd services/indexing
    ./run.sh up
    ./run.sh init
    ./run.sh ingest-batch1
    cd ../retrieval_app/ui
    ./build.sh
    cd ..
    ./run.sh

Open http://localhost:8445. The Layer 5 Read API is at http://localhost:8021 when its api service is running. GET /health is public; search routes require X-API-Key when API_KEY is configured.

## Source-only checks

    cd offline/04_embedding_extraction
    PYTHONPATH=. python -m pytest -q
    cd ../../services/indexing
    python -m pytest -q -m 'not integration'
    cd ../retrieval_app/backend
    PYTHONPATH=. python -m pytest -q -m 'not live'

These checks do not create indexes or call DRES. Live tests require a disposable local database stack.
