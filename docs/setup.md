# Local setup

These commands describe the reproducible source workflow. GPU inference, large model downloads, video files and database volumes are external prerequisites.

## Prerequisites

- Linux with Docker Compose, NVIDIA Container Toolkit and a CUDA-capable GPU.
- Python 3.11 for the retrieval backend; any Python 3.8+ for the offline shell wrappers.
- Node 20.19+ and pnpm 11 for the React UI.
- ffmpeg on the host.
- A Gemma 4 endpoint or a Google AI Studio key for OCR and captions (`offline/05_gemma_ocr_caption/.env.example`).

Weights download on first use: ChunkFormer, SigLIP2, bge-m3 and Vietnamese_Embedding from Hugging Face, BEiT-3 and the OCR models through `download_weights.sh`. TransNetV2 weights are in the repository.

## Data layout

Put videos in `dataset/<batch>/videos/`. Everything generated goes to `output/<batch>/`. To keep data outside the repository, export `DATA_ROOT=/path` before running the scripts and set the same value in `services/retrieval_app/.env`.

## Build the indexes

    cp offline/05_gemma_ocr_caption/.env.example offline/05_gemma_ocr_caption/.env
    cd services/indexing
    ./run.sh up
    ./run.sh init
    cd ../../offline
    BATCH=batch1 ./run_pipeline.sh
    BATCH=batch2 ./run_pipeline.sh

`offline/README.md` describes each stage and how to run it alone.

## Run the app

Follow the setup section of `services/retrieval_app/README.md`, then:

    cd services/retrieval_app
    ./run.sh

Open http://localhost:8445. The Read API is at http://localhost:8021 when its api service is running.

## Enable caption retrieval

    offline/05_gemma_ocr_caption/run_caption.sh

Then set `RRF_W_CAPTION=3` in `services/retrieval_app/.env` and restart the app.

## Source-only checks

    cd services/retrieval_app/backend
    SKIP_LIVE=1 PYTHONPATH=. python -m pytest -q -m 'not live'
    cd ../../indexing
    python -m pytest -q -m 'not integration'
    cd ../../offline/04_embedding_extraction
    PYTHONPATH=. python -m pytest -q
    cd ../02_keyframe_extraction
    python -m pytest -q          # needs torch, torchvision, timm and torchscale
    cd ../..
    python -m pytest -q tests

These checks do not create indexes or call DRES. Live and integration tests require a disposable local database stack.
