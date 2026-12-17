# Retrieval application

nginx serves everything on port 8445 and forwards to two FastAPI processes:

| Process | Port | Role |
| --- | --- | --- |
| nginx | 8445 (HTTP), 8448 (HTTPS) | UI files, keyframe cache, mp4 files, proxy |
| `backend/main.py` | 8449 | Search, rewrite, VQA, basket, DRES; holds the GPU models |
| `backend/image_main.py` | 8447 | Frame images and mp4 decoding, no GPU |

## Setup

```bash
cp .env.example .env
python3.11 -m venv .venv
.venv/bin/pip install torch==2.6.0 --index-url https://download.pytorch.org/whl/cu124
.venv/bin/pip install -r backend/requirements.txt
cd backend
PYTHONPATH=. ../.venv/bin/python prepare_translate.py    # envit5 -> CTranslate2, once
PYTHONPATH=. ../.venv/bin/python prepare_asr_corpus.py   # after each ASR ingest
PYTHONPATH=. ../.venv/bin/python make_thumbs.py          # 480 px thumbnails, optional but faster
cd ../ui && ./build.sh
```

Videos are read from `DATA_ROOT/output/video_faststart/<batch>/<video_id>.mp4`. Create them by remuxing the originals without re-encoding, so frame numbers do not change:

```bash
ffmpeg -i in.mp4 -c copy -movflags +faststart out.mp4
```

## Run

```bash
./run.sh        # starts the stores, both processes, nginx and the GPU watcher
./run.sh stop   # leaves the stores and nginx running
```

Models run on GPU only and need about 6 GB of VRAM with caption retrieval enabled. `gpu_watch.sh` loads them as soon as a card has room; until then `/search` returns 503. Check `http://localhost:8445/health` for store counts.

To add search processes, set for example `SEARCH_WORKERS="8450:1"` (port:GPU) and add the port to `upstream search` in `nginx/nginx.conf.template`.

## Search

- A request has one or more stages. Each stage takes text queries, sample images and OCR, ASR, object and video filters.
- Each stage fuses its branches with weighted RRF. Weights are in `backend/config/settings.py`.
- Vietnamese queries are translated locally and both vectors are combined.
- ASR ranking uses token coverage and word order by default. `asr_mode` also offers BM25 and BM25P; see [docs/asr-bm25p.md](docs/asr-bm25p.md).
