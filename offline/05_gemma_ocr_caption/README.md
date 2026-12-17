# Gemma OCR and captions

`gemma_ocr.py` sends each keyframe to a Gemma 4 endpoint for OCR or for a Vietnamese caption. OCR and captions are separate requests because a combined request misses small text.

Copy `.env.example` to `.env` and set `LLM_API_KEY` (OpenAI-compatible endpoint, `UIT_BASE_URL`) or `GEMINI_API_KEY` (Google AI Studio, `--model ais26`). Captions through AI Studio also need `AIS_MAX_TOKENS=600`.

```bash
F=../../output/batch1/layer_2/keyframes/pipeline_g
python gemma_ocr.py --task ocr --frames $F --out ../../output/batch1/layer_3/gemma/gemma_ocr.jsonl
./run_caption.sh
```

`run_caption.sh` handles every batch. It uses the virtual environment of `services/retrieval_app` and needs an ingested `siglip2_frames` collection:

1. `caption_dups.py` finds near-duplicate frames (SigLIP2 cosine >= 0.97 within a video) that do not need their own caption.
2. `gemma_ocr.py --task caption` captions the remaining frames.
3. `caption_merge.py` copies captions to the duplicates and writes `output/caption_final.jsonl`.
4. `services/indexing/run.sh update-caption` stores captions in MongoDB and Elasticsearch.
5. `caption_embed.py` encodes them with bge-m3 and Vietnamese_Embedding.
6. `caption_index.py` **drops and rebuilds** the Milvus collections `caption_bge` and `caption_viemb`.

Then set `RRF_W_CAPTION=3` in `services/retrieval_app/.env` and restart the app.
