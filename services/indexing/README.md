# Indexing service

The stack stores frame metadata in MongoDB, OCR/ASR/caption text in Elasticsearch and SigLIP2 vectors in Milvus. `run.sh` is the single entrypoint.

```bash
./run.sh up                                # start the stack and wait until healthy
./run.sh init                              # create empty indexes, once
./run.sh ingest-batch1                     # load output/batch1 (also ingest-batch2)
./run.sh ingest-batch1 --videos L01_V001   # one video
./run.sh ingest-batch1 --resume            # only unfinished videos
./run.sh update-ocr /data/output/batch1/layer_3/gemma/gemma_ocr.jsonl
./run.sh update-caption /data/output/caption_final.jsonl
./run.sh status
./run.sh down                              # stop, keep data
./run.sh reset                             # stop and wipe all data (asks first)
```

`DATA_ROOT` (default: repository root) is mounted read-only at `/data`.

## Ports

All ports are published on 127.0.0.1 only, because the stores use default development passwords.

| Service | Port |
| --- | --- |
| Milvus | 19531 |
| MongoDB | 27018 |
| Elasticsearch | 19201 |
| Read API | 8021 |
| Attu (Milvus UI) | 8010 |
| Elasticvue | 8084 |

The Read API requires an `X-API-Key` header when `API_KEY` is set in `.env` (see `.env.example`).
