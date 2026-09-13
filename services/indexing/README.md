# Indexing service

The stack stores frame metadata in MongoDB, OCR/ASR text in Elasticsearch and SigLIP2 vectors in Milvus. `run.sh` is the single entrypoint for lifecycle and batch ingest commands.

```bash
./run.sh up
./run.sh init
./run.sh ingest-batch1
```
