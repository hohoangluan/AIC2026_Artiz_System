# Services

`indexing/` owns the local Milvus, Elasticsearch and MongoDB stack, the ingest commands and the Read API. `retrieval_app/` is the user-facing nginx + FastAPI + React application; its `run.sh` starts the stores of `indexing/` if they are down.
