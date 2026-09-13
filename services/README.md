# Services

`indexing/` owns the local Milvus, Elasticsearch and MongoDB stack and exposes the Read API used during ingest. `retrieval_app/` is the user-facing FastAPI + React application. Start the indexing stack before the retrieval app when running the complete system.
