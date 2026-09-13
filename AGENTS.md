# Artiz system

`services/retrieval_app/` is the main application. The `offline/` stages build its data and `services/indexing/` owns the searchable stores.
Read `README.md`, `docs/architecture.md` and `docs/setup.md` for the current scope.

- Keep only the competition pipeline: Pipeline G, PaddleOCR/VietOCR, SigLIP2.
- Preserve original-video `frame_idx`; `keyframe_id` is an internal join key.
- Preserve SigLIP2 1152-dimensional normalized embeddings and ID ordering.
- Do not silently change ranking while doing packaging or cleanup.
- Put retrieval logic in backend/core, route handling in backend/routers, database access in stores.
- Update setup docs whenever changing configuration, commands or module paths.
- Run CPU tests separately per module; their top-level `config`, `tests` and `src` names collide.
- Live tests need a disposable database stack. Do not run against competition data.
- Do not commit datasets, model weights, generated output or credentials.
