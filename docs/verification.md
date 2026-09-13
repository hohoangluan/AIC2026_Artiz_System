# Verification record

Checks run against this local repository snapshot:

- Indexing pure unit tests: 10 passed with Python 3.11. Integration tests are gated because they require the external database stack.
- Retrieval backend tests: 159 passed, 46 skipped with `SKIP_LIVE=1`.
- Keyframe component tests: 9 passed without importing the external BEiT-3/Torch runtime.
- SigLIP2 contract tests: 3 passed with a fake backend; model inference remains an external GPU step.
- Portable path configuration test: 1 passed after the `offline/` and `services/` restructure.
- UI dependencies were previously installed from the committed lockfile with pnpm 11.8.0. The current host has no Node runtime, so the final Vite build must be run on a Node 20.19+ machine.
- Docker Compose syntax was checked with `docker compose config --quiet`; containers were not started and existing databases were not changed.

The UI build needs Node 20.19+; the host Node shim became unavailable after the runtime image changed, so no build-pass claim is made here. FastAPI startup deprecation warnings are environment/library warnings.
