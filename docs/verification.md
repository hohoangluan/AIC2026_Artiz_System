# Verification record

Checks run on this snapshot on 2026-12-17 with Python 3.11:

| Check | Result |
| --- | --- |
| Retrieval backend unit tests (`-m 'not live'`) | 194 passed |
| Indexing unit tests (`-m 'not integration'`) | 15 passed |
| Keyframe component tests | 15 passed |
| SigLIP2 contract tests with a fake backend | 3 passed |
| External data directory test | 1 passed |
| UI type check and production build (Node 24, pnpm 11.8.0, frozen lockfile) | passed |
| UI ASR comparison tests | 3 passed |
| Docker Compose files of indexing, nginx and ui (`docker compose config`) | valid |
| nginx template rendered and checked with `nginx -t` | valid |
| `image_main.py` reading existing data through `DATA_ROOT`: frame info, image, thumbnail, video range | passed |

Not run on this snapshot:

- Live and integration tests, because they need a disposable database stack.
- GPU search in this layout. The same backend code serves the team's deployment; only paths and comments differ.
- The offline stages end to end. Their default paths were rewired to `offline/paths.sh`, and only the shell syntax and the caption merge step were checked.
