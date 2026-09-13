# Keyframe extraction

This directory contains the single production keyframe path, Pipeline G. It combines DAKE candidate sampling, transition peaks, BEiT-3 semantic filtering, diversity filtering, blank-frame veto and local sharpness selection.

```bash
./run.sh                         # Docker, all videos
MODE=host ./run.sh pipeline_g    # local Python
```

The `configs/` directory intentionally contains only `pipeline_g.yaml`; experimental A–F configurations were removed from the publishable system snapshot.
