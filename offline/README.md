# Offline preparation

Run these stages in order. They read external video/checkpoint paths and write generated artifacts that stay outside Git.

1. `01_av_preprocessing`: detect shots and transcribe Vietnamese speech.
2. `02_keyframe_extraction`: run the production Pipeline G and map transcripts to shots.
3. `03_ocr`: recognize text on selected keyframes.
4. `04_embedding_extraction`: create normalized 1152-dimensional SigLIP2 vectors.

Each stage has a `run.sh` for the default dataset and a `run_batch1.sh` wrapper for the AIC batch used by the report.
