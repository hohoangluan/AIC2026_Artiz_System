# Layer 4 (GPU): SigLIP2 image embedding for Layer 2 keyframes.
# Base image dùng CUDA 11.8 để chạy SigLIP2 trên GPU.
FROM pytorch/pytorch:2.1.2-cuda11.8-cudnn8-runtime

ENV DEBIAN_FRONTEND=noninteractive
WORKDIR /workspace

COPY pyproject.toml /workspace/pyproject.toml
COPY keyframe_pipeline /workspace/keyframe_pipeline
RUN pip install --no-cache-dir .

ENTRYPOINT ["python3", "-m", "keyframe_pipeline"]
