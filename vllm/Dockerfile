FROM vllm/vllm-openai:latest

# Install uv for fast, conflict-free dependency resolution, then install lmcache
RUN pip install --no-cache-dir uv && \
    uv pip install --system --no-cache lmcache

ENV PYTHONHASHSEED=0
ENV VLLM_USE_FLASHINFER_SAMPLER=0
