# Candidate only: build with `docker build -t vllm-lmcache:mp-abort-1 vllm`.
# Before deployment run vllm/test_lmcache_mp_abort.py in an isolated image.
# Backport against the exact serving image used in the stability campaign.
ARG BASE_IMAGE=10.34.211.140:30500/vllm-lmcache@sha256:6f4bb2efe7a6eb9933fabaaca2f8c5e8aa2db053ca56ca54301087ca8c1613bc
FROM ${BASE_IMAGE}

LABEL org.opencontainers.image.version="lmcache-mp-abort-1"

COPY lmcache-mp-abort.patch /tmp/lmcache-mp-abort.patch
RUN cd /usr/local/lib/python3.12/dist-packages && \
    printf '%s\n' \
      'afa0665fe589b1c7561be3b5b37eea304a1501712aadfa6c6f9e6ddf5b1c8708  lmcache/integration/vllm/lmcache_mp_connector.py' \
      '7d02a8ee1fa39dbc127fdbcdc3317f9c212b9ce85cf2a9f7fd9cbcabe17d5ab0  lmcache/integration/vllm/lmcache_mp_metadata.py' \
      'ffab2722b5c64fd308709a87f7782d3415a5183fb58fdd56afef67e56f9ce22e  lmcache/integration/vllm/vllm_multi_process_adapter.py' \
      | sha256sum -c - && \
    patch --batch --forward --fuzz=0 -p1 < /tmp/lmcache-mp-abort.patch && \
    rm /tmp/lmcache-mp-abort.patch
