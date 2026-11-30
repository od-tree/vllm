# syntax=docker/dockerfile:1
# SPDX-License-Identifier: Apache-2.0
ARG BASE_IMAGE=vllm/vllm-openai:v0.18.0@sha256:96c7e88811a07030f27bc44cd71b9007258a15f130cfec2bb4ab057512238b05
FROM ${BASE_IMAGE}

USER root
SHELL ["/bin/bash", "-euo", "pipefail", "-c"]
ARG VLLM_REF=2e61139684fd908e1e7c9409a27136e0fb74d45c
ARG FA3_REF=57db5bb602f200b864acc600c3a50df4a50595c0
ARG BUILD_JOBS=12
ARG WITH_NSIGHT=0
ENV HEADTP_HOME=/opt/headtp HEADTP_WORKDIR=/workspace/headtp
WORKDIR /opt/headtp
COPY . /opt/headtp/bench/

RUN bash bench/build-env.sh "$VLLM_REF" "$FA3_REF" "$BUILD_JOBS" "$WITH_NSIGHT"
ENV HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
WORKDIR /workspace/headtp
ENTRYPOINT []
CMD ["/bin/bash"]
