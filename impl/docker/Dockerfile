# OpenVINO runtime + development tooling for Intel GPU / NPU.
# The image tag is kept in sync with the OpenVINO version in impl/pyproject.toml.
FROM openvino/ubuntu24_dev:2026.4.1

USER root
ENV DEBIAN_FRONTEND=noninteractive
ENV HOME=/root
ENV VIRTUAL_ENV=
ENV PATH="/root/.local/bin:${PATH}"

RUN apt-get update \
    && apt-get install -y --no-install-recommends ca-certificates curl \
    && rm -rf /var/lib/apt/lists/*

# uv (installs Python 3.12 if the base image does not provide it)
RUN curl -LsSf https://astral.sh/uv/install.sh | sh

WORKDIR /app

# Install dependencies first so source-only changes reuse the cached layer.
COPY impl /app/impl
RUN cd /app/impl && uv sync --frozen

WORKDIR /app

CMD ["bash"]
