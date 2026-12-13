# The portable llama.cpp / GGUF path, containerized.
#
# Honest scope: this image is the GGUF side of the project (FACTS §5). Apple Silicon's
# MLX and Metal cannot run inside a Linux container, so the Mac reference numbers are
# measured on the host, not here. What this image gives you is a reproducible way to
# build llama.cpp, serve a GGUF, and run the same harness against it on a CPU box or an
# NVIDIA host, so the portable rung is not tied to one machine.
#
# Build:  docker build -t gemma4-local .
# Serve:  docker run --rm -p 8080:8080 -v $PWD/models:/models gemma4-local \
#            llama-server -m /models/build/E4B-Q4_K_M.gguf --host 0.0.0.0 --port 8080 -c 4096
#
# For an NVIDIA host, swap the base image for an nvidia/cuda devel image and build
# llama.cpp with -DGGML_CUDA=ON; the harness code is identical.

FROM python:3.11-slim AS build

RUN apt-get update && apt-get install -y --no-install-recommends \
        git build-essential cmake libcurl4-openssl-dev \
    && rm -rf /var/lib/apt/lists/*

# Build llama.cpp (CPU). Pin a commit in your own build for reproducibility; the
# harness records the resolved build number into results.json regardless.
WORKDIR /opt
RUN git clone --depth 1 https://github.com/ggml-org/llama.cpp.git \
    && cmake -S llama.cpp -B llama.cpp/build -DGGML_NATIVE=OFF -DLLAMA_CURL=ON \
    && cmake --build llama.cpp/build --config Release -j \
    && cp llama.cpp/build/bin/llama-* /usr/local/bin/ \
    && cp llama.cpp/convert_hf_to_gguf.py /usr/local/bin/

FROM python:3.11-slim

RUN apt-get update && apt-get install -y --no-install-recommends libgomp1 libcurl4 \
    && rm -rf /var/lib/apt/lists/*

# Bring the built llama.cpp binaries and the conversion script over.
COPY --from=build /usr/local/bin/llama-* /usr/local/bin/
COPY --from=build /usr/local/bin/convert_hf_to_gguf.py /usr/local/bin/

WORKDIR /app
COPY pyproject.toml requirements.txt README.md ./
COPY harness ./harness
COPY quantize ./quantize
COPY analysis ./analysis
COPY models ./models
COPY tests ./tests
RUN pip install --no-cache-dir -e '.[analysis]' \
    && pip install --no-cache-dir transformers safetensors

ENV LLAMA_CPP_DIR=/usr/local/bin
ENV LLAMA_SERVER_URL=http://127.0.0.1:8080

# Default: print the harness help. Override with llama-server ... or python -m harness.bench ...
CMD ["python", "-m", "harness.bench", "--help"]
