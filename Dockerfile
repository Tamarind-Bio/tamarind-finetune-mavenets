# MAVE / DMS fitness-landscape training. Public base image; there are no weights to bake (both architectures train from
# scratch). torch 2.5.1 with the cu124 build (runs on T4, L4, L40S and A100), as in the built-in tool's image.
FROM python:3.10-slim-bookworm

ENV PYTHONUNBUFFERED=1 DEBIAN_FRONTEND=noninteractive
# build-essential: torch.compile (used by the training loop) compiles C++ and Triton helpers at run time.
RUN apt-get update && apt-get install -y --no-install-recommends build-essential libgomp1 libglib2.0-0 libx11-6 \
    && rm -rf /var/lib/apt/lists/*

# --extra-index-url, not --index-url: with the PyTorch index alone, pip 23 (this base image's) rejects the typing_extensions wheel (its
# metadata Name is typing_extensions, the index says typing-extensions), falls back to the sdist, and cannot fetch its build
# requirement flit_core from an index that has only torch wheels (staging build v1: "No matching distribution found for flit_core").
# The local version +cu124 sorts above the plain 2.5.1, so the CUDA 12.4 build from the PyTorch index is still the one installed.
RUN pip install --no-cache-dir --extra-index-url https://download.pytorch.org/whl/cu124 torch==2.5.1 torchvision==0.20.1

# The SDK from a pinned commit of the public repo (PyPI 0.7.1 lacks tm.log_dataset), then the library's dependencies at the
# versions the local CPU smoke test ran with. torch-scatter is not installed: only the graph network (mavenets.network.mpn),
# which this tool never builds, imports it.
RUN pip install --no-cache-dir \
    https://github.com/Tamarind-Bio/tamarind-cli/archive/23aa8b33d5e0af24c53518a4eb9739329696eecf.tar.gz \
    "numpy<2" pandas==2.3.3 scipy==1.15.3 einops==0.8.2 scikit-learn==1.7.2 tqdm==4.70.1 matplotlib==3.10.9 \
    mdtraj==1.10.3 torch-geometric==2.8.1 pyyaml

# The platform runs the container as uid 1000, which has no passwd entry in this image. torch.compile's inductor backend calls
# getpass.getuser() to name its cache directory and raised KeyError: 'getpwuid(): uid not found: 1000' on the first training step
# (staging job ft-sweep-mavenets-1). USER makes getuser() answer from the environment; the cache directories are set to /tmp so
# inductor and triton do not depend on a home directory.
ENV USER=tamarind \
    TORCHINDUCTOR_CACHE_DIR=/tmp/torchinductor_cache \
    TRITON_CACHE_DIR=/tmp/triton_cache

WORKDIR /app
COPY . /app
