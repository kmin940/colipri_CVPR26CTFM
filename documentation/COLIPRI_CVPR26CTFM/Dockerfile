FROM pytorch/pytorch:2.6.0-cuda12.4-cudnn9-runtime

ENV DEBIAN_FRONTEND=noninteractive
ENV TZ=Etc/UTC

RUN apt-get update && apt-get install -y --no-install-recommends \
    tzdata ca-certificates \
    && rm -rf /var/lib/apt/lists/*

WORKDIR /opt/app

# Dependencies are installed system-wide (not with --user) so that the image
# works under any UID, e.g. `docker run --user $(id -u):$(id -g)`.
COPY requirements.txt /opt/app/
RUN pip install --no-cache-dir -U pip && \
    pip install --no-cache-dir -r requirements.txt

# COLIPRI package, installed from the source staged by build_docker.sh.
# --no-deps: dependencies are pinned in requirements.txt and torch comes from
# the base image.
COPY colipri_src/ /opt/app/colipri_src/
RUN pip install --no-cache-dir --no-deps /opt/app/colipri_src

# Model weights (COLIPRI-CRM), baked into the image
COPY model.safetensors /opt/app/checkpoints/model.safetensors

COPY transforms.py extract_feat_LP.py extract_feat_LP.sh /opt/app/
RUN chmod -R a+rX /opt/app && chmod +x /opt/app/extract_feat_LP.sh

# UID 1000 matches the typical host user, so bind-mounted output directories
# are writable out of the box.
RUN groupadd -g 1000 user && useradd -u 1000 -g user -m user \
    && mkdir -p /workspace/inputs /workspace/outputs \
    && chown -R user:user /workspace

ENV COLIPRI_CHECKPOINT=/opt/app/checkpoints/model.safetensors
# Everything needed at run time is baked in; no network access required.
ENV HF_HUB_OFFLINE=1
# Writable under any UID, in case some library wants a cache directory.
ENV HF_HOME=/tmp/huggingface
ENV MPLCONFIGDIR=/tmp/matplotlib

USER user
ENTRYPOINT []
