# RealVisXL V5.0 (SDXL) Runpod Serverless worker.
# Weights baked in: fp16 single-file checkpoint + SDXL pipeline configs.
FROM pytorch/pytorch:2.14.1-cuda13.0-cudnn9-runtime

ENV DEBIAN_FRONTEND=noninteractive
RUN apt-get update && apt-get install -y --no-install-recommends \
      curl ca-certificates libgl1 libglib2.0-0 \
    && rm -rf /var/lib/apt/lists/*

RUN pip install --break-system-packages --no-cache-dir \
      "runpod==2.5.0" \
      "diffusers==0.43.0" \
      "transformers==5.27.1" \
      "accelerate==1.16.0" \
      "safetensors>=0.5.0" \
      "huggingface-hub>=2.4.0,<3.0" \
      Pillow numpy regex requests filelock tqdm protobuf

# RealVisXL V5.0 (SG161222, Open RAIL++-M), pinned revision.
ARG HF_REV=ac93e0dda1f6d448cae19bbfab8c5e720a5e48bc
ARG HF_BASE=https://huggingface.co/SG161222/RealVisXL_V5.0/resolve/${HF_REV}
RUN set -e; mkdir -p /opt/models/realvisxl/config/scheduler \
      /opt/models/realvisxl/config/text_encoder \
      /opt/models/realvisxl/config/text_encoder_2 \
      /opt/models/realvisxl/config/tokenizer \
      /opt/models/realvisxl/config/tokenizer_2 \
      /opt/models/realvisxl/config/unet \
      /opt/models/realvisxl/config/vae \
    && cd /opt/models/realvisxl/config \
    && for f in model_index.json \
                scheduler/scheduler_config.json \
                text_encoder/config.json \
                text_encoder_2/config.json \
                tokenizer/merges.txt tokenizer/special_tokens_map.json \
                tokenizer/tokenizer_config.json tokenizer/vocab.json \
                tokenizer_2/merges.txt tokenizer_2/special_tokens_map.json \
                tokenizer_2/tokenizer_config.json tokenizer_2/vocab.json \
                unet/config.json \
                vae/config.json; do \
        curl -fsSL --retry 5 --retry-delay 3 -o "$f" "$HF_BASE/$f"; \
      done \
    && cd /opt/models/realvisxl \
    && curl -fsSL --retry 5 --retry-delay 3 -o RealVisXL_V5.0_fp16.safetensors \
       "$HF_BASE/RealVisXL_V5.0_fp16.safetensors" \
    && printf '%s\n' \
       "6a35a7855770ae9820a3c931d4964c3817b6d9e3c6f9c4dabb5b3a94e5643b80  RealVisXL_V5.0_fp16.safetensors" \
       | sha256sum -c -

COPY handler.py /opt/handler.py

ENV REALVISXL_DIR=/opt/models/realvisxl \
    PYTHONUNBUFFERED=1 \
    HF_HUB_DISABLE_TELEMETRY=1 \
    HF_HUB_OFFLINE=1 \
    PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True

CMD ["python", "-u", "/opt/handler.py"]
