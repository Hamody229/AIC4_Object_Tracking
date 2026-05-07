FROM pytorch/pytorch:2.2.0-cuda12.1-cudnn8-runtime

ENV DEBIAN_FRONTEND=noninteractive
ENV PYTHONUNBUFFERED=1

# ── System deps ───────────────────────────────────────────────────────────────
RUN apt-get update && apt-get install -y --no-install-recommends \
    git \
    libgl1-mesa-glx \
    libglib2.0-0 \
    libturbojpeg \
    && rm -rf /var/lib/apt/lists/*

WORKDIR /workspace

RUN pip install --no-cache-dir --force-reinstall "numpy==1.24.4"

RUN pip install --no-cache-dir --force-reinstall scipy==1.10.1

COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

RUN pip install --no-cache-dir tensorboardX tensorboard

RUN rm -f /opt/conda/lib/python3.10/site-packages/typing_extensions.py && \
    rm -rf /opt/conda/lib/python3.10/site-packages/typing_extensions-*.dist-info && \
    pip install --no-cache-dir --force-reinstall typing_extensions==4.8.0 easydict==1.10

RUN pip install --no-cache-dir --force-reinstall "numpy==1.24.4"

# ── TensorRT + ONNX ───────────────────────────────────────────────────────────
RUN pip install --no-cache-dir tensorrt onnx onnxscript

RUN python -c "\
import timm; \
timm.create_model('deit_tiny_patch16_224', pretrained=True, num_classes=0); \
print('deit_tiny weights cached')"

COPY ORTrack/ /workspace/ORTrack/

RUN sed -i 's/from torch._six import string_classes/string_classes = (str, bytes)/g' \
    /workspace/ORTrack/lib/train/data/loader.py

ENV PYTHONPATH="/workspace/ORTrack"

COPY main.py .
COPY processing_utils.py .

CMD ["python", "main.py"]