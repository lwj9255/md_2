FROM pytorch/pytorch:2.5.1-cuda11.8-cudnn9-runtime

WORKDIR /workspace

RUN apt-get update && apt-get install -y --no-install-recommends \
    git ca-certificates \
 && rm -rf /var/lib/apt/lists/*

COPY requirements_linux.txt /workspace/requirements_linux.txt

RUN python -m pip install --upgrade pip \
 && pip install --no-cache-dir -r requirements_linux.txt

COPY . /workspace

CMD ["python", "system/main.py", "--help"]
