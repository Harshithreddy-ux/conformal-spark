FROM python:3.10-slim-bookworm

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    JAVA_HOME=/usr/lib/jvm/java-17-openjdk-amd64

RUN apt-get update && \
    apt-get install -y --no-install-recommends openjdk-17-jre-headless curl git iproute2 && \
    rm -rf /var/lib/apt/lists/*

WORKDIR /workspace

COPY requirements.lock /workspace/requirements.lock
RUN pip install --no-cache-dir -r /workspace/requirements.lock

COPY pyproject.toml README.md /workspace/
COPY src /workspace/src
RUN pip install --no-cache-dir --no-deps -e /workspace

COPY configs /workspace/configs
COPY scripts /workspace/scripts
COPY experiments /workspace/experiments
COPY demo /workspace/demo

CMD ["python", "-m", "bd04.common.spark_session", "--smoke", "--hw", "configs/hw_source.yaml", "--alloc", "S1"]
