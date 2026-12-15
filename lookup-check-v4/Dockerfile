# The environment that exports the lookup check: python:3.12.16-slim-trixie, pinned by digest,
# with packages installed only from requirements.txt's hashes. Neither output holds a timestamp.
FROM python@sha256:5b5fe805d367f8f5a359ded6ab2652b7f9a206453ee6ee789c0045ba6ec15016
COPY requirements.txt /tmp/requirements.txt
RUN pip install --no-cache-dir --disable-pip-version-check --require-hashes --only-binary=:all: -r /tmp/requirements.txt
COPY export.py /opt/export.py
ENV HF_HUB_OFFLINE=1
ENTRYPOINT ["python", "/opt/export.py"]
