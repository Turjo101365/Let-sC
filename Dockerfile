# syntax=docker/dockerfile:1
# Let'sC APEX possession pipeline (command-line). The match data is gated, so it is not in the image:
# mount it at /app/data, e.g.  docker run --rm -v "$PWD/data:/app/data" -v "$PWD/out:/app/evaluation/results" <image>
FROM python:3.14-slim
ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1 \
    PIP_DISABLE_PIP_VERSION_CHECK=1
WORKDIR /app
COPY requirements.txt ./
RUN pip install -r requirements.txt
RUN useradd --create-home --uid 10001 app
COPY --chown=app:app . .
USER app
VOLUME ["/app/data"]
ENTRYPOINT ["python"]
CMD ["apex_architecture_model.py"]
