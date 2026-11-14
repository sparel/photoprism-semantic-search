FROM python:3.12-slim AS runtime
ENV PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1
WORKDIR /app
COPY pyproject.toml README.md LICENSE ./
COPY photosearch ./photosearch
RUN pip install --no-cache-dir ".[web]"
USER 1000:1000
EXPOSE 8090
CMD ["uvicorn", "--factory", "photosearch.web.app:app", "--host", "0.0.0.0", "--port", "8090", \
     "--workers", "1", "--no-proxy-headers", "--no-access-log"]

# docker build --target test .   runs the test suite in Linux (incl. the symlink test)
FROM runtime AS test
USER root
COPY tests ./tests
RUN pip install --no-cache-dir ".[dev]"
USER 1000:1000
RUN python -m pytest -q -p no:cacheprovider tests

FROM runtime
