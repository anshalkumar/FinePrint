# Runs the API and the web demo. Port 7860 is what Hugging Face Spaces expects.
FROM python:3.12-slim
RUN useradd --create-home app
WORKDIR /home/app
COPY pyproject.toml README.md LICENSE ./
COPY src ./src
RUN pip install --no-cache-dir ".[api]"
USER app
EXPOSE 7860
HEALTHCHECK CMD python -c "import urllib.request as u; u.urlopen('http://127.0.0.1:7860/api/health')"
CMD ["fineprint", "serve", "--host", "0.0.0.0", "--port", "7860"]
