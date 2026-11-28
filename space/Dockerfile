# The scoring service, as a Hugging Face Docker Space. The deployment puts the toolkit's package in toolkit/.
FROM python:3.12-slim

RUN useradd --create-home --uid 1000 user
WORKDIR /app

COPY toolkit ./toolkit
# The toolkit with the Space's pinned dependencies, and the Pillow it was tested with.
RUN pip install --no-cache-dir "./toolkit[space]" "pillow==13.0.0"

COPY app.py page.py store.py ./
USER user
ENV DATA_DIR=/tmp/lorentz PYTHONUNBUFFERED=1
EXPOSE 7860
CMD ["uvicorn", "app:create_app", "--factory", "--host", "0.0.0.0", "--port", "7860"]
