FROM python:3.10-slim

RUN apt-get update && apt-get install -y \
    git \
    build-essential \
    && rm -rf /var/lib/apt/lists/*

WORKDIR /code

ENV PYTHONUNBUFFERED=1

COPY ./backend/requirements.txt /code/requirements.txt
RUN pip install --no-cache-dir --upgrade -r /code/requirements.txt

COPY ./backend /code/backend
COPY ./data /code/data

WORKDIR /code/backend

CMD ["uvicorn", "main:app", "--host", "0.0.0.0", "--port", "8000"]
