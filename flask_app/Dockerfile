FROM python:3.11-slim

WORKDIR /app

RUN apt-get update && apt-get install -y \
    gcc \
    && apt-get clean \
    && rm -rf /var/lib/apt/lists/*

COPY flask_requirements.txt .
RUN pip install --no-cache-dir -r flask_requirements.txt

COPY flask_app/ ./flask_app/
COPY src/ ./src/

ENV PYTHONPATH="/app"
ENV FLASK_APP="flask_app/app.py"
ENV FLASK_ENV="production"

EXPOSE 5001

CMD ["python", "flask_app/app.py"]
