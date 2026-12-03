# Reproducible environment: Python 3.13 with the exact library versions, and Node for the maths guide (Word file).
# Build:  docker build -t rr-auction-engine .
# Run:    docker run --rm -v "$PWD/inputs/data_pack:/app/inputs/data_pack" -v "$PWD/docker_submission:/app/submission" rr-auction-engine
# The regenerated submission files appear in ./docker_submission on your machine.
FROM python:3.13-slim
RUN apt-get update && apt-get install -y --no-install-recommends nodejs npm && rm -rf /var/lib/apt/lists/*
WORKDIR /app
COPY requirements.txt package.json ./
RUN pip install --no-cache-dir -r requirements.txt && npm install --omit=dev
COPY . .
CMD ["sh", "-c", "python3 check_data_pack.py && python3 run_pipeline.py && python3 verify_against_reference.py"]
