FROM python:3.12-slim
WORKDIR /app
COPY pyproject.toml ./
RUN pip install --no-cache-dir torch --index-url https://download.pytorch.org/whl/cpu \
 && pip install --no-cache-dir numpy biopython prometheus_client
COPY protein_mlops ./protein_mlops
COPY data/raw ./data/raw
RUN python -m protein_mlops.dataset --raw data/raw --out data/built
USER 10001
EXPOSE 8000
ENTRYPOINT ["python", "-m", "protein_mlops.train"]
