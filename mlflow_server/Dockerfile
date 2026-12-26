# syntax=docker/dockerfile:1
FROM python:3.10-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1

WORKDIR /mlflow

RUN --mount=type=cache,target=/root/.cache/pip \
    pip install --default-timeout=300 --retries 10 mlflow==3.18.0

EXPOSE 5000

# Métriques et paramètres dans SQLite, modèles et artefacts dans /mlflow/artifacts.
# --serve-artifacts : le serveur reçoit les artefacts par HTTP, donc les clients
# (ta machine, Prefect) n'ont pas besoin d'accéder au disque du conteneur.
CMD ["mlflow", "server", \
     "--host", "0.0.0.0", \
     "--port", "5000", \
     "--backend-store-uri", "sqlite:////mlflow/mlflow.db", \
     "--artifacts-destination", "/mlflow/artifacts", \
     "--serve-artifacts"]
