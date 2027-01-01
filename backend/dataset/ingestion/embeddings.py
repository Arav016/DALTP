"""Text embeddings for RAG.

By default embeddings go through OpenRouter with the visitor's own key, using
openai/text-embedding-ada-002. That is the same model as DALTP's original
Azure OpenAI deployment, so vectors stored before the switch stay searchable.

Set DALTP_EMBEDDINGS_PROVIDER=azure to use Azure OpenAI instead (needs
AZURE_API_KEY, AZURE_ENDPOINT, API_VERSION and Text_embedding_model).
"""

import os

from openai import AzureOpenAI, OpenAI

from backend import credentials

DEFAULT_OPENROUTER_EMBEDDING_MODEL = "openai/text-embedding-ada-002"


def embeddings_provider():
    return (os.getenv("DALTP_EMBEDDINGS_PROVIDER") or "openrouter").strip().lower()


def openrouter_embedding_model():
    return os.getenv("DALTP_EMBEDDING_MODEL") or DEFAULT_OPENROUTER_EMBEDDING_MODEL


def _azure_embeddings(text):
    azure_api_key = os.getenv("AZURE_API_KEY")
    if not azure_api_key:
        raise ValueError("Set AZURE_API_KEY before running ingestion with DALTP_EMBEDDINGS_PROVIDER=azure.")
    azure_endpoint = os.getenv("AZURE_ENDPOINT")
    api_version = os.getenv("API_VERSION")
    if not azure_endpoint or not api_version:
        raise ValueError("AZURE_ENDPOINT and API_VERSION must be set when using Azure OpenAI.")
    client = AzureOpenAI(api_key=azure_api_key, api_version=api_version, azure_endpoint=azure_endpoint)
    response = client.embeddings.create(model=os.getenv("Text_embedding_model"), input=text)
    return [item.embedding for item in response.data]


def _openrouter_embeddings(text):
    client = OpenAI(
        base_url=os.getenv("OPENROUTER_API_BASE") or credentials.OPENROUTER_API_BASE,
        api_key=credentials.require_openrouter_key(),
        timeout=120.0,
    )
    response = client.embeddings.create(model=openrouter_embedding_model(), input=text)
    vectors = [item.embedding for item in response.data]
    if len(vectors) != len(text):
        raise ValueError("The embedding service returned a different number of vectors than texts sent.")
    return vectors


def generate_embeddings(text):
    if embeddings_provider() == "azure":
        return _azure_embeddings(text)
    return _openrouter_embeddings(text)
