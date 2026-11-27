from fastembed import TextEmbedding
import os

name = os.getenv(
    "EMBEDDING_MODEL",
    "BAAI/bge-small-en-v1.5"
)

print(f"Downloading embedding model: {name}")

TextEmbedding(model_name=name)

print("Model cache ready.")
