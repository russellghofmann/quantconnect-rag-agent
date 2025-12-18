from pydantic_settings import BaseSettings


class Settings(BaseSettings):
    env: str = "dev"
    chroma_persist_dir: str = "./chroma"
    chroma_collection: str = "quantconnect_docs"
    embedding_model: str = "BAAI/bge-small-en-v1.5"
