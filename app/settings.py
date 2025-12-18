from pydantic_settings import BaseSettings


class Settings(BaseSettings):
    env: str = "dev"
    chroma_persist_dir: str = "./chroma"
    chroma_collection: str = "quantconnect_docs"
    embedding_model: str = "BAAI/bge-small-en-v1.5"

    llm_base_url: str = "http://127.0.0.1:8001"  # vLLM default if you run it there
    llm_api_key: str | None = None
    llm_model: str = "local-model"
    llm_timeout_s: float = 60.0