from pydantic_settings import BaseSettings


class Settings(BaseSettings):
    env: str = "dev"
    chroma_persist_dir: str = "./chroma"
    chroma_collection: str = "quantconnect_docs"
    embedding_model: str = "BAAI/bge-small-en-v1.5"

    llm_base_url = "http://127.0.0.1:8001"
    llm_model = "qwen2.5-7b-instruct-gguf" 
    llm_timeout_s: float = 60.0