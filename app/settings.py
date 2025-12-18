from pydantic_settings import BaseSettings

class Settings(BaseSettings):
    env: str = "dev"

    chroma_persist_dir: str = "./chroma"
    chroma_collection: str = "quantconnect_docs"
    embedding_model: str = "BAAI/bge-small-en-v1.5"

# change URL to match LLM chat endpoint
    llm_base_url: str = "http://127.0.0.1:8001"
    llm_api_key: str | None = None
# change model to match ID of LLM used. Run "Invoke-RestMethod http://127.0.0.1:8001/v1/models" to return ID
    llm_model: str = r"D:\llama.cpp\models\qwen2.5-7b-instruct-q4_k_m.gguf"
    llm_timeout_s: float = 120.0
