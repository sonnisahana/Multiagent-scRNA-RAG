# src/config/settings.py — central app configuration (Member 4)
from __future__ import annotations
from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    model_config = SettingsConfigDict(env_file=".env", extra="ignore")

    app_name: str = "Multiagent scRNA-RAG"
    api_host: str = "0.0.0.0"
    api_port: int = 8000
    api_base_url: str = "http://localhost:8000"

    runs_dir: str = "runs"
    upload_dir: str = "data/uploads"

    # LLM (reused from Member 2/3 Ollama setup)
    ollama_base_url: str = "http://localhost:11434/v1"
    ollama_model: str = "llama3.1"
    llm_methods_section: bool = True          # FR-21: LLM-written Methods

    # RAG inputs frozen at Gate 2 (PROTOCOL.md sections 6.4 and 10)
    kb1_index: str = "data/kb/kb1_index_v2"
    evidence_manifest: str = "data/kb/parameter_evidence.v2.json"
    # Resolution extractor chosen on the extraction test: "gemma3:27b" or "regex".
    resolution_extractor: str = "gemma3:27b"
    extractor_fallback: str = "regex"         # used, and logged, only if the LLM call fails
    extraction_cache: str = "data/kb/extraction_cache.jsonl"
    # Router (arm A3): decides before clustering whether literature evidence applies
    router_model: str = "gemma3:27b"
    router_cache: str = "data/kb/router_cache.jsonl"
    # App: the data choose the resolution; the literature (incl. a live PMC search) checks it
    app_resolution_mode: str = "stability"
    live_literature_search: bool = True

    # Observability (Arize Phoenix); off by default, enable with TRACING=1
    tracing: bool = False
    phoenix_endpoint: str = "http://localhost:6006"

    log_level: str = "INFO"
    max_retries: int = 3


settings = Settings()