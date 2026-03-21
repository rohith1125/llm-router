from pydantic_settings import BaseSettings, SettingsConfigDict

class Settings(BaseSettings):
    anthropic_api_key: str = ""  # Optional: if set, used for Anthropic; otherwise incoming auth headers are forwarded
    nvidia_api_key: str = ""
    router_threshold: float = 0.5
    default_nvidia_model: str = "meta/llama-3.3-70b-instruct"
    proxy_port: int = 9099
    session_ttl_hours: int = 24
    anthropic_timeout_seconds: int = 120
    nvidia_timeout_seconds: int = 60

    model_config = SettingsConfigDict(env_file=".env", env_file_encoding="utf-8")

settings = Settings()
