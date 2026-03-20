from pydantic_settings import BaseSettings, SettingsConfigDict

class Settings(BaseSettings):
    anthropic_api_key: str
    nvidia_api_key: str = ""
    router_threshold: float = 0.5
    default_nvidia_model: str = "meta/llama-3.3-70b-instruct"
    proxy_port: int = 9099
    session_ttl_hours: int = 24
    anthropic_timeout_seconds: int = 120
    nvidia_timeout_seconds: int = 60

    model_config = SettingsConfigDict(env_file=".env")

settings = Settings()
