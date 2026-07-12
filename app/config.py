from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    model_config = SettingsConfigDict(env_file=".env", extra="ignore")

    api_key: str = "dev-key"
    openai_api_key: str | None = None
    openai_model: str = "gpt-4o-mini"


settings = Settings()
