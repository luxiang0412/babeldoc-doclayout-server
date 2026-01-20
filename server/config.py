from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    """Server configuration using pydantic-settings."""

    # Server settings
    host: str = "0.0.0.0"
    port: int = 8000

    # Model settings
    model_path: str  # Required - path to the model.pt file
    device: str = "cuda:0"  # or "cpu", "cuda:1", etc.
    conf_threshold: float = 0.2

    model_config = SettingsConfigDict(env_prefix="DOCLAYOUT_", env_file=".env")


# Global settings instance (lazy loaded)
_settings: Settings | None = None


def get_settings() -> Settings:
    """Get or create the global settings instance."""
    global _settings
    if _settings is None:
        _settings = Settings()
    return _settings
