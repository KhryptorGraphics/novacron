"""Configuration management for the AI Operations Engine.

Settings come from environment variables, then from ``.env`` in the working
directory. Optimized for Python 3.12 with improved type annotations and
validation.
"""

import os
from typing import List, Optional
from pydantic import Field, ValidationInfo, field_validator, model_validator
from pydantic_settings import BaseSettings as PydanticBaseSettings, SettingsConfigDict


def _config(**options) -> SettingsConfigDict:
    # Every group reads the same .env file and skips the other groups' lines
    # (pydantic-settings would otherwise reject them as unknown keys).
    return SettingsConfigDict(env_file=".env", env_file_encoding="utf-8",
                              extra="ignore", **options)


class MLSettings(PydanticBaseSettings):
    """Machine learning model configuration."""
    
    # Model paths
    model_storage_path: str = "/var/lib/novacron/ai-models"
    
    # How far ahead a predicted failure is expected, reported with predictions
    prediction_horizon: int = 30  # minutes
    
    # Failure probability above which a failure is predicted
    failure_prediction_threshold: float = 0.7

    # Largest number of rows (or workload x node pairs) one request may ask
    # the models to score. Bounds the CPU a single request can consume.
    max_request_items: int = Field(default=1000, ge=1)

    # HMAC-SHA256 key for model files (see models.persistence). When set,
    # files are signed on save and unsigned or mismatching files are refused
    # before they are unpickled. Required in production.
    model_signing_key: Optional[str] = None
    
    model_config = _config(env_prefix="ML_", protected_namespaces=())


class NovaCronSettings(PydanticBaseSettings):
    """NovaCron API integration settings."""
    
    api_url: str = "http://localhost:8090"
    api_timeout: int = 30
    max_retries: int = 3
    retry_backoff: float = 1.0
    
    # Authentication: the engine logs in to the api-server with this account
    # (POST /api/auth/login) and uses the returned bearer token.
    username: str = "ai-engine"
    password: str = "changeme"
    
    model_config = _config(env_prefix="NOVACRON_")


class MonitoringSettings(PydanticBaseSettings):
    """Logging and monitoring-loop settings."""
    
    # Logging
    log_level: str = "INFO"
    log_format: str = "json"
    log_file: Optional[str] = None
    
    # Seconds between two passes of the failure and anomaly monitoring loops
    health_check_interval: int = 60
    
    model_config = _config(env_prefix="MONITORING_")


class SecuritySettings(PydanticBaseSettings):
    """Security and authentication settings."""
    
    # Shared secret for every /api/* route, sent in the api_key_header header.
    # Unset: /api/* answers only loopback clients (see api.main).
    api_key: Optional[str] = None
    api_key_header: str = "X-API-Key"

    # CORS
    enable_cors: bool = True
    allowed_origins: List[str] = ["http://localhost:8092", "http://localhost:3001"]
    
    model_config = _config(env_prefix="SECURITY_")


class Settings(PydanticBaseSettings):  # Python 3.12 optimized
    """Main application settings."""
    
    # Environment
    environment: str = "development"
    
    # API server for `python -m ai_engine.api.main` (the container CMD).
    # Loopback by default; set AI_ENGINE_HOST=0.0.0.0 to serve other hosts
    # (then also set SECURITY_API_KEY, or /api/* stays loopback-only).
    host: str = Field(default="127.0.0.1", validation_alias="AI_ENGINE_HOST")
    port: int = Field(default=8093, validation_alias="AI_ENGINE_PORT")
    workers: int = 1
    
    # Sub-configurations, read when Settings is built
    ml: MLSettings = Field(default_factory=MLSettings)
    novacron: NovaCronSettings = Field(default_factory=NovaCronSettings)
    monitoring: MonitoringSettings = Field(default_factory=MonitoringSettings)
    security: SecuritySettings = Field(default_factory=SecuritySettings)
    
    @field_validator("workers")
    def set_workers_count(cls, v: int, info: ValidationInfo) -> int:
        """Set workers based on environment."""
        if info.data.get("environment") == "development":
            return 1
        return max(1, min(v, os.cpu_count() or 1))
    
    @model_validator(mode="after")
    def require_real_secrets_in_production(self) -> "Settings":
        """Reject placeholder credentials in production.

        Single decision point: unlike the removed os.getenv("ENVIRONMENT")
        check on SecuritySettings, this reads Settings.environment, which
        pydantic sources from env vars and .env alike.
        """
        if self.environment.lower() != "production":
            return self
        problems = []
        if not self.security.api_key:
            problems.append("SECURITY_API_KEY")
        if not self.ml.model_signing_key:
            problems.append("ML_MODEL_SIGNING_KEY")
        if self.novacron.password in ("changeme", ""):
            problems.append("NOVACRON_PASSWORD")
        if problems:
            raise ValueError(
                "placeholder credentials are not allowed in production; set: "
                + ", ".join(problems)
            )
        return self
    
    # No populate_by_name: it would also read the generic HOST/PORT env vars
    # (zsh exports HOST=<hostname>), bypassing the AI_ENGINE_* aliases.
    model_config = _config(case_sensitive=False)


def get_settings() -> Settings:
    """Get application settings singleton."""
    return Settings()