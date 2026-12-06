"""Configuration management for the AI Operations Engine.

Optimized for Python 3.12 with improved type annotations and validation.
"""

import os
from typing import List, Optional
from pydantic import Field, ValidationInfo, field_validator, model_validator
from pydantic_settings import BaseSettings as PydanticBaseSettings, SettingsConfigDict


class DatabaseSettings(PydanticBaseSettings):  # Python 3.12 compatible
    """Database configuration."""
    
    url: str = "postgresql://postgres:postgres@localhost:11432/novacron"
    pool_size: int = 20
    max_overflow: int = 10
    pool_timeout: int = 30
    pool_recycle: int = 3600
    
    model_config = SettingsConfigDict(env_prefix="DB_")


class RedisSettings(PydanticBaseSettings):
    """Redis configuration for caching and queuing."""
    
    url: str = "redis://localhost:6379/0"
    max_connections: int = 100
    retry_on_timeout: bool = True
    socket_timeout: int = 5
    
    model_config = SettingsConfigDict(env_prefix="REDIS_")


class MLSettings(PydanticBaseSettings):
    """Machine learning model configuration."""
    
    # Model paths
    model_storage_path: str = "/var/lib/novacron/ai-models"
    model_registry_url: Optional[str] = None
    
    # Training parameters
    train_batch_size: int = 1000
    inference_batch_size: int = 100
    model_update_interval: int = 3600  # seconds
    
    # Feature engineering
    feature_window_size: int = 24  # hours
    prediction_horizon: int = 30  # minutes
    min_samples_for_training: int = 1000
    
    # Performance thresholds
    failure_prediction_threshold: float = 0.7
    anomaly_detection_threshold: float = 0.95
    drift_detection_threshold: float = 0.1

    # Largest number of rows (or workload x node pairs) one request may ask
    # the models to score. Bounds the CPU a single request can consume.
    max_request_items: int = Field(default=1000, ge=1)

    # HMAC-SHA256 key for model files (see models.persistence). When set,
    # files are signed on save and unsigned or mismatching files are refused
    # before they are unpickled. Required in production.
    model_signing_key: Optional[str] = None
    
    model_config = SettingsConfigDict(env_prefix="ML_", protected_namespaces=())


class NovaCronSettings(PydanticBaseSettings):
    """NovaCron API integration settings."""
    
    api_url: str = "http://localhost:8090"
    ws_url: str = "ws://localhost:8090"
    api_timeout: int = 30
    max_retries: int = 3
    retry_backoff: float = 1.0
    
    # Authentication: the engine logs in to the api-server with this account
    # (POST /api/auth/login) and uses the returned bearer token.
    username: str = "ai-engine"
    password: str = "changeme"
    
    model_config = SettingsConfigDict(env_prefix="NOVACRON_")


class MonitoringSettings(PydanticBaseSettings):
    """Monitoring and observability settings."""
    
    # Prometheus metrics
    metrics_port: int = 9100
    metrics_path: str = "/metrics"
    
    # Logging
    log_level: str = "INFO"
    log_format: str = "json"
    log_file: Optional[str] = None
    
    # Health checks
    health_check_interval: int = 60
    health_check_timeout: int = 10
    
    model_config = SettingsConfigDict(env_prefix="MONITORING_")


class SecuritySettings(PydanticBaseSettings):
    """Security and authentication settings."""
    
    # Shared secret for every /api/* route, sent in the api_key_header header.
    # Unset: /api/* answers only loopback clients (see api.main).
    api_key: Optional[str] = None
    api_key_header: str = "X-API-Key"

    # CORS
    enable_cors: bool = True
    allowed_origins: List[str] = ["http://localhost:8092", "http://localhost:3001"]
    
    model_config = SettingsConfigDict(env_prefix="SECURITY_")


class Settings(PydanticBaseSettings):  # Python 3.12 optimized
    """Main application settings."""
    
    # Environment
    environment: str = "development"
    debug: bool = False
    testing: bool = False
    
    # API server for `python -m ai_engine.api.main` (the container CMD).
    # Loopback by default; set AI_ENGINE_HOST=0.0.0.0 to serve other hosts
    # (then also set SECURITY_API_KEY, or /api/* stays loopback-only).
    host: str = Field(default="127.0.0.1", validation_alias="AI_ENGINE_HOST")
    port: int = Field(default=8093, validation_alias="AI_ENGINE_PORT")
    workers: int = 1
    
    # Sub-configurations
    database: DatabaseSettings = DatabaseSettings()
    redis: RedisSettings = RedisSettings()
    ml: MLSettings = MLSettings()
    novacron: NovaCronSettings = NovaCronSettings()
    monitoring: MonitoringSettings = MonitoringSettings()
    security: SecuritySettings = SecuritySettings()
    
    @field_validator("debug")
    def set_debug_mode(cls, v: bool, info: ValidationInfo) -> bool:
        """Set debug mode based on environment."""
        if info.data.get("environment") == "development":
            return True
        return v
    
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
    model_config = SettingsConfigDict(env_file=".env", env_file_encoding="utf-8", case_sensitive=False)


def get_settings() -> Settings:
    """Get application settings singleton."""
    return Settings()