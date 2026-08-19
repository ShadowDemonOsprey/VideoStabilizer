from pathlib import Path
from typing import Literal, Optional
from pydantic import Field, field_validator
from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        case_sensitive=False,
        extra="ignore",
    )

    # App
    app_name: str = "VideoStabilizer"
    app_version: str = "0.1.0"
    debug: bool = False
    environment: Literal["development", "staging", "production"] = "development"

    # API
    api_host: str = "0.0.0.0"
    api_port: int = 8000
    api_workers: int = 4
    api_timeout: int = 300
    max_upload_size: int = 2 * 1024 * 1024 * 1024  # 2GB

    # Authentication
    secret_key: str = Field(..., min_length=32)
    algorithm: str = "HS256"
    access_token_expire_minutes: int = 60 * 24  # 24 hours
    refresh_token_expire_days: int = 30

    # Database
    database_url: str = "postgresql+asyncpg://postgres:postgres@localhost:5432/videostabilizer"
    database_pool_size: int = 20
    database_max_overflow: int = 10

    # Redis
    redis_url: str = "redis://localhost:6379/0"
    redis_max_connections: int = 50

    # Celery
    celery_broker_url: str = "redis://localhost:6379/1"
    celery_result_backend: str = "redis://localhost:6379/2"
    celery_task_serializer: str = "json"
    celery_result_serializer: str = "json"
    celery_accept_content: list[str] = ["json"]
    celery_timezone: str = "UTC"
    celery_enable_utc: bool = True

    # Storage
    storage_type: Literal["local", "s3", "gcs", "minio"] = "local"
    storage_local_path: Path = Path("./data/videos")
    storage_s3_bucket: Optional[str] = None
    storage_s3_region: str = "us-east-1"
    storage_s3_access_key: Optional[str] = None
    storage_s3_secret_key: Optional[str] = None
    storage_gcs_bucket: Optional[str] = None
    storage_gcs_credentials_path: Optional[Path] = None
    storage_minio_endpoint: Optional[str] = None
    storage_minio_access_key: Optional[str] = None
    storage_minio_secret_key: Optional[str] = None
    storage_minio_bucket: str = "videostabilizer"
    storage_minio_secure: bool = False

    # Processing
    max_concurrent_jobs: int = 10
    default_algorithm: str = "hybrid"
    gpu_enabled: bool = True
    gpu_device_ids: str = "0"
    tensorrt_enabled: bool = True
    tensorrt_precision: Literal["fp32", "fp16", "int8"] = "fp16"
    batch_size: int = 4
    num_workers: int = 4

    # Models
    models_dir: Path = Path("./models")
    model_cache_dir: Path = Path("./models/cache")
    difrint_model_path: Optional[str] = None
    stable_net_model_path: Optional[str] = None
    raft_model_path: Optional[str] = None

    # Monitoring
    metrics_enabled: bool = True
    metrics_port: int = 9090
    log_level: Literal["DEBUG", "INFO", "WARNING", "ERROR"] = "INFO"
    log_format: Literal["json", "console"] = "json"
    sentry_dsn: Optional[str] = None
    jaeger_endpoint: Optional[str] = None

    # Rate Limiting
    rate_limit_requests: int = 100
    rate_limit_window: int = 60

    @field_validator("storage_local_path", "models_dir", "model_cache_dir", mode="before")
    @classmethod
    def expand_path(cls, v: str | Path) -> Path:
        if isinstance(v, str):
            return Path(v).expanduser().resolve()
        return v.expanduser().resolve()

    @property
    def gpu_devices(self) -> list[int]:
        return [int(x.strip()) for x in self.gpu_device_ids.split(",") if x.strip()]


settings = Settings()