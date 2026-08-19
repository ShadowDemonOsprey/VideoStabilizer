from __future__ import annotations

import uuid
from datetime import datetime
from enum import Enum
from pathlib import Path
from typing import Any, Literal, Optional
from pydantic import BaseModel, Field, field_validator


class AlgorithmType(str, Enum):
    TRADITIONAL = "traditional"
    DIFRINT = "difrint"
    STABLE_NET = "stable_net"
    RAFT = "raft"
    HYBRID = "hybrid"


class JobStatus(str, Enum):
    PENDING = "pending"
    QUEUED = "queued"
    PROCESSING = "processing"
    COMPLETED = "completed"
    FAILED = "failed"
    CANCELLED = "cancelled"


class VideoCodec(str, Enum):
    H264 = "h264"
    H265 = "h265"
    AV1 = "av1"
    VP9 = "vp9"


class VideoFormat(str, Enum):
    MP4 = "mp4"
    WEBM = "webm"
    MOV = "mov"
    MKV = "mkv"


class StabilizationRequest(BaseModel):
    input_url: str = Field(..., description="Input video URL (S3, GCS, HTTP, or local path)")
    algorithm: AlgorithmType = Field(default=AlgorithmType.HYBRID)
    strength: float = Field(default=0.8, ge=0.0, le=1.0, description="Stabilization strength")
    output_format: VideoFormat = Field(default=VideoFormat.MP4)
    output_codec: VideoCodec = Field(default=VideoCodec.H264)
    output_resolution: Optional[str] = Field(
        default=None,
        description="Output resolution (e.g., '1920x1080', 'original', '1080p', '4k')"
    )
    rolling_shutter_correction: bool = Field(default=True)
    crop_factor: float = Field(default=0.1, ge=0.0, le=0.5, description="Border crop factor")
    callback_url: Optional[str] = Field(default=None, description="Webhook URL for completion notification")
    priority: int = Field(default=0, ge=-10, le=10, description="Job priority (higher = more urgent)")

    @field_validator("output_resolution")
    @classmethod
    def validate_resolution(cls, v: Optional[str]) -> Optional[str]:
        if v is None or v.lower() == "original":
            return None
        valid_presets = {"1080p": "1920x1080", "4k": "3840x2160", "720p": "1280x720"}
        if v.lower() in valid_presets:
            return valid_presets[v.lower()]
        if "x" in v:
            parts = v.split("x")
            if len(parts) == 2 and parts[0].isdigit() and parts[1].isdigit():
                return v
        raise ValueError(f"Invalid resolution format: {v}")


class StabilizationResponse(BaseModel):
    job_id: uuid.UUID
    status: JobStatus
    message: str
    created_at: datetime
    estimated_duration_seconds: Optional[int] = None


class JobProgress(BaseModel):
    job_id: uuid.UUID
    status: JobStatus
    progress_percent: float = Field(ge=0.0, le=100.0)
    current_stage: str
    frames_processed: int = 0
    total_frames: int = 0
    elapsed_seconds: float = 0.0
    estimated_remaining_seconds: Optional[float] = None
    error_message: Optional[str] = None


class JobResult(BaseModel):
    job_id: uuid.UUID
    status: JobStatus
    output_url: Optional[str] = None
    output_path: Optional[Path] = None
    processing_time_seconds: float
    input_metadata: VideoMetadata
    output_metadata: VideoMetadata
    algorithm_used: AlgorithmType
    metrics: StabilizationMetrics
    created_at: datetime
    completed_at: Optional[datetime] = None
    error_message: Optional[str] = None


class VideoMetadata(BaseModel):
    width: int
    height: int
    fps: float
    duration_seconds: float
    total_frames: int
    codec: str
    bitrate: int
    format: str
    file_size_bytes: int
    has_audio: bool = False
    audio_codec: Optional[str] = None
    audio_bitrate: Optional[int] = None
    rotation: int = 0


class StabilizationMetrics(BaseModel):
    """Quality metrics for stabilization result"""
    motion_smoothness: float = Field(description="Lower is smoother (0-1)")
    distortion_score: float = Field(description="Geometric distortion (0-1)")
    crop_ratio: float = Field(description="Fraction of original frame retained (0-1)")
    psnr: Optional[float] = Field(default=None, description="Peak signal-to-noise ratio")
    ssim: Optional[float] = Field(default=None, description="Structural similarity index")
    processing_fps: float = Field(description="Processing speed (frames/second)")
    gpu_memory_used_mb: Optional[float] = None
    cpu_percent: Optional[float] = None


class VideoInfo(BaseModel):
    path: Path
    metadata: VideoMetadata
    keyframes: list[int] = Field(default_factory=list)
    scene_changes: list[int] = Field(default_factory=list)


class ModelConfig(BaseModel):
    name: str
    version: str
    algorithm: AlgorithmType
    model_path: Path
    config_path: Optional[Path] = None
    input_shape: tuple[int, int, int] = (3, 256, 256)
    output_shape: tuple[int, int, int] = (3, 256, 256)
    max_batch_size: int = 4
    precision: Literal["fp32", "fp16", "int8"] = "fp16"
    device: str = "cuda:0"
    tensorrt_engine_path: Optional[Path] = None


class HealthCheck(BaseModel):
    status: Literal["healthy", "degraded", "unhealthy"]
    version: str
    uptime_seconds: float
    checks: dict[str, bool]
    gpu_available: bool
    gpu_count: int
    gpu_memory_free_mb: list[float]
    cpu_percent: float
    memory_percent: float
    disk_percent: float
    active_jobs: int
    queued_jobs: int