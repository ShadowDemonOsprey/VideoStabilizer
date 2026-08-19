import pytest
from datetime import datetime
from videostabilizer.core.types import (
    StabilizationRequest,
    StabilizationResponse,
    JobProgress,
    JobResult,
    JobStatus,
    VideoMetadata,
    StabilizationMetrics,
    AlgorithmType,
    VideoCodec,
    VideoFormat,
    ModelConfig,
    HealthCheck,
)


class TestAlgorithmType:
    def test_algorithm_types_exist(self):
        assert AlgorithmType.TRADITIONAL == "traditional"
        assert AlgorithmType.HYBRID == "hybrid"
        assert AlgorithmType.RAFT == "raft"
        assert AlgorithmType.STABLE_NET == "stable_net"
        assert AlgorithmType.DIFRINT == "difrint"


class TestStabilizationRequest:
    def test_default_values(self):
        req = StabilizationRequest(input_url="test.mp4")
        assert req.algorithm == AlgorithmType.HYBRID
        assert req.strength == 0.8
        assert req.output_format == VideoFormat.MP4
        assert req.output_codec == VideoCodec.H264
        assert req.rolling_shutter_correction is True
        assert req.crop_factor == 0.1

    def test_strength_validation(self):
        with pytest.raises(ValueError):
            StabilizationRequest(input_url="test.mp4", strength=1.5)
        with pytest.raises(ValueError):
            StabilizationRequest(input_url="test.mp4", strength=-0.1)

    def test_crop_factor_validation(self):
        with pytest.raises(ValueError):
            StabilizationRequest(input_url="test.mp4", crop_factor=0.6)

    def test_resolution_parsing(self):
        req = StabilizationRequest(input_url="test.mp4", output_resolution="1080p")
        assert req.output_resolution == "1920x1080"
        
        req = StabilizationRequest(input_url="test.mp4", output_resolution="4k")
        assert req.output_resolution == "3840x2160"
        
        req = StabilizationRequest(input_url="test.mp4", output_resolution="1280x720")
        assert req.output_resolution == "1280x720"
        
        with pytest.raises(ValueError):
            StabilizationRequest(input_url="test.mp4", output_resolution="invalid")


class TestVideoMetadata:
    def test_creation(self):
        meta = VideoMetadata(
            width=1920,
            height=1080,
            fps=30.0,
            duration_seconds=10.0,
            total_frames=300,
            codec="h264",
            bitrate=5000000,
            format="mp4",
            file_size_bytes=6250000,
        )
        assert meta.width == 1920
        assert meta.height == 1080


class TestStabilizationMetrics:
    def test_creation(self):
        metrics = StabilizationMetrics(
            motion_smoothness=0.1,
            distortion_score=0.05,
            crop_ratio=0.85,
            processing_fps=25.0,
        )
        assert metrics.motion_smoothness == 0.1
        assert metrics.crop_ratio == 0.85


class TestJobProgress:
    def test_progress_validation(self):
        progress = JobProgress(
            job_id="test-id",
            status=JobStatus.PROCESSING,
            progress_percent=50.0,
            current_stage="stabilizing",
        )
        assert progress.progress_percent == 50.0
        
        with pytest.raises(ValueError):
            JobProgress(
                job_id="test-id",
                status=JobStatus.PROCESSING,
                progress_percent=150.0,
                current_stage="stabilizing",
            )


class TestHealthCheck:
    def test_creation(self):
        health = HealthCheck(
            status="healthy",
            version="0.1.0",
            uptime_seconds=3600,
            checks={"database": True, "redis": True},
            gpu_available=True,
            gpu_count=1,
            gpu_memory_free_mb=[8192.0],
            cpu_percent=25.0,
            memory_percent=45.0,
            disk_percent=30.0,
            active_jobs=2,
            queued_jobs=5,
        )
        assert health.status == "healthy"
        assert health.gpu_count == 1