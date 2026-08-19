import pytest
import asyncio
import numpy as np
from unittest.mock import Mock, AsyncMock, patch, MagicMock
from pathlib import Path
import uuid

from videostabilizer.core.pipeline import VideoStabilizationPipeline, ProcessingContext
from videostabilizer.core.types import (
    StabilizationRequest,
    JobResult,
    JobProgress,
    JobStatus,
    VideoMetadata,
    StabilizationMetrics,
    AlgorithmType,
    VideoFormat,
    VideoCodec,
)


class TestVideoStabilizationPipeline:
    @pytest.fixture
    def pipeline(self):
        return VideoStabilizationPipeline(
            max_concurrent_jobs=2,
            gpu_enabled=False,
        )

    @pytest.fixture
    def sample_request(self):
        return StabilizationRequest(
            input_url="test.mp4",
            algorithm=AlgorithmType.TRADITIONAL,
            strength=0.8,
            output_format=VideoFormat.MP4,
            output_codec=VideoCodec.H264,
        )

    @pytest.fixture
    def sample_context(self, sample_request):
        return ProcessingContext(
            job_id=uuid.uuid4(),
            request=sample_request,
            input_path=Path("test.mp4"),
            output_path=Path("output.mp4"),
        )

    @pytest.mark.asyncio
    async def test_pipeline_start_stop(self, pipeline):
        await pipeline.start()
        assert pipeline._semaphore is not None
        assert pipeline._semaphore._value == 2
        await pipeline.stop()

    @pytest.mark.asyncio
    async def test_semaphore_limits_concurrency(self, pipeline):
        await pipeline.start()
        
        # Acquire all semaphore slots
        await pipeline._semaphore.acquire()
        await pipeline._semaphore.acquire()
        
        # Third acquire should block (we can't easily test this without timeout)
        # Just verify semaphore value
        assert pipeline._semaphore._value == 0
        
        pipeline._semaphore.release()
        pipeline._semaphore.release()
        await pipeline.stop()

    @pytest.mark.asyncio
    async def test_estimate_processing_time(self):
        from videostabilizer.utils.video_io import estimate_processing_time
        
        # Traditional on CPU
        time_est = estimate_processing_time(300, 30, "traditional", gpu_enabled=False)
        assert time_est > 0
        
        # Traditional on GPU
        time_est_gpu = estimate_processing_time(300, 30, "traditional", gpu_enabled=True)
        assert time_est_gpu < time_est  # GPU should be faster
        
        # DL algorithms
        time_dl = estimate_processing_time(300, 30, "difrint", gpu_enabled=True)
        assert time_dl > time_est_gpu  # DL is slower


class TestJobProgress:
    def test_progress_creation(self):
        progress = JobProgress(
            job_id=uuid.uuid4(),
            status=JobStatus.PROCESSING,
            progress_percent=50.0,
            current_stage="stabilizing",
            frames_processed=150,
            total_frames=300,
            elapsed_seconds=30.0,
        )
        assert progress.progress_percent == 50.0
        assert progress.frames_processed == 150


class TestJobResult:
    def test_result_creation(self):
        result = JobResult(
            job_id=uuid.uuid4(),
            status=JobStatus.COMPLETED,
            output_url="s3://bucket/output.mp4",
            output_path=Path("output.mp4"),
            processing_time_seconds=45.0,
            input_metadata=VideoMetadata(
                width=1920, height=1080, fps=30, duration_seconds=10,
                total_frames=300, codec="h264", bitrate=5000000,
                format="mp4", file_size_bytes=6250000,
            ),
            output_metadata=VideoMetadata(
                width=1920, height=1080, fps=30, duration_seconds=10,
                total_frames=300, codec="h264", bitrate=5000000,
                format="mp4", file_size_bytes=6000000,
            ),
            algorithm_used=AlgorithmType.TRADITIONAL,
            metrics=StabilizationMetrics(
                motion_smoothness=0.1, distortion_score=0.05,
                crop_ratio=0.85, processing_fps=25.0,
            ),
            created_at=1000.0,
            completed_at=1045.0,
        )
        assert result.status == JobStatus.COMPLETED
        assert result.processing_time_seconds == 45.0


class TestProcessingContext:
    def test_context_creation(self, sample_request):
        job_id = uuid.uuid4()
        context = ProcessingContext(
            job_id=job_id,
            request=sample_request,
            input_path=Path("input.mp4"),
            output_path=Path("output.mp4"),
        )
        assert context.job_id == job_id
        assert context.request == sample_request
        assert context.start_time > 0