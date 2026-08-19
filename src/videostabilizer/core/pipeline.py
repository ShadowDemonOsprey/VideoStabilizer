from __future__ import annotations

import asyncio
import time
import uuid
from pathlib import Path
from typing import Optional, Callable, Awaitable
from dataclasses import dataclass, field
from contextlib import asynccontextmanager

import numpy as np
import cv2

from videostabilizer.algorithms import get_algorithm, list_algorithms
from videostabilizer.core.types import (
    StabilizationRequest,
    JobResult,
    JobProgress,
    JobStatus,
    VideoMetadata,
    StabilizationMetrics,
    AlgorithmType,
)
from videostabilizer.utils.video_io import (
    VideoReader,
    VideoWriter,
    probe_video,
    transcode_video,
    estimate_processing_time,
)
from videostabilizer.utils.logging import get_logger

logger = get_logger(__name__)


@dataclass
class ProcessingContext:
    """Context for a single processing job"""
    job_id: uuid.UUID
    request: StabilizationRequest
    input_path: Path
    output_path: Path
    progress_callback: Optional[Callable[[JobProgress], Awaitable[None]]] = None
    start_time: float = field(default_factory=time.time)
    metadata: Optional[VideoMetadata] = None
    algorithm: Optional[AlgorithmType] = None


class VideoStabilizationPipeline:
    """Main video stabilization processing pipeline"""
    
    def __init__(
        self,
        max_concurrent_jobs: int = 4,
        gpu_enabled: bool = True,
        gpu_device_ids: str = "0",
    ):
        self.max_concurrent_jobs = max_concurrent_jobs
        self.gpu_enabled = gpu_enabled
        self.gpu_devices = [int(x) for x in gpu_device_ids.split(",") if x.strip()]
        self._semaphore: Optional[asyncio.Semaphore] = None
        self._active_jobs: dict[uuid.UUID, ProcessingContext] = {}
        
    async def start(self) -> None:
        """Initialize pipeline"""
        self._semaphore = asyncio.Semaphore(self.max_concurrent_jobs)
        logger.info("Pipeline started", max_jobs=self.max_concurrent_jobs, gpu=self.gpu_enabled)

    async def stop(self) -> None:
        """Stop pipeline and cleanup"""
        logger.info("Pipeline stopping, waiting for active jobs")
        # Wait for active jobs to complete (with timeout)
        if self._active_jobs:
            await asyncio.sleep(1)
        logger.info("Pipeline stopped")

    @asynccontextmanager
    async def job_context(self, job_id: uuid.UUID):
        """Context manager for job tracking"""
        try:
            yield
        finally:
            self._active_jobs.pop(job_id, None)

    async def process_video(
        self,
        context: ProcessingContext,
    ) -> JobResult:
        """Process a single video stabilization job"""
        job_id = context.job_id
        request = context.request
        
        async with self.job_context(job_id):
            async with self._semaphore:
                return await self._process_video_impl(context)

    async def _process_video_impl(
        self,
        context: ProcessingContext,
    ) -> JobResult:
        job_id = context.job_id
        request = context.request
        
        logger.info("Starting video processing", job_id=str(job_id), input=context.input_path)
        
        try:
            # Stage 1: Probe input video
            await self._update_progress(context, 5, "probing", "Analyzing video metadata")
            metadata = await probe_video(context.input_path)
            context.metadata = metadata
            
            # Stage 2: Select algorithm
            await self._update_progress(context, 10, "initializing", "Initializing algorithm")
            algorithm = get_algorithm(request.algorithm)
            context.algorithm = request.algorithm
            
            # Estimate duration
            estimated_duration = estimate_processing_time(
                metadata.total_frames,
                metadata.fps,
                request.algorithm.value,
                self.gpu_enabled,
            )
            
            # Stage 3: Read and stabilize
            await self._update_progress(context, 15, "reading", "Reading video frames")
            
            stabilized_frames, output_metadata, metrics = await self._stabilize_video(
                context, algorithm, request
            )
            
            # Stage 4: Write output
            await self._update_progress(context, 85, "writing", "Writing stabilized video")
            await self._write_output(
                context,
                stabilized_frames,
                output_metadata,
                request,
            )
            
            # Stage 5: Transcode if needed
            if request.output_codec.value != "h264" or request.output_format.value != "mp4":
                await self._update_progress(context, 90, "transcoding", "Transcoding to target format")
                await self._transcode_output(context, request)
            
            # Complete
            await self._update_progress(context, 100, "completed", "Processing complete")
            
            processing_time = time.time() - context.start_time
            
            result = JobResult(
                job_id=job_id,
                status=JobStatus.COMPLETED,
                output_url=str(context.output_path),
                output_path=context.output_path,
                processing_time_seconds=processing_time,
                input_metadata=metadata,
                output_metadata=output_metadata,
                algorithm_used=request.algorithm,
                metrics=metrics,
                created_at=asyncio.get_event_loop().time(),
                completed_at=asyncio.get_event_loop().time(),
            )
            
            logger.info("Video processing completed", 
                       job_id=str(job_id), 
                       duration=processing_time,
                       output=context.output_path)
            
            return result
            
        except Exception as e:
            logger.exception("Video processing failed", job_id=str(job_id), error=str(e))
            return JobResult(
                job_id=job_id,
                status=JobStatus.FAILED,
                output_url=None,
                output_path=None,
                processing_time_seconds=time.time() - context.start_time,
                input_metadata=context.metadata or VideoMetadata(
                    width=0, height=0, fps=0, duration_seconds=0,
                    total_frames=0, codec="", bitrate=0, format="",
                    file_size_bytes=0
                ),
                output_metadata=VideoMetadata(
                    width=0, height=0, fps=0, duration_seconds=0,
                    total_frames=0, codec="", bitrate=0, format="",
                    file_size_bytes=0
                ),
                algorithm_used=request.algorithm,
                metrics=StabilizationMetrics(
                    motion_smoothness=0, distortion_score=0, crop_ratio=0, processing_fps=0
                ),
                created_at=asyncio.get_event_loop().time(),
                error_message=str(e),
            )

    async def _stabilize_video(
        self,
        context: ProcessingContext,
        algorithm,
        request: StabilizationRequest,
    ) -> tuple[list[np.ndarray], VideoMetadata, StabilizationMetrics]:
        """Run the stabilization algorithm on video frames"""
        job_id = context.job_id
        input_path = context.input_path
        metadata = context.metadata
        
        # Read frames in batches to manage memory
        batch_size = 30  # Process 30 frames at a time
        all_stabilized = []
        all_transformations = []
        
        with VideoReader(input_path) as reader:
            total_frames = reader.total_frames
            
            # Process in batches
            for batch_start in range(0, total_frames, batch_size):
                batch_end = min(batch_start + batch_size, total_frames)
                batch_frames = []
                
                # Read batch
                reader.seek(batch_start)
                for _ in range(batch_end - batch_start):
                    frame = reader.read_frame()
                    if frame is not None:
                        batch_frames.append(frame)
                
                if not batch_frames:
                    break
                
                # Stabilize batch
                with algorithm as algo:
                    result = algo.process(
                        batch_frames,
                        strength=request.strength,
                        crop_factor=request.crop_factor,
                        rolling_shutter_correction=request.rolling_shutter_correction,
                    )
                
                all_stabilized.extend(result.frames)
                all_transformations.extend(result.transformations)
                
                # Update progress
                progress = 15 + int(70 * batch_end / total_frames)
                await self._update_progress(
                    context, progress, "stabilizing",
                    f"Stabilizing frame {batch_end}/{total_frames}"
                )
        
        # Compute final metrics
        metrics = self._compute_final_metrics(
            all_stabilized, all_transformations, metadata
        )
        
        # Output metadata
        output_metadata = VideoMetadata(
            width=all_stabilized[0].shape[1],
            height=all_stabilized[0].shape[0],
            fps=metadata.fps,
            duration_seconds=metadata.duration_seconds,
            total_frames=len(all_stabilized),
            codec=request.output_codec.value,
            bitrate=metadata.bitrate,
            format=request.output_format.value,
            file_size_bytes=0,  # Will be updated after write
        )
        
        return all_stabilized, output_metadata, metrics

    async def _write_output(
        self,
        context: ProcessingContext,
        frames: list[np.ndarray],
        metadata: VideoMetadata,
        request: StabilizationRequest,
    ) -> None:
        """Write stabilized frames to video file"""
        output_path = context.output_path
        output_path.parent.mkdir(parents=True, exist_ok=True)
        
        # Determine codec
        fourcc_map = {
            "h264": "avc1",
            "h265": "hev1",
            "av1": "av01",
            "vp9": "vp09",
        }
        fourcc = fourcc_map.get(request.output_codec.value, "mp4v")
        
        with VideoWriter(
            output_path,
            metadata.width,
            metadata.height,
            metadata.fps,
            codec=fourcc,
        ) as writer:
            for i, frame in enumerate(frames):
                writer.write_frame(frame)
                
                if i % 100 == 0:
                    await self._update_progress(
                        context, 85 + int(5 * i / len(frames)), "writing",
                        f"Writing frame {i}/{len(frames)}"
                    )

    async def _transcode_output(
        self,
        context: ProcessingContext,
        request: StabilizationRequest,
    ) -> None:
        """Transcode to target format/codec"""
        input_path = context.output_path
        output_path = input_path.with_suffix(f".{request.output_format.value}")
        
        await transcode_video(
            input_path,
            output_path,
            codec=request.output_codec.value,
            preset="medium",
            crf=23,
            hwaccel="nvidia" if self.gpu_enabled else None,
        )
        
        # Replace original with transcoded
        input_path.unlink(missing_ok=True)
        context.output_path = output_path

    def _compute_final_metrics(
        self,
        frames: list[np.ndarray],
        transformations: list[np.ndarray],
        metadata: VideoMetadata,
    ) -> StabilizationMetrics:
        """Compute final quality metrics"""
        # Motion smoothness
        displacements = []
        for i in range(1, len(transformations)):
            t = transformations[i]
            dx, dy = t[0, 2], t[1, 2]
            displacements.append(np.sqrt(dx**2 + dy**2))
        
        motion_smoothness = float(np.std(displacements)) if displacements else 0.0
        
        # Distortion
        distortions = []
        for t in transformations:
            R = t[:2, :2]
            ortho_error = np.abs(R[0, 0]*R[1, 0] + R[0, 1]*R[1, 1])
            scale_x = np.sqrt(R[0, 0]**2 + R[0, 1]**2)
            scale_y = np.sqrt(R[1, 0]**2 + R[1, 1]**2)
            scale_error = np.abs(scale_x - scale_y)
            distortions.append(ortho_error + scale_error)
        
        distortion_score = float(np.mean(distortions)) if distortions else 0.0
        
        # Crop ratio (estimate from first frame)
        orig_area = metadata.width * metadata.height
        crop_area = frames[0].shape[0] * frames[0].shape[1]
        crop_ratio = crop_area / orig_area if orig_area > 0 else 1.0
        
        # Processing FPS
        processing_time = time.time() - context.start_time
        processing_fps = len(frames) / processing_time if processing_time > 0 else 0
        
        return StabilizationMetrics(
            motion_smoothness=min(motion_smoothness / 10.0, 1.0),
            distortion_score=min(distortion_score, 1.0),
            crop_ratio=crop_ratio,
            processing_fps=processing_fps,
        )

    async def _update_progress(
        self,
        context: ProcessingContext,
        percent: float,
        stage: str,
        message: str,
    ) -> None:
        """Update job progress"""
        if context.progress_callback:
            progress = JobProgress(
                job_id=context.job_id,
                status=JobStatus.PROCESSING,
                progress_percent=min(max(percent, 0), 100),
                current_stage=stage,
                frames_processed=0,  # Would track actual frames
                total_frames=context.metadata.total_frames if context.metadata else 0,
                elapsed_seconds=time.time() - context.start_time,
            )
            try:
                await context.progress_callback(progress)
            except Exception as e:
                logger.warning("Progress callback failed", error=str(e))


class PipelineManager:
    """Manages multiple pipelines and job queue"""
    
    def __init__(self):
        self.pipelines: list[VideoStabilizationPipeline] = []
        self._job_queue: asyncio.Queue = asyncio.Queue()
        
    def add_pipeline(self, pipeline: VideoStabilizationPipeline) -> None:
        self.pipelines.append(pipeline)
        
    async def start_all(self) -> None:
        for pipeline in self.pipelines:
            await pipeline.start()
            
    async def stop_all(self) -> None:
        for pipeline in self.pipelines:
            await pipeline.stop()

    async def submit_job(
        self,
        request: StabilizationRequest,
        input_path: Path,
        output_path: Path,
        progress_callback: Optional[Callable[[JobProgress], Awaitable[None]]] = None,
    ) -> uuid.UUID:
        """Submit a job to the pipeline"""
        job_id = uuid.uuid4()
        
        context = ProcessingContext(
            job_id=job_id,
            request=request,
            input_path=input_path,
            output_path=output_path,
            progress_callback=progress_callback,
        )
        
        # Select pipeline (round-robin for now)
        pipeline = self.pipelines[0] if self.pipelines else None
        if not pipeline:
            raise RuntimeError("No pipelines available")
        
        # Submit to queue for processing
        await self._job_queue.put((pipeline, context))
        
        return job_id