from __future__ import annotations

import asyncio
import uuid
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Optional

from fastapi import FastAPI, Depends, HTTPException, status, UploadFile, File, BackgroundTasks
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import StreamingResponse, FileResponse
from fastapi.security import HTTPBearer, HTTPAuthorizationCredentials
from pydantic import BaseModel

from videostabilizer.config.settings import settings
from videostabilizer.core.pipeline import VideoStabilizationPipeline, PipelineManager
from videostabilizer.core.types import (
    StabilizationRequest,
    StabilizationResponse,
    JobProgress,
    JobResult,
    JobStatus,
    AlgorithmType,
    HealthCheck,
)
from videostabilizer.utils.logging import configure_logging, get_logger

logger = get_logger(__name__)

# Global pipeline manager
pipeline_manager = PipelineManager()
security = HTTPBearer(auto_error=False)


@asynccontextmanager
async def lifespan(app: FastAPI):
    # Startup
    configure_logging()
    logger.info("Starting VideoStabilizer API", version=settings.app_version)
    
    # Initialize pipelines
    pipeline = VideoStabilizationPipeline(
        max_concurrent_jobs=settings.max_concurrent_jobs,
        gpu_enabled=settings.gpu_enabled,
        gpu_device_ids=settings.gpu_device_ids,
    )
    pipeline_manager.add_pipeline(pipeline)
    await pipeline_manager.start_all()
    
    # Create storage directory
    settings.storage_local_path.mkdir(parents=True, exist_ok=True)
    settings.models_dir.mkdir(parents=True, exist_ok=True)
    
    yield
    
    # Shutdown
    logger.info("Shutting down VideoStabilizer API")
    await pipeline_manager.stop_all()


app = FastAPI(
    title="Video Stabilization API",
    description="Production-grade video stabilization service",
    version=settings.app_version,
    lifespan=lifespan,
    docs_url="/docs" if settings.debug else None,
    redoc_url="/redoc" if settings.debug else None,
)

# CORS
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"] if settings.debug else ["https://yourdomain.com"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


# Dependency for auth (simplified)
async def get_current_user(
    credentials: Optional[HTTPAuthorizationCredentials] = Depends(security),
) -> Optional[str]:
    if not credentials:
        return None
    # TODO: Validate JWT token
    return "anonymous"


# In-memory job storage (replace with Redis/DB in production)
job_store: dict[uuid.UUID, JobResult] = {}
progress_store: dict[uuid.UUID, JobProgress] = {}


async def progress_callback(job_id: uuid.UUID, progress: JobProgress) -> None:
    """Store progress for WebSocket polling"""
    progress_store[job_id] = progress


@app.post(
    "/api/v1/jobs",
    response_model=StabilizationResponse,
    status_code=status.HTTP_202_ACCEPTED,
    summary="Submit a video stabilization job",
)
async def create_job(
    request: StabilizationRequest,
    background_tasks: BackgroundTasks,
    user: Optional[str] = Depends(get_current_user),
):
    """Submit a video for stabilization"""
    job_id = uuid.uuid4()
    
    # Determine input path (for now, assume local file or URL)
    # In production, download from URL to local storage
    input_path = Path(request.input_url)
    if not input_path.exists():
        raise HTTPException(
            status_code=400,
            detail=f"Input file not found: {request.input_url}"
        )
    
    output_path = settings.storage_local_path / f"{job_id}_stabilized.{request.output_format.value}"
    
    # Create initial job result
    job_result = JobResult(
        job_id=job_id,
        status=JobStatus.QUEUED,
        output_url=None,
        output_path=output_path,
        processing_time_seconds=0,
        input_metadata=None,  # Will be filled during processing
        output_metadata=None,
        algorithm_used=request.algorithm,
        metrics=None,
        created_at=asyncio.get_event_loop().time(),
    )
    job_store[job_id] = job_result
    
    # Submit to pipeline
    async def process_job():
        try:
            job_store[job_id].status = JobStatus.PROCESSING
            result = await pipeline_manager.submit_job(
                request,
                input_path,
                output_path,
                lambda p: progress_callback(job_id, p),
            )
            # Wait for completion (pipeline processes in background)
            # In reality, we'd use a proper task queue
            pass
        except Exception as e:
            logger.exception("Job processing failed", job_id=str(job_id))
            job_store[job_id].status = JobStatus.FAILED
            job_store[job_id].error_message = str(e)
    
    background_tasks.add_task(process_job)
    
    estimated_duration = 60  # TODO: Calculate based on video
    
    return StabilizationResponse(
        job_id=job_id,
        status=JobStatus.QUEUED,
        message="Job queued for processing",
        created_at=job_result.created_at,
        estimated_duration_seconds=estimated_duration,
    )


@app.get(
    "/api/v1/jobs/{job_id}",
    response_model=JobResult,
    summary="Get job status and result",
)
async def get_job(
    job_id: uuid.UUID,
    user: Optional[str] = Depends(get_current_user),
):
    """Get job status and result"""
    if job_id not in job_store:
        raise HTTPException(status_code=404, detail="Job not found")
    return job_store[job_id]


@app.get(
    "/api/v1/jobs/{job_id}/progress",
    response_model=JobProgress,
    summary="Get job progress",
)
async def get_job_progress(
    job_id: uuid.UUID,
    user: Optional[str] = Depends(get_current_user),
):
    """Get real-time job progress"""
    if job_id not in progress_store:
        # Return basic status from job store
        if job_id in job_store:
            job = job_store[job_id]
            return JobProgress(
                job_id=job_id,
                status=job.status,
                progress_percent=100 if job.status == JobStatus.COMPLETED else 0,
                current_stage=job.status.value,
                frames_processed=0,
                total_frames=0,
                elapsed_seconds=0,
            )
        raise HTTPException(status_code=404, detail="Job not found")
    return progress_store[job_id]


@app.websocket("/api/v1/jobs/{job_id}/stream")
async def job_progress_stream(
    websocket,
    job_id: uuid.UUID,
):
    """WebSocket for real-time progress updates"""
    await websocket.accept()
    try:
        while True:
            if job_id in progress_store:
                progress = progress_store[job_id]
                await websocket.send_json(progress.model_dump())
                if progress.status in (JobStatus.COMPLETED, JobStatus.FAILED, JobStatus.CANCELLED):
                    break
            await asyncio.sleep(1)
    except Exception:
        pass
    finally:
        await websocket.close()


@app.delete(
    "/api/v1/jobs/{job_id}",
    summary="Cancel a job",
)
async def cancel_job(
    job_id: uuid.UUID,
    user: Optional[str] = Depends(get_current_user),
):
    """Cancel a pending or processing job"""
    if job_id not in job_store:
        raise HTTPException(status_code=404, detail="Job not found")
    
    job = job_store[job_id]
    if job.status in (JobStatus.COMPLETED, JobStatus.FAILED, JobStatus.CANCELLED):
        raise HTTPException(status_code=400, detail="Job already finished")
    
    job.status = JobStatus.CANCELLED
    return {"message": "Job cancelled", "job_id": str(job_id)}


@app.get(
    "/api/v1/models",
    summary="List available stabilization models",
)
async def list_models(
    user: Optional[str] = Depends(get_current_user),
):
    """List available algorithms and models"""
    algorithms = []
    for algo_type in [AlgorithmType.TRADITIONAL, AlgorithmType.HYBRID, AlgorithmType.RAFT, AlgorithmType.STABLE_NET]:
        algorithms.append({
            "type": algo_type.value,
            "name": algo_type.value.replace("_", " ").title(),
            "description": f"{algo_type.value} stabilization",
        })
    return {"algorithms": algorithms}


@app.get(
    "/api/v1/health",
    response_model=HealthCheck,
    summary="Health check endpoint",
)
async def health_check():
    """System health check"""
    import psutil
    import torch
    
    gpu_available = torch.cuda.is_available()
    gpu_count = torch.cuda.device_count() if gpu_available else 0
    gpu_memory = []
    if gpu_available:
        for i in range(gpu_count):
            gpu_memory.append(torch.cuda.get_device_properties(i).total_memory / 1024**2)
    
    return HealthCheck(
        status="healthy",
        version=settings.app_version,
        uptime_seconds=0,  # TODO: Track uptime
        checks={
            "database": True,  # TODO: Check DB
            "redis": True,     # TODO: Check Redis
            "storage": settings.storage_local_path.exists(),
            "gpu": gpu_available,
        },
        gpu_available=gpu_available,
        gpu_count=gpu_count,
        gpu_memory_free_mb=gpu_memory,
        cpu_percent=psutil.cpu_percent(),
        memory_percent=psutil.virtual_memory().percent,
        disk_percent=psutil.disk_usage("/").percent,
        active_jobs=sum(1 for j in job_store.values() if j.status == JobStatus.PROCESSING),
        queued_jobs=sum(1 for j in job_store.values() if j.status == JobStatus.QUEUED),
    )


@app.get("/api/v1/metrics")
async def metrics():
    """Prometheus metrics endpoint"""
    from prometheus_client import generate_latest, CONTENT_TYPE_LATEST
    return StreamingResponse(
        iter([generate_latest()]),
        media_type=CONTENT_TYPE_LATEST,
    )


if __name__ == "__main__":
    import uvicorn
    uvicorn.run(
        "videostabilizer.api.main:app",
        host=settings.api_host,
        port=settings.api_port,
        workers=settings.api_workers if not settings.debug else 1,
        reload=settings.debug,
    )