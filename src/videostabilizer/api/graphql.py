from __future__ import annotations

import strawberry
from strawberry.fastapi import GraphQLRouter
from typing import Optional, List, AsyncGenerator
import asyncio
from datetime import datetime
import uuid

from videostabilizer.core.types import (
    StabilizationRequest,
    StabilizationResponse,
    JobResult,
    JobProgress,
    JobStatus,
    AlgorithmType,
    VideoFormat,
    VideoCodec,
    VideoMetadata,
    StabilizationMetrics,
)
from videostabilizer.enterprise.multitenancy import tenant_manager, Tenant, TenantTier
from videostabilizer.api.main import job_store, progress_store, pipeline_manager


# GraphQL Types
@strawberry.type
class GQLVideoMetadata:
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


@strawberry.type
class GQLStabilizationMetrics:
    motion_smoothness: float
    distortion_score: float
    crop_ratio: float
    psnr: Optional[float] = None
    ssim: Optional[float] = None
    processing_fps: float
    gpu_memory_used_mb: Optional[float] = None
    cpu_percent: Optional[float] = None


@strawberry.enum
class GQLJobStatus(JobStatus):
    PENDING = "pending"
    QUEUED = "queued"
    PROCESSING = "processing"
    COMPLETED = "completed"
    FAILED = "failed"
    CANCELLED = "cancelled"


@strawberry.enum
class GQLAlgorithmType(AlgorithmType):
    TRADITIONAL = "traditional"
    DIFRINT = "difrint"
    STABLE_NET = "stable_net"
    RAFT = "raft"
    HYBRID = "hybrid"


@strawberry.enum
class GQLVideoFormat(VideoFormat):
    MP4 = "mp4"
    WEBM = "webm"
    MOV = "mov"
    MKV = "mkv"


@strawberry.enum
class GQLVideoCodec(VideoCodec):
    H264 = "h264"
    H265 = "h265"
    AV1 = "av1"
    VP9 = "vp9"


@strawberry.input
class GQLStabilizationRequestInput:
    input_url: str
    algorithm: GQLAlgorithmType = GQLAlgorithmType.HYBRID
    strength: float = 0.8
    output_format: GQLVideoFormat = GQLVideoFormat.MP4
    output_codec: GQLVideoCodec = GQLVideoCodec.H264
    output_resolution: Optional[str] = None
    rolling_shutter_correction: bool = True
    crop_factor: float = 0.1
    callback_url: Optional[str] = None
    priority: int = 0


@strawberry.type
class GQLStabilizationResponse:
    job_id: str
    status: GQLJobStatus
    message: str
    created_at: datetime
    estimated_duration_seconds: Optional[int] = None


@strawberry.type
class GQLJobProgress:
    job_id: str
    status: GQLJobStatus
    progress_percent: float
    current_stage: str
    frames_processed: int = 0
    total_frames: int = 0
    elapsed_seconds: float = 0.0
    estimated_remaining_seconds: Optional[float] = None
    error_message: Optional[str] = None


@strawberry.type
class GQLJobResult:
    job_id: str
    status: GQLJobStatus
    output_url: Optional[str] = None
    processing_time_seconds: float
    input_metadata: Optional[GQLVideoMetadata] = None
    output_metadata: Optional[GQLVideoMetadata] = None
    algorithm_used: GQLAlgorithmType
    metrics: Optional[GQLStabilizationMetrics] = None
    created_at: datetime
    completed_at: Optional[datetime] = None
    error_message: Optional[str] = None


@strawberry.type
class GQLTenant:
    id: str
    name: str
    tier: str
    is_active: bool
    created_at: datetime
    gpu_seconds_used: int
    storage_used_gb: float
    api_calls_today: int
    active_jobs: int


@strawberry.type
class GQLUsageStats:
    period_start: datetime
    period_end: datetime
    gpu_seconds: int
    storage_gb_hours: float
    api_calls: int
    jobs_completed: int
    jobs_failed: int
    total_processing_time: float


# Queries
@strawberry.type
class Query:
    @strawberry.field
    async def job(self, job_id: str) -> Optional[GQLJobResult]:
        """Get job by ID"""
        job_uuid = uuid.UUID(job_id)
        if job_uuid not in job_store:
            return None
        
        job = job_store[job_uuid]
        return self._convert_job_result(job)
    
    @strawberry.field
    async def jobs(
        self,
        status: Optional[GQLJobStatus] = None,
        limit: int = 50,
        offset: int = 0,
    ) -> List[GQLJobResult]:
        """List jobs with optional filtering"""
        jobs = list(job_store.values())
        
        if status:
            jobs = [j for j in jobs if j.status == status]
        
        jobs.sort(key=lambda j: j.created_at, reverse=True)
        jobs = jobs[offset:offset + limit]
        
        return [self._convert_job_result(j) for j in jobs]
    
    @strawberry.field
    async def job_progress(self, job_id: str) -> Optional[GQLJobProgress]:
        """Get real-time job progress"""
        job_uuid = uuid.UUID(job_id)
        if job_uuid in progress_store:
            progress = progress_store[job_uuid]
            return GQLJobProgress(
                job_id=str(progress.job_id),
                status=GQLJobStatus(progress.status.value),
                progress_percent=progress.progress_percent,
                current_stage=progress.current_stage,
                frames_processed=progress.frames_processed,
                total_frames=progress.total_frames,
                elapsed_seconds=progress.elapsed_seconds,
                estimated_remaining_seconds=progress.estimated_remaining_seconds,
                error_message=progress.error_message,
            )
        return None
    
    @strawberry.field
    async def tenant(self, tenant_id: str) -> Optional[GQLTenant]:
        """Get tenant info"""
        tenant = tenant_manager.get_tenant(tenant_id)
        if not tenant:
            return None
        
        return GQLTenant(
            id=tenant.id,
            name=tenant.name,
            tier=tenant.tier.value,
            is_active=tenant.is_active,
            created_at=tenant.created_at,
            gpu_seconds_used=tenant.gpu_seconds_used,
            storage_used_gb=tenant.storage_used_gb,
            api_calls_today=tenant.api_calls_today,
            active_jobs=tenant.active_jobs,
        )
    
    @strawberry.field
    async def usage_stats(
        self,
        tenant_id: str,
        days: int = 30,
    ) -> List[GQLUsageStats]:
        """Get usage statistics for tenant"""
        usage_list = tenant_manager.get_usage_report(tenant_id, days)
        return [
            GQLUsageStats(
                period_start=u.period_start,
                period_end=u.period_end,
                gpu_seconds=u.gpu_seconds,
                storage_gb_hours=u.storage_gb_hours,
                api_calls=u.api_calls,
                jobs_completed=u.jobs_completed,
                jobs_failed=u.jobs_failed,
                total_processing_time=u.total_processing_time,
            )
            for u in usage_list
        ]
    
    @strawberry.field
    async def algorithms(self) -> List[str]:
        """List available algorithms"""
        return [a.value for a in AlgorithmType]
    
    @strawberry.field
    async def health(self) -> dict:
        """System health check"""
        import psutil
        import torch
        
        gpu_available = torch.cuda.is_available()
        gpu_count = torch.cuda.device_count() if gpu_available else 0
        
        return {
            "status": "healthy",
            "version": "0.1.0",
            "gpu_available": gpu_available,
            "gpu_count": gpu_count,
            "cpu_percent": psutil.cpu_percent(),
            "memory_percent": psutil.virtual_memory().percent,
            "active_jobs": sum(1 for j in job_store.values() if j.status == JobStatus.PROCESSING),
        }
    
    def _convert_job_result(self, job: JobResult) -> GQLJobResult:
        return GQLJobResult(
            job_id=str(job.job_id),
            status=GQLJobStatus(job.status.value),
            output_url=job.output_url,
            processing_time_seconds=job.processing_time_seconds,
            input_metadata=self._convert_metadata(job.input_metadata) if job.input_metadata else None,
            output_metadata=self._convert_metadata(job.output_metadata) if job.output_metadata else None,
            algorithm_used=GQLAlgorithmType(job.algorithm_used.value),
            metrics=GQLStabilizationMetrics(
                motion_smoothness=job.metrics.motion_smoothness,
                distortion_score=job.metrics.distortion_score,
                crop_ratio=job.metrics.crop_ratio,
                psnr=job.metrics.psnr,
                ssim=job.metrics.ssim,
                processing_fps=job.metrics.processing_fps,
                gpu_memory_used_mb=job.metrics.gpu_memory_used_mb,
                cpu_percent=job.metrics.cpu_percent,
            ) if job.metrics else None,
            created_at=datetime.fromtimestamp(job.created_at),
            completed_at=datetime.fromtimestamp(job.completed_at) if job.completed_at else None,
            error_message=job.error_message,
        )
    
    def _convert_metadata(self, meta: VideoMetadata) -> GQLVideoMetadata:
        return GQLVideoMetadata(
            width=meta.width,
            height=meta.height,
            fps=meta.fps,
            duration_seconds=meta.duration_seconds,
            total_frames=meta.total_frames,
            codec=meta.codec,
            bitrate=meta.bitrate,
            format=meta.format,
            file_size_bytes=meta.file_size_bytes,
            has_audio=meta.has_audio,
            audio_codec=meta.audio_codec,
            audio_bitrate=meta.audio_bitrate,
            rotation=meta.rotation,
        )


# Mutations
@strawberry.type
class Mutation:
    @strawberry.mutation
    async def create_job(self, input: GQLStabilizationRequestInput) -> GQLStabilizationResponse:
        """Submit a new stabilization job"""
        # Convert to internal request
        request = StabilizationRequest(
            input_url=input.input_url,
            algorithm=AlgorithmType(input.algorithm.value),
            strength=input.strength,
            output_format=VideoFormat(input.output_format.value),
            output_codec=VideoCodec(input.output_codec.value),
            output_resolution=input.output_resolution,
            rolling_shutter_correction=input.rolling_shutter_correction,
            crop_factor=input.crop_factor,
            callback_url=input.callback_url,
            priority=input.priority,
        )
        
        job_id = uuid.uuid4()
        
        # Create initial job result
        from videostabilizer.core.types import JobResult, VideoMetadata
        job_result = JobResult(
            job_id=job_id,
            status=JobStatus.QUEUED,
            output_url=None,
            output_path=None,
            processing_time_seconds=0,
            input_metadata=VideoMetadata(
                width=0, height=0, fps=0, duration_seconds=0,
                total_frames=0, codec="", bitrate=0, format="",
                file_size_bytes=0,
            ),
            output_metadata=VideoMetadata(
                width=0, height=0, fps=0, duration_seconds=0,
                total_frames=0, codec="", bitrate=0, format="",
                file_size_bytes=0,
            ),
            algorithm_used=request.algorithm,
            metrics=StabilizationMetrics(
                motion_smoothness=0, distortion_score=0, crop_ratio=0, processing_fps=0
            ),
            created_at=asyncio.get_event_loop().time(),
        )
        job_store[job_id] = job_result
        
        # Submit to pipeline (background)
        # In real implementation, this would be async
        asyncio.create_task(self._process_job_async(job_id, request))
        
        return GQLStabilizationResponse(
            job_id=str(job_id),
            status=GQLJobStatus.QUEUED,
            message="Job queued for processing",
            created_at=datetime.now(),
            estimated_duration_seconds=60,
        )
    
    @strawberry.mutation
    async def cancel_job(self, job_id: str) -> bool:
        """Cancel a job"""
        job_uuid = uuid.UUID(job_id)
        if job_uuid not in job_store:
            return False
        
        job = job_store[job_uuid]
        if job.status in (JobStatus.COMPLETED, JobStatus.FAILED, JobStatus.CANCELLED):
            return False
        
        job.status = JobStatus.CANCELLED
        return True
    
    @strawberry.mutation
    async def create_tenant(
        self,
        name: str,
        owner_id: str,
        tier: str = "free",
    ) -> GQLTenant:
        """Create a new tenant (admin only)"""
        tenant = tenant_manager.create_tenant(
            name=name,
            owner_id=owner_id,
            tier=TenantTier(tier),
        )
        return GQLTenant(
            id=tenant.id,
            name=tenant.name,
            tier=tenant.tier.value,
            is_active=tenant.is_active,
            created_at=tenant.created_at,
            gpu_seconds_used=tenant.gpu_seconds_used,
            storage_used_gb=tenant.storage_used_gb,
            api_calls_today=tenant.api_calls_today,
            active_jobs=tenant.active_jobs,
        )
    
    @strawberry.mutation
    async def upgrade_tenant(self, tenant_id: str, tier: str) -> Optional[GQLTenant]:
        """Upgrade tenant tier"""
        tenant = tenant_manager.upgrade_tenant(tenant_id, TenantTier(tier))
        if not tenant:
            return None
        
        return GQLTenant(
            id=tenant.id,
            name=tenant.name,
            tier=tenant.tier.value,
            is_active=tenant.is_active,
            created_at=tenant.created_at,
            gpu_seconds_used=tenant.gpu_seconds_used,
            storage_used_gb=tenant.storage_used_gb,
            api_calls_today=tenant.api_calls_today,
            active_jobs=tenant.active_jobs,
        )
    
    async def _process_job_async(self, job_id: uuid.UUID, request: StabilizationRequest):
        """Background job processing"""
        try:
            job_store[job_id].status = JobStatus.PROCESSING
            
            # Process through pipeline
            # This is simplified - real implementation would use the pipeline manager
            await asyncio.sleep(1)  # Simulate processing
            
            job_store[job_id].status = JobStatus.COMPLETED
        except Exception as e:
            job_store[job_id].status = JobStatus.FAILED
            job_store[job_id].error_message = str(e)


# Subscriptions
@strawberry.type
class Subscription:
    @strawberry.subscription
    async def job_progress(self, job_id: str) -> AsyncGenerator[GQLJobProgress, None]:
        """Subscribe to real-time job progress"""
        job_uuid = uuid.UUID(job_id)
        
        while True:
            if job_uuid in progress_store:
                progress = progress_store[job_uuid]
                yield GQLJobProgress(
                    job_id=str(progress.job_id),
                    status=GQLJobStatus(progress.status.value),
                    progress_percent=progress.progress_percent,
                    current_stage=progress.current_stage,
                    frames_processed=progress.frames_processed,
                    total_frames=progress.total_frames,
                    elapsed_seconds=progress.elapsed_seconds,
                    estimated_remaining_seconds=progress.estimated_remaining_seconds,
                    error_message=progress.error_message,
                )
                
                if progress.status in (JobStatus.COMPLETED, JobStatus.FAILED, JobStatus.CANCELLED):
                    break
            
            await asyncio.sleep(1)


# Schema
schema = strawberry.Schema(query=Query, mutation=Mutation, subscription=Subscription)

# GraphQL Router
graphql_app = GraphQLRouter(schema, path="/graphql")