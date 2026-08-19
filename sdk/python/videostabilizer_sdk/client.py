"""
Video Stabilizer Python SDK Client
"""

import asyncio
import uuid
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from typing import Optional, List, AsyncGenerator, Callable, Awaitable
from enum import Enum

import httpx
import websockets
import json


class AlgorithmType(str, Enum):
    TRADITIONAL = "traditional"
    DIFRINT = "difrint"
    STABLE_NET = "stable_net"
    RAFT = "raft"
    HYBRID = "hybrid"


class VideoFormat(str, Enum):
    MP4 = "mp4"
    WEBM = "webm"
    MOV = "mov"
    MKV = "mkv"


class VideoCodec(str, Enum):
    H264 = "h264"
    H265 = "h265"
    AV1 = "av1"
    VP9 = "vp9"


class JobStatus(str, Enum):
    PENDING = "pending"
    QUEUED = "queued"
    PROCESSING = "processing"
    COMPLETED = "completed"
    FAILED = "failed"
    CANCELLED = "cancelled"


@dataclass
class StabilizationRequest:
    input_url: str
    algorithm: AlgorithmType = AlgorithmType.HYBRID
    strength: float = 0.8
    output_format: VideoFormat = VideoFormat.MP4
    output_codec: VideoCodec = VideoCodec.H264
    output_resolution: Optional[str] = None
    rolling_shutter_correction: bool = True
    crop_factor: float = 0.1
    callback_url: Optional[str] = None
    priority: int = 0


@dataclass
class StabilizationResponse:
    job_id: str
    status: JobStatus
    message: str
    created_at: datetime
    estimated_duration_seconds: Optional[int] = None


@dataclass
class JobProgress:
    job_id: str
    status: JobStatus
    progress_percent: float
    current_stage: str
    frames_processed: int = 0
    total_frames: int = 0
    elapsed_seconds: float = 0.0
    estimated_remaining_seconds: Optional[float] = None
    error_message: Optional[str] = None


@dataclass
class VideoMetadata:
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


@dataclass
class StabilizationMetrics:
    motion_smoothness: float
    distortion_score: float
    crop_ratio: float
    psnr: Optional[float] = None
    ssim: Optional[float] = None
    processing_fps: float = 0.0
    gpu_memory_used_mb: Optional[float] = None
    cpu_percent: Optional[float] = None


@dataclass
class JobResult:
    job_id: str
    status: JobStatus
    output_url: Optional[str] = None
    processing_time_seconds: float = 0.0
    input_metadata: Optional[VideoMetadata] = None
    output_metadata: Optional[VideoMetadata] = None
    algorithm_used: AlgorithmType = AlgorithmType.HYBRID
    metrics: Optional[StabilizationMetrics] = None
    created_at: datetime = None
    completed_at: Optional[datetime] = None
    error_message: Optional[str] = None


class VideoStabilizerError(Exception):
    """Base exception for SDK errors"""
    pass


class AuthenticationError(VideoStabilizerError):
    """Authentication failed"""
    pass


class QuotaExceededError(VideoStabilizerError):
    """Quota exceeded"""
    def __init__(self, resource: str, limit: int, used: int):
        self.resource = resource
        self.limit = limit
        self.used = used
        super().__init__(f"Quota exceeded for {resource}: {used}/{limit}")


class JobNotFoundError(VideoStabilizerError):
    """Job not found"""
    pass


class ValidationError(VideoStabilizerError):
    """Validation error"""
    pass


class VideoStabilizerClient:
    """Async client for Video Stabilization API"""
    
    def __init__(
        self,
        base_url: str = "http://localhost:8000",
        api_key: Optional[str] = None,
        timeout: float = 300.0,
        max_retries: int = 3,
    ):
        self.base_url = base_url.rstrip("/")
        self.api_key = api_key
        self.timeout = timeout
        self.max_retries = max_retries
        self._client: Optional[httpx.AsyncClient] = None
    
    async def __aenter__(self):
        self._client = httpx.AsyncClient(
            base_url=self.base_url,
            timeout=httpx.Timeout(self.timeout),
            headers=self._get_headers(),
        )
        return self
    
    async def __aexit__(self, *args):
        if self._client:
            await self._client.aclose()
    
    def _get_headers(self) -> dict:
        headers = {"Content-Type": "application/json"}
        if self.api_key:
            headers["Authorization"] = f"Bearer {self.api_key}"
        return headers
    
    async def _request(self, method: str, path: str, **kwargs) -> httpx.Response:
        if not self._client:
            self._client = httpx.AsyncClient(
                base_url=self.base_url,
                timeout=httpx.Timeout(self.timeout),
                headers=self._get_headers(),
            )
        
        for attempt in range(self.max_retries):
            try:
                response = await self._client.request(method, path, **kwargs)
                response.raise_for_status()
                return response
            except httpx.HTTPStatusError as e:
                if e.response.status_code == 401:
                    raise AuthenticationError("Invalid API key")
                elif e.response.status_code == 402:
                    raise QuotaExceededError("api_calls", 0, 0)
                elif e.response.status_code == 404:
                    raise JobNotFoundError("Job not found")
                elif e.response.status_code == 422:
                    raise ValidationError(str(e.response.json()))
                if attempt == self.max_retries - 1:
                    raise
                await asyncio.sleep(2 ** attempt)
            except httpx.RequestError as e:
                if attempt == self.max_retries - 1:
                    raise
                await asyncio.sleep(2 ** attempt)
        
        raise VideoStabilizerError("Max retries exceeded")
    
    # Job Management
    
    async def create_job(self, request: StabilizationRequest) -> StabilizationResponse:
        """Submit a new stabilization job"""
        response = await self._request(
            "POST",
            "/api/v1/jobs",
            json=request.__dict__,
        )
        data = response.json()
        return StabilizationResponse(
            job_id=data["job_id"],
            status=JobStatus(data["status"]),
            message=data["message"],
            created_at=datetime.fromisoformat(data["created_at"]),
            estimated_duration_seconds=data.get("estimated_duration_seconds"),
        )
    
    async def get_job(self, job_id: str) -> JobResult:
        """Get job status and result"""
        response = await self._request("GET", f"/api/v1/jobs/{job_id}")
        return self._parse_job_result(response.json())
    
    async def get_job_progress(self, job_id: str) -> JobProgress:
        """Get job progress"""
        response = await self._request("GET", f"/api/v1/jobs/{job_id}/progress")
        data = response.json()
        return JobProgress(
            job_id=data["job_id"],
            status=JobStatus(data["status"]),
            progress_percent=data["progress_percent"],
            current_stage=data["current_stage"],
            frames_processed=data["frames_processed"],
            total_frames=data["total_frames"],
            elapsed_seconds=data["elapsed_seconds"],
            estimated_remaining_seconds=data.get("estimated_remaining_seconds"),
            error_message=data.get("error_message"),
        )
    
    async def cancel_job(self, job_id: str) -> bool:
        """Cancel a job"""
        response = await self._request("DELETE", f"/api/v1/jobs/{job_id}")
        return response.status_code == 200
    
    async def list_jobs(
        self,
        status: Optional[JobStatus] = None,
        limit: int = 50,
        offset: int = 0,
    ) -> List[JobResult]:
        """List jobs"""
        params = {"limit": limit, "offset": offset}
        if status:
            params["status"] = status.value
        
        response = await self._request("GET", "/api/v1/jobs", params=params)
        return [self._parse_job_result(j) for j in response.json()]
    
    # WebSocket Progress
    
    async def stream_progress(
        self,
        job_id: str,
        callback: Callable[[JobProgress], Awaitable[None]],
    ) -> None:
        """Stream real-time progress via WebSocket"""
        url = f"{self.base_url.replace('http', 'ws')}/api/v1/jobs/{job_id}/stream"
        
        async with websockets.connect(url) as websocket:
            async for message in websocket:
                data = json.loads(message)
                progress = JobProgress(
                    job_id=data["job_id"],
                    status=JobStatus(data["status"]),
                    progress_percent=data["progress_percent"],
                    current_stage=data["current_stage"],
                    frames_processed=data["frames_processed"],
                    total_frames=data["total_frames"],
                    elapsed_seconds=data["elapsed_seconds"],
                    estimated_remaining_seconds=data.get("estimated_remaining_seconds"),
                    error_message=data.get("error_message"),
                )
                await callback(progress)
                
                if progress.status in (JobStatus.COMPLETED, JobStatus.FAILED, JobStatus.CANCELLED):
                    break
    
    async def wait_for_completion(
        self,
        job_id: str,
        poll_interval: float = 2.0,
        timeout: Optional[float] = None,
    ) -> JobResult:
        """Wait for job to complete (polling)"""
        start_time = asyncio.get_event_loop().time()
        
        while True:
            job = await self.get_job(job_id)
            
            if job.status in (JobStatus.COMPLETED, JobStatus.FAILED, JobStatus.CANCELLED):
                return job
            
            if timeout and (asyncio.get_event_loop().time() - start_time) > timeout:
                raise TimeoutError(f"Job {job_id} did not complete within {timeout}s")
            
            await asyncio.sleep(poll_interval)
    
    # Convenience Methods
    
    async def stabilize_and_wait(
        self,
        request: StabilizationRequest,
        poll_interval: float = 2.0,
        timeout: Optional[float] = None,
    ) -> JobResult:
        """Submit job and wait for completion"""
        response = await self.create_job(request)
        return await self.wait_for_completion(
            response.job_id,
            poll_interval=poll_interval,
            timeout=timeout,
        )
    
    async def stabilize_file(
        self,
        file_path: Path,
        algorithm: AlgorithmType = AlgorithmType.HYBRID,
        strength: float = 0.8,
        output_format: VideoFormat = VideoFormat.MP4,
        **kwargs,
    ) -> JobResult:
        """Stabilize a local file (uploads first)"""
        # Upload file first (implementation depends on storage backend)
        # For now, assume file is accessible via URL
        request = StabilizationRequest(
            input_url=str(file_path),
            algorithm=algorithm,
            strength=strength,
            output_format=output_format,
            **kwargs,
        )
        return await self.stabilize_and_wait(request)
    
    # Models & System
    
    async def list_algorithms(self) -> List[dict]:
        """List available algorithms"""
        response = await self._request("GET", "/api/v1/models")
        return response.json().get("algorithms", [])
    
    async def health_check(self) -> dict:
        """Check API health"""
        response = await self._request("GET", "/api/v1/health")
        return response.json()
    
    def _parse_job_result(self, data: dict) -> JobResult:
        """Parse job result from API response"""
        return JobResult(
            job_id=data["job_id"],
            status=JobStatus(data["status"]),
            output_url=data.get("output_url"),
            processing_time_seconds=data["processing_time_seconds"],
            input_metadata=self._parse_metadata(data.get("input_metadata")),
            output_metadata=self._parse_metadata(data.get("output_metadata")),
            algorithm_used=AlgorithmType(data["algorithm_used"]),
            metrics=StabilizationMetrics(**data["metrics"]) if data.get("metrics") else None,
            created_at=datetime.fromtimestamp(data["created_at"]),
            completed_at=datetime.fromtimestamp(data["completed_at"]) if data.get("completed_at") else None,
            error_message=data.get("error_message"),
        )
    
    def _parse_metadata(self, data: Optional[dict]) -> Optional[VideoMetadata]:
        if not data:
            return None
        return VideoMetadata(**data)


# Sync wrapper for convenience
class SyncVideoStabilizerClient:
    """Synchronous wrapper for the async client"""
    
    def __init__(self, *args, **kwargs):
        self._async_client = VideoStabilizerClient(*args, **kwargs)
        self._loop = None
    
    def _get_loop(self):
        try:
            return asyncio.get_running_loop()
        except RuntimeError:
            if self._loop is None:
                self._loop = asyncio.new_event_loop()
            return self._loop
    
    def _run(self, coro):
        loop = self._get_loop()
        if loop.is_running():
            # Can't run in running loop, create task
            import concurrent.futures
            with concurrent.futures.ThreadPoolExecutor() as executor:
                future = executor.submit(asyncio.run, coro)
                return future.result()
        else:
            return loop.run_until_complete(coro)
    
    def create_job(self, request: StabilizationRequest) -> StabilizationResponse:
        return self._run(self._async_client.create_job(request))
    
    def get_job(self, job_id: str) -> JobResult:
        return self._run(self._async_client.get_job(job_id))
    
    def get_job_progress(self, job_id: str) -> JobProgress:
        return self._run(self._async_client.get_job_progress(job_id))
    
    def cancel_job(self, job_id: str) -> bool:
        return self._run(self._async_client.cancel_job(job_id))
    
    def list_jobs(self, **kwargs) -> List[JobResult]:
        return self._run(self._async_client.list_jobs(**kwargs))
    
    def stabilize_and_wait(self, request: StabilizationRequest, **kwargs) -> JobResult:
        return self._run(self._async_client.stabilize_and_wait(request, **kwargs))
    
    def stabilize_file(self, file_path: Path, **kwargs) -> JobResult:
        return self._run(self._async_client.stabilize_file(file_path, **kwargs))
    
    def list_algorithms(self) -> List[dict]:
        return self._run(self._async_client.list_algorithms())
    
    def health_check(self) -> dict:
        return self._run(self._async_client.health_check())
    
    def __enter__(self):
        return self
    
    def __exit__(self, *args):
        if self._loop and not self._loop.is_closed():
            self._loop.close()