from __future__ import annotations

import asyncio
import os
import shutil
from dataclasses import dataclass, field
from datetime import datetime
from pathlib import Path
from typing import Optional, Callable, Awaitable, List, Dict, Any
from enum import Enum
from watchdog.observers import Observer
from watchdog.events import FileSystemEventHandler, FileCreatedEvent

from videostabilizer.core.pipeline import VideoStabilizationPipeline, ProcessingContext
from videostabilizer.core.types import (
    StabilizationRequest,
    JobResult,
    JobStatus,
    AlgorithmType,
    VideoFormat,
    VideoCodec,
)
from videostabilizer.integrations.storage import StorageManager, create_storage_manager
from videostabilizer.utils.logging import get_logger

logger = get_logger(__name__)


class BatchStatus(str, Enum):
    PENDING = "pending"
    RUNNING = "running"
    COMPLETED = "completed"
    FAILED = "failed"
    CANCELLED = "cancelled"


@dataclass
class BatchJob:
    id: str
    input_path: Path
    output_path: Path
    request: StabilizationRequest
    status: BatchStatus = BatchStatus.PENDING
    result: Optional[JobResult] = None
    error: Optional[str] = None
    created_at: datetime = field(default_factory=datetime.now)
    started_at: Optional[datetime] = None
    completed_at: Optional[datetime] = None


@dataclass
class BatchConfig:
    input_directory: Path
    output_directory: Path
    file_patterns: List[str] = field(default_factory=lambda: ["*.mp4", "*.mov", "*.avi", "*.mkv"])
    recursive: bool = True
    max_concurrent: int = 4
    request_template: Optional[StabilizationRequest] = None
    delete_after_success: bool = False
    move_failed_to: Optional[Path] = None
    overwrite_existing: bool = False


class VideoFileHandler(FileSystemEventHandler):
    """Watchdog handler for new video files"""
    
    def __init__(self, batch_processor: "BatchProcessor"):
        self.batch_processor = batch_processor
        self.patterns = batch_processor.config.file_patterns
    
    def on_created(self, event):
        if not event.is_directory:
            path = Path(event.src_path)
            if self._matches_pattern(path):
                asyncio.create_task(self.batch_processor.add_file(path))
    
    def _matches_pattern(self, path: Path) -> bool:
        for pattern in self.patterns:
            if path.match(pattern):
                return True
        return False


class BatchProcessor:
    """Batch video stabilization processor with folder watching"""
    
    def __init__(
        self,
        config: BatchConfig,
        pipeline: Optional[VideoStabilizationPipeline] = None,
        storage: Optional[StorageManager] = None,
        progress_callback: Optional[Callable[[str, BatchStatus, Optional[JobResult]], Awaitable[None]]] = None,
    ):
        self.config = config
        self.pipeline = pipeline
        self.storage = storage or create_storage_manager()
        self.progress_callback = progress_callback
        
        self._jobs: Dict[str, BatchJob] = {}
        self._queue: asyncio.Queue = asyncio.Queue()
        self._semaphore: Optional[asyncio.Semaphore] = None
        self._running = False
        self._observer: Optional[Observer] = None
        self._worker_tasks: List[asyncio.Task] = []
        
        # Ensure directories exist
        config.input_directory.mkdir(parents=True, exist_ok=True)
        config.output_directory.mkdir(parents=True, exist_ok=True)
        if config.move_failed_to:
            config.move_failed_to.mkdir(parents=True, exist_ok=True)
    
    async def start(self) -> None:
        """Start batch processor"""
        if self._running:
            return
        
        self._running = True
        self._semaphore = asyncio.Semaphore(self.config.max_concurrent)
        
        # Start worker tasks
        for i in range(self.config.max_concurrent):
            task = asyncio.create_task(self._worker(f"worker-{i}"))
            self._worker_tasks.append(task)
        
        # Start folder watcher
        self._start_watcher()
        
        # Scan existing files
        await self._scan_existing_files()
        
        logger.info("Batch processor started", 
                   input_dir=str(self.config.input_directory),
                   workers=self.config.max_concurrent)
    
    async def stop(self) -> None:
        """Stop batch processor"""
        self._running = False
        
        # Stop watcher
        if self._observer:
            self._observer.stop()
            self._observer.join(timeout=5)
        
        # Cancel workers
        for task in self._worker_tasks:
            task.cancel()
        
        await asyncio.gather(*self._worker_tasks, return_exceptions=True)
        self._worker_tasks.clear()
        
        logger.info("Batch processor stopped")
    
    def _start_watcher(self) -> None:
        """Start filesystem watcher"""
        self._observer = Observer()
        handler = VideoFileHandler(self)
        self._observer.schedule(
            handler,
            str(self.config.input_directory),
            recursive=self.config.recursive,
        )
        self._observer.start()
    
    async def _scan_existing_files(self) -> None:
        """Scan for existing files in input directory"""
        for pattern in self.config.file_patterns:
            for file_path in self.config.input_directory.rglob(pattern):
                if file_path.is_file():
                    await self.add_file(file_path)
    
    async def add_file(self, file_path: Path) -> str:
        """Add a file to the processing queue"""
        # Generate job ID
        job_id = f"{file_path.stem}_{datetime.now().strftime('%Y%m%d_%H%M%S')}"
        
        # Determine output path
        rel_path = file_path.relative_to(self.config.input_directory)
        output_path = self.config.output_directory / rel_path
        output_path = output_path.with_suffix(f".{self.config.request_template.output_format.value if self.config.request_template else 'mp4'}")
        
        # Check if already processed
        if output_path.exists() and not self.config.overwrite_existing:
            logger.info("Skipping already processed file", file=str(file_path))
            return job_id
        
        # Create job
        request = self.config.request_template or StabilizationRequest(input_url=str(file_path))
        request.input_url = str(file_path)
        
        job = BatchJob(
            id=job_id,
            input_path=file_path,
            output_path=output_path,
            request=request,
        )
        
        self._jobs[job_id] = job
        await self._queue.put(job)
        
        logger.info("Added file to batch queue", job_id=job_id, file=str(file_path))
        
        if self.progress_callback:
            await self.progress_callback(job_id, BatchStatus.PENDING, None)
        
        return job_id
    
    async def _worker(self, worker_name: str) -> None:
        """Worker coroutine"""
        logger.info("Batch worker started", worker=worker_name)
        
        while self._running:
            try:
                job = await asyncio.wait_for(self._queue.get(), timeout=1.0)
            except asyncio.TimeoutError:
                continue
            
            async with self._semaphore:
                await self._process_job(job)
            
            self._queue.task_done()
    
    async def _process_job(self, job: BatchJob) -> None:
        """Process a single job"""
        job.status = BatchStatus.RUNNING
        job.started_at = datetime.now()
        
        logger.info("Processing batch job", job_id=job.id, file=str(job.input_path))
        
        if self.progress_callback:
            await self.progress_callback(job.id, BatchStatus.RUNNING, None)
        
        try:
            if not self.pipeline:
                self.pipeline = VideoStabilizationPipeline(
                    max_concurrent_jobs=1,
                    gpu_enabled=True,
                )
                await self.pipeline.start()
            
            # Create processing context
            context = ProcessingContext(
                job_id=__import__("uuid").uuid4(),
                request=job.request,
                input_path=job.input_path,
                output_path=job.output_path,
            )
            
            # Process video
            result = await self.pipeline.process_video(context)
            job.result = result
            
            if result.status == JobStatus.COMPLETED:
                job.status = BatchStatus.COMPLETED
                
                # Handle success actions
                if self.config.delete_after_success:
                    job.input_path.unlink(missing_ok=True)
                
                logger.info("Batch job completed", job_id=job.id, 
                           output=str(job.output_path),
                           time=result.processing_time_seconds)
            else:
                job.status = BatchStatus.FAILED
                job.error = result.error_message
                
                # Move failed file
                if self.config.move_failed_to:
                    failed_path = self.config.move_failed_to / job.input_path.name
                    shutil.move(str(job.input_path), str(failed_path))
                
                logger.error("Batch job failed", job_id=job.id, error=job.error)
            
            job.completed_at = datetime.now()
            
        except Exception as e:
            job.status = BatchStatus.FAILED
            job.error = str(e)
            job.completed_at = datetime.now()
            logger.exception("Batch job error", job_id=job.id)
        
        finally:
            if self.progress_callback:
                await self.progress_callback(job.id, job.status, job.result)
    
    def get_job(self, job_id: str) -> Optional[BatchJob]:
        return self._jobs.get(job_id)
    
    def get_all_jobs(self) -> List[BatchJob]:
        return list(self._jobs.values())
    
    def get_stats(self) -> Dict[str, Any]:
        statuses = [j.status for j in self._jobs.values()]
        return {
            "total": len(statuses),
            "pending": statuses.count(BatchStatus.PENDING),
            "running": statuses.count(BatchStatus.RUNNING),
            "completed": statuses.count(BatchStatus.COMPLETED),
            "failed": statuses.count(BatchStatus.FAILED),
            "cancelled": statuses.count(BatchStatus.CANCELLED),
            "queue_size": self._queue.qsize(),
        }
    
    async def cancel_job(self, job_id: str) -> bool:
        job = self._jobs.get(job_id)
        if job and job.status in (BatchStatus.PENDING, BatchStatus.RUNNING):
            job.status = BatchStatus.CANCELLED
            return True
        return False
    
    async def retry_failed(self) -> int:
        """Retry all failed jobs"""
        count = 0
        for job in self._jobs.values():
            if job.status == BatchStatus.FAILED:
                job.status = BatchStatus.PENDING
                job.error = None
                job.result = None
                await self._queue.put(job)
                count += 1
        return count


class BatchJobManager:
    """High-level batch job management"""
    
    def __init__(self):
        self._processors: Dict[str, BatchProcessor] = {}
    
    def create_batch(
        self,
        batch_id: str,
        config: BatchConfig,
        pipeline: Optional[VideoStabilizationPipeline] = None,
    ) -> BatchProcessor:
        processor = BatchProcessor(config, pipeline)
        self._processors[batch_id] = processor
        return processor
    
    def get_batch(self, batch_id: str) -> Optional[BatchProcessor]:
        return self._processors.get(batch_id)
    
    async def start_batch(self, batch_id: str) -> None:
        processor = self._processors.get(batch_id)
        if processor:
            await processor.start()
    
    async def stop_batch(self, batch_id: str) -> None:
        processor = self._processors.get(batch_id)
        if processor:
            await processor.stop()
    
    async def stop_all(self) -> None:
        for processor in self._processors.values():
            await processor.stop()
        self._processors.clear()


async def create_batch_from_folder(
    input_dir: str,
    output_dir: str,
    algorithm: AlgorithmType = AlgorithmType.HYBRID,
    strength: float = 0.8,
    **kwargs,
) -> BatchProcessor:
    """Convenience function to create batch processor from folder"""
    config = BatchConfig(
        input_directory=Path(input_dir),
        output_directory=Path(output_dir),
        request_template=StabilizationRequest(
            input_url="",  # Will be set per file
            algorithm=algorithm,
            strength=strength,
            **kwargs,
        ),
    )
    
    manager = BatchJobManager()
    processor = manager.create_batch("default", config)
    await processor.start()
    
    return processor