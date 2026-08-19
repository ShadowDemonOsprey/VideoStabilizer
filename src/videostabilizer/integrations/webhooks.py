from __future__ import annotations

import asyncio
import hashlib
import hmac
import json
import time
import uuid
from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from datetime import datetime, timedelta
from enum import Enum
from typing import Any, Callable, Dict, List, Optional, Set
from collections import defaultdict

import aiohttp
import aioredis

from videostabilizer.config.settings import settings
from videostabilizer.utils.logging import get_logger

logger = get_logger(__name__)


class EventType(str, Enum):
    # Job events
    JOB_CREATED = "job.created"
    JOB_QUEUED = "job.queued"
    JOB_STARTED = "job.started"
    JOB_PROGRESS = "job.progress"
    JOB_COMPLETED = "job.completed"
    JOB_FAILED = "job.failed"
    JOB_CANCELLED = "job.cancelled"
    
    # Batch events
    BATCH_STARTED = "batch.started"
    BATCH_PROGRESS = "batch.progress"
    BATCH_COMPLETED = "batch.completed"
    BATCH_FAILED = "batch.failed"
    
    # Model events
    MODEL_TRAINING_STARTED = "model.training_started"
    MODEL_TRAINING_COMPLETED = "model.training_completed"
    MODEL_DEPLOYED = "model.deployed"
    
    # Usage events
    USAGE_THRESHOLD = "usage.threshold"
    QUOTA_EXCEEDED = "quota.exceeded"
    
    # System events
    SYSTEM_MAINTENANCE = "system.maintenance"
    SYSTEM_INCIDENT = "system.incident"


@dataclass
class WebhookEvent:
    id: str
    type: EventType
    timestamp: datetime
    tenant_id: str
    payload: Dict[str, Any]
    signature: Optional[str] = None
    
    # Retry info
    attempt: int = 0
    max_attempts: int = 5
    next_retry: Optional[datetime] = None
    
    # Metadata
    source: str = "videostabilizer"
    version: str = "1.0"


@dataclass
class WebhookEndpoint:
    id: str
    tenant_id: str
    url: str
    secret: str
    events: Set[EventType] = field(default_factory=set)
    
    # Configuration
    active: bool = True
    retry_policy: str = "exponential"  # exponential, linear, fixed
    retry_delays: List[int] = field(default_factory=lambda: [10, 30, 60, 300, 600])  # seconds
    timeout: int = 30
    
    # Filtering
    filters: Dict[str, Any] = field(default_factory=dict)  # e.g., {"algorithm": "hybrid"}
    
    # Stats
    total_deliveries: int = 0
    successful_deliveries: int = 0
    failed_deliveries: int = 0
    last_delivery: Optional[datetime] = None
    last_success: Optional[datetime] = None
    last_failure: Optional[datetime] = None
    
    # Metadata
    created_at: datetime = field(default_factory=datetime.now)
    updated_at: datetime = field(default_factory=datetime.now)
    description: str = ""


@dataclass
class DeliveryAttempt:
    id: str
    event_id: str
    endpoint_id: str
    attempt: int
    timestamp: datetime
    success: bool
    status_code: Optional[int] = None
    response_body: Optional[str] = None
    error: Optional[str] = None
    duration_ms: float = 0.0


class WebhookDeliveryBackend(ABC):
    """Abstract webhook delivery backend"""
    
    @abstractmethod
    async def deliver(
        self,
        endpoint: WebhookEndpoint,
        event: WebhookEvent,
    ) -> DeliveryAttempt:
        pass
    
    @abstractmethod
    async def schedule_retry(
        self,
        endpoint: WebhookEndpoint,
        event: WebhookEvent,
        delay: int,
    ) -> None:
        pass


class HTTPWebhookDelivery(WebhookDeliveryBackend):
    """HTTP webhook delivery"""
    
    def __init__(self):
        self._session: Optional[aiohttp.ClientSession] = None
    
    @property
    def session(self) -> aiohttp.ClientSession:
        if self._session is None or self._session.closed:
            self._session = aiohttp.ClientSession(
                timeout=aiohttp.ClientTimeout(total=30),
                connector=aiohttp.TCPConnector(limit=100),
            )
        return self._session
    
    def _sign_payload(self, payload: bytes, secret: str) -> str:
        """Generate HMAC signature"""
        signature = hmac.new(
            secret.encode(),
            payload,
            hashlib.sha256,
        ).hexdigest()
        return f"sha256={signature}"
    
    async def deliver(
        self,
        endpoint: WebhookEndpoint,
        event: WebhookEvent,
    ) -> DeliveryAttempt:
        start_time = time.time()
        attempt = DeliveryAttempt(
            id=str(uuid.uuid4()),
            event_id=event.id,
            endpoint_id=endpoint.id,
            attempt=event.attempt + 1,
            timestamp=datetime.now(),
        )
        
        try:
            # Prepare payload
            payload_data = {
                "id": event.id,
                "type": event.type.value,
                "timestamp": event.timestamp.isoformat(),
                "tenant_id": event.tenant_id,
                "payload": event.payload,
                "source": event.source,
                "version": event.version,
            }
            
            payload_bytes = json.dumps(payload_data, separators=(",", ":")).encode()
            
            # Sign payload
            signature = self._sign_payload(payload_bytes, endpoint.secret)
            
            headers = {
                "Content-Type": "application/json",
                "X-Webhook-Signature": signature,
                "X-Webhook-Event": event.type.value,
                "X-Webhook-ID": event.id,
                "X-Webhook-Timestamp": str(int(event.timestamp.timestamp())),
                "User-Agent": "VideoStabilizer-Webhooks/1.0",
            }
            
            # Deliver
            async with self.session.post(
                endpoint.url,
                data=payload_bytes,
                headers=headers,
                timeout=aiohttp.ClientTimeout(total=endpoint.timeout),
            ) as resp:
                response_body = await resp.text()
                attempt.status_code = resp.status
                attempt.response_body = response_body[:1000]  # Limit size
                
                if 200 <= resp.status < 300:
                    attempt.success = True
                    attempt.duration_ms = (time.time() - start_time) * 1000
                else:
                    attempt.success = False
                    attempt.error = f"HTTP {resp.status}: {response_body[:200]}"
                    attempt.duration_ms = (time.time() - start_time) * 1000
        
        except asyncio.TimeoutError:
            attempt.success = False
            attempt.error = f"Timeout after {endpoint.timeout}s"
            attempt.duration_ms = (time.time() - start_time) * 1000
        
        except Exception as e:
            attempt.success = False
            attempt.error = str(e)
            attempt.duration_ms = (time.time() - start_time) * 1000
        
        return attempt
    
    async def schedule_retry(
        self,
        endpoint: WebhookEndpoint,
        event: WebhookEvent,
        delay: int,
    ) -> None:
        # In production, this would use a job queue (Celery, Redis, etc.)
        # For now, we'll just log it
        logger.info(
            "Scheduling webhook retry",
            event_id=event.id,
            endpoint_id=endpoint.id,
            delay=delay,
        )


class WebhookManager:
    """Manages webhook endpoints and event delivery"""
    
    def __init__(self, delivery_backend: Optional[WebhookDeliveryBackend] = None):
        self.endpoints: Dict[str, WebhookEndpoint] = {}
        self.tenant_endpoints: Dict[str, List[str]] = defaultdict(list)
        self.delivery_backend = delivery_backend or HTTPWebhookDelivery()
        self._event_handlers: Dict[EventType, List[Callable]] = defaultdict(list)
        self._delivery_history: List[DeliveryAttempt] = []
        self._retry_queue: asyncio.Queue = asyncio.Queue()
        self._retry_task: Optional[asyncio.Task] = None
    
    def register_endpoint(
        self,
        tenant_id: str,
        url: str,
        events: List[EventType],
        secret: Optional[str] = None,
        **kwargs,
    ) -> WebhookEndpoint:
        """Register a new webhook endpoint"""
        endpoint_id = f"wh_{uuid.uuid4().hex[:16]}"
        secret = secret or uuid.uuid4().hex
        
        endpoint = WebhookEndpoint(
            id=endpoint_id,
            tenant_id=tenant_id,
            url=url,
            secret=secret,
            events=set(events),
            **kwargs,
        )
        
        self.endpoints[endpoint_id] = endpoint
        self.tenant_endpoints[tenant_id].append(endpoint_id)
        
        logger.info("Webhook endpoint registered", endpoint_id=endpoint_id, tenant_id=tenant_id)
        return endpoint
    
    def get_endpoint(self, endpoint_id: str) -> Optional[WebhookEndpoint]:
        return self.endpoints.get(endpoint_id)
    
    def get_tenant_endpoints(self, tenant_id: str) -> List[WebhookEndpoint]:
        endpoint_ids = self.tenant_endpoints.get(tenant_id, [])
        return [self.endpoints[eid] for eid in endpoint_ids if eid in self.endpoints]
    
    def update_endpoint(self, endpoint_id: str, **kwargs) -> Optional[WebhookEndpoint]:
        endpoint = self.endpoints.get(endpoint_id)
        if not endpoint:
            return None
        
        for key, value in kwargs.items():
            if hasattr(endpoint, key):
                setattr(endpoint, key, value)
        
        endpoint.updated_at = datetime.now()
        return endpoint
    
    def delete_endpoint(self, endpoint_id: str) -> bool:
        endpoint = self.endpoints.pop(endpoint_id, None)
        if endpoint:
            self.tenant_endpoints[endpoint.tenant_id].remove(endpoint_id)
            return True
        return False
    
    def register_event_handler(self, event_type: EventType, handler: Callable):
        """Register internal event handler"""
        self._event_handlers[event_type].append(handler)
    
    async def emit_event(
        self,
        event_type: EventType,
        tenant_id: str,
        payload: Dict[str, Any],
        metadata: Optional[Dict] = None,
    ) -> WebhookEvent:
        """Emit an event to all matching endpoints"""
        event = WebhookEvent(
            id=str(uuid.uuid4()),
            type=event_type,
            timestamp=datetime.now(),
            tenant_id=tenant_id,
            payload=payload,
        )
        
        # Call internal handlers
        for handler in self._event_handlers.get(event_type, []):
            try:
                if asyncio.iscoroutinefunction(handler):
                    await handler(event)
                else:
                    handler(event)
            except Exception as e:
                logger.error("Event handler error", event_type=event_type.value, error=str(e))
        
        # Deliver to webhook endpoints
        endpoints = self.get_tenant_endpoints(tenant_id)
        matching_endpoints = [
            ep for ep in endpoints
            if ep.active and (not ep.events or event_type in ep.events)
        ]
        
        for endpoint in matching_endpoints:
            # Apply filters
            if not self._matches_filters(endpoint, event):
                continue
            
            # Deliver asynchronously
            asyncio.create_task(self._deliver_with_retry(endpoint, event))
        
        return event
    
    def _matches_filters(self, endpoint: WebhookEndpoint, event: WebhookEvent) -> bool:
        """Check if event matches endpoint filters"""
        for key, expected_value in endpoint.filters.items():
            actual_value = event.payload.get(key)
            if isinstance(expected_value, list):
                if actual_value not in expected_value:
                    return False
            elif actual_value != expected_value:
                return False
        return True
    
    async def _deliver_with_retry(self, endpoint: WebhookEndpoint, event: WebhookEvent):
        """Deliver event with retry logic"""
        max_attempts = event.max_attempts
        
        for attempt_num in range(max_attempts):
            event.attempt = attempt_num
            
            attempt = await self.delivery_backend.deliver(endpoint, event)
            self._delivery_history.append(attempt)
            
            # Update endpoint stats
            endpoint.total_deliveries += 1
            endpoint.last_delivery = datetime.now()
            
            if attempt.success:
                endpoint.successful_deliveries += 1
                endpoint.last_success = datetime.now()
                logger.debug(
                    "Webhook delivered successfully",
                    event_id=event.id,
                    endpoint_id=endpoint.id,
                    attempt=attempt_num + 1,
                )
                break
            else:
                endpoint.failed_deliveries += 1
                endpoint.last_failure = datetime.now()
                logger.warning(
                    "Webhook delivery failed",
                    event_id=event.id,
                    endpoint_id=endpoint.id,
                    attempt=attempt_num + 1,
                    error=attempt.error,
                )
                
                # Schedule retry
                if attempt_num < max_attempts - 1:
                    delay = self._calculate_retry_delay(endpoint, attempt_num)
                    event.next_retry = datetime.now() + timedelta(seconds=delay)
                    await self.delivery_backend.schedule_retry(endpoint, event, delay)
                    await asyncio.sleep(delay)
    
    def _calculate_retry_delay(self, endpoint: WebhookEndpoint, attempt: int) -> int:
        """Calculate retry delay based on policy"""
        if endpoint.retry_policy == "fixed":
            return endpoint.retry_delays[0] if endpoint.retry_delays else 60
        elif endpoint.retry_policy == "linear":
            return (attempt + 1) * (endpoint.retry_delays[0] if endpoint.retry_delays else 60)
        elif endpoint.retry_policy == "exponential":
            if attempt < len(endpoint.retry_delays):
                return endpoint.retry_delays[attempt]
            return endpoint.retry_delays[-1] * (2 ** (attempt - len(endpoint.retry_delays) + 1))
        return 60
    
    def get_delivery_stats(
        self,
        tenant_id: Optional[str] = None,
        endpoint_id: Optional[str] = None,
        hours: int = 24,
    ) -> Dict:
        """Get delivery statistics"""
        cutoff = datetime.now() - timedelta(hours=hours)
        
        attempts = [
            a for a in self._delivery_history
            if a.timestamp >= cutoff
        ]
        
        if endpoint_id:
            attempts = [a for a in attempts if a.endpoint_id == endpoint_id]
        elif tenant_id:
            endpoint_ids = self.tenant_endpoints.get(tenant_id, [])
            attempts = [a for a in attempts if a.endpoint_id in endpoint_ids]
        
        total = len(attempts)
        successful = sum(1 for a in attempts if a.success)
        failed = total - successful
        
        return {
            "total": total,
            "successful": successful,
            "failed": failed,
            "success_rate": successful / total if total > 0 else 0,
            "avg_duration_ms": sum(a.duration_ms for a in attempts) / total if total > 0 else 0,
        }
    
    async def start_retry_processor(self):
        """Start background retry processor"""
        if self._retry_task is None or self._retry_task.done():
            self._retry_task = asyncio.create_task(self._process_retries())
    
    async def stop_retry_processor(self):
        if self._retry_task:
            self._retry_task.cancel()
            try:
                await self._retry_task
            except asyncio.CancelledError:
                pass
    
    async def _process_retries(self):
        """Process retry queue"""
        while True:
            try:
                endpoint, event = await self._retry_queue.get()
                await self._deliver_with_retry(endpoint, event)
                self._retry_queue.task_done()
            except asyncio.CancelledError:
                break
            except Exception as e:
                logger.error("Retry processor error", error=str(e))
    
    async def test_endpoint(self, endpoint_id: str) -> Dict:
        """Test webhook endpoint with a test event"""
        endpoint = self.endpoints.get(endpoint_id)
        if not endpoint:
            return {"success": False, "error": "Endpoint not found"}
        
        test_event = WebhookEvent(
            id=str(uuid.uuid4()),
            type=EventType.JOB_CREATED,
            timestamp=datetime.now(),
            tenant_id=endpoint.tenant_id,
            payload={"test": True, "message": "Webhook test event"},
        )
        
        attempt = await self.delivery_backend.deliver(endpoint, test_event)
        
        return {
            "success": attempt.success,
            "status_code": attempt.status_code,
            "duration_ms": attempt.duration_ms,
            "error": attempt.error,
        }


class EventStream:
    """Server-Sent Events (SSE) stream for real-time events"""
    
    def __init__(self):
        self._subscribers: Dict[str, asyncio.Queue] = {}
        self._event_history: List[WebhookEvent] = []
        self._max_history = 1000
    
    async def subscribe(
        self,
        tenant_id: str,
        event_types: Optional[List[EventType]] = None,
        last_event_id: Optional[str] = None,
    ) -> asyncio.Queue:
        """Subscribe to event stream"""
        queue = asyncio.Queue(maxsize=100)
        subscriber_id = f"{tenant_id}:{uuid.uuid4().hex[:8]}"
        self._subscribers[subscriber_id] = queue
        
        # Send historical events if requested
        if last_event_id:
            for event in self._event_history:
                if event.id == last_event_id:
                    break
                if not event_types or event.type in event_types:
                    if event.tenant_id == tenant_id:
                        await queue.put(event)
        
        return queue
    
    async def unsubscribe(self, tenant_id: str, subscriber_id: str):
        """Unsubscribe from event stream"""
        full_id = f"{tenant_id}:{subscriber_id}"
        self._subscribers.pop(full_id, None)
    
    async def publish(self, event: WebhookEvent):
        """Publish event to all matching subscribers"""
        # Add to history
        self._event_history.append(event)
        if len(self._event_history) > self._max_history:
            self._event_history = self._event_history[-self._max_history:]
        
        # Broadcast to subscribers
        for subscriber_id, queue in self._subscribers.items():
            if subscriber_id.startswith(f"{event.tenant_id}:"):
                try:
                    queue.put_nowait(event)
                except asyncio.QueueFull:
                    # Subscriber too slow, drop event
                    pass
    
    async def get_events(
        self,
        tenant_id: str,
        limit: int = 100,
        event_types: Optional[List[EventType]] = None,
    ) -> List[WebhookEvent]:
        """Get recent events for tenant"""
        events = [
            e for e in self._event_history
            if e.tenant_id == tenant_id and (not event_types or e.type in event_types)
        ]
        return events[-limit:]


# Global instances
webhook_manager = WebhookManager()
event_stream = EventStream()


# Convenience functions
async def emit_job_event(
    event_type: EventType,
    job_id: str,
    tenant_id: str,
    **kwargs,
) -> WebhookEvent:
    """Emit job-related event"""
    return await webhook_manager.emit_event(
        event_type,
        tenant_id,
        {"job_id": job_id, **kwargs},
    )


async def emit_batch_event(
    event_type: EventType,
    batch_id: str,
    tenant_id: str,
    **kwargs,
) -> WebhookEvent:
    """Emit batch-related event"""
    return await webhook_manager.emit_event(
        event_type,
        tenant_id,
        {"batch_id": batch_id, **kwargs},
    )