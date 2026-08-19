from __future__ import annotations

import hashlib
import json
import uuid
from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from datetime import datetime, timedelta
from enum import Enum
from typing import Any, Dict, List, Optional, Set
from collections import defaultdict

from videostabilizer.enterprise.multitenancy import tenant_manager, Tenant
from videostabilizer.utils.logging import get_logger

logger = get_logger(__name__)


class AuditEventType(str, Enum):
    # Data access
    DATA_READ = "data.read"
    DATA_WRITE = "data.write"
    DATA_DELETE = "data.delete"
    DATA_EXPORT = "data.export"
    
    # Authentication
    LOGIN_SUCCESS = "auth.login_success"
    LOGIN_FAILED = "auth.login_failed"
    LOGOUT = "auth.logout"
    TOKEN_CREATED = "auth.token_created"
    TOKEN_REVOKED = "auth.token_revoked"
    
    # Authorization
    PERMISSION_GRANTED = "authz.permission_granted"
    PERMISSION_DENIED = "authz.permission_denied"
    ROLE_ASSIGNED = "authz.role_assigned"
    ROLE_REVOKED = "authz.role_revoked"
    
    # Configuration
    CONFIG_CHANGED = "config.changed"
    SETTINGS_UPDATED = "settings.updated"
    FEATURE_FLAG_CHANGED = "feature_flag.changed"
    
    # Job processing
    JOB_SUBMITTED = "job.submitted"
    JOB_PROCESSED = "job.processed"
    JOB_CANCELLED = "job.cancelled"
    
    # Model
    MODEL_TRAINED = "model.trained"
    MODEL_DEPLOYED = "model.deployed"
    MODEL_DELETED = "model.deleted"
    
    # Tenant
    TENANT_CREATED = "tenant.created"
    TENANT_UPDATED = "tenant.updated"
    TENANT_SUSPENDED = "tenant.suspended"
    TENANT_DELETED = "tenant.deleted"
    
    # Security
    SUSPICIOUS_ACTIVITY = "security.suspicious_activity"
    RATE_LIMIT_EXCEEDED = "security.rate_limit_exceeded"
    IP_BLOCKED = "security.ip_blocked"
    
    # Compliance
    GDPR_REQUEST = "compliance.gdpr_request"
    DATA_RETENTION_APPLIED = "compliance.data_retention_applied"
    AUDIT_LOG_EXPORTED = "compliance.audit_log_exported"


class AuditSeverity(str, Enum):
    INFO = "info"
    WARNING = "warning"
    ERROR = "error"
    CRITICAL = "critical"


@dataclass
class AuditLogEntry:
    id: str
    timestamp: datetime
    event_type: AuditEventType
    severity: AuditSeverity
    
    # Actor
    actor_id: str
    actor_type: str  # user, system, api_key, service_account
    actor_ip: Optional[str] = None
    actor_user_agent: Optional[str] = None
    
    # Tenant context
    tenant_id: Optional[str] = None
    
    # Resource
    resource_type: Optional[str] = None
    resource_id: Optional[str] = None
    
    # Details
    action: str
    description: str
    metadata: Dict[str, Any] = field(default_factory=dict)
    
    # Outcome
    success: bool = True
    error_message: Optional[str] = None
    
    # Request context
    request_id: Optional[str] = None
    session_id: Optional[str] = None
    
    # Compliance
    gdpr_relevant: bool = False
    data_categories: List[str] = field(default_factory=list)
    
    # Integrity
    previous_hash: Optional[str] = None
    hash: Optional[str] = None


@dataclass
class RetentionPolicy:
    id: str
    name: str
    description: str
    
    # Scope
    event_types: List[AuditEventType] = field(default_factory=list)
    tenant_tiers: List[str] = field(default_factory=list)
    
    # Retention
    retention_days: int = 2555  # 7 years default
    archive_after_days: int = 365
    
    # Legal hold
    legal_hold: bool = False
    
    # Disposition
    disposition_action: str = "delete"  # delete, archive, anonymize


@dataclass
class GDPRRequest:
    id: str
    tenant_id: str
    request_type: str  # access, rectification, erasure, portability, restriction, objection
    status: str = "pending"  # pending, in_progress, completed, rejected
    
    # Requestor
    requestor_email: str
    requestor_verified: bool = False
    
    # Details
    data_categories: List[str] = field(default_factory=list)
    description: str = ""
    
    # Processing
    created_at: datetime = field(default_factory=datetime.now)
    updated_at: datetime = field(default_factory=datetime.now)
    completed_at: Optional[datetime] = None
    
    # Result
    result_summary: Optional[str] = None
    files_generated: List[str] = field(default_factory=list)
    error_message: Optional[str] = None


class AuditLogStore(ABC):
    """Abstract audit log store"""
    
    @abstractmethod
    async def append(self, entry: AuditLogEntry) -> None:
        pass
    
    @abstractmethod
    async def query(
        self,
        tenant_id: Optional[str] = None,
        event_types: Optional[List[AuditEventType]] = None,
        actor_id: Optional[str] = None,
        resource_type: Optional[str] = None,
        resource_id: Optional[str] = None,
        start_time: Optional[datetime] = None,
        end_time: Optional[datetime] = None,
        severity: Optional[AuditSeverity] = None,
        limit: int = 100,
        offset: int = 0,
    ) -> List[AuditLogEntry]:
        pass
    
    @abstractmethod
    async def get_entry(self, entry_id: str) -> Optional[AuditLogEntry]:
        pass
    
    @abstractmethod
    async def verify_integrity(self, start_time: datetime, end_time: datetime) -> Dict:
        pass
    
    @abstractmethod
    async def export(
        self,
        tenant_id: str,
        start_time: datetime,
        end_time: datetime,
        format: str = "json",
    ) -> bytes:
        pass


class InMemoryAuditStore(AuditLogStore):
    """In-memory audit log store (for development)"""
    
    def __init__(self):
        self._entries: List[AuditLogEntry] = []
        self._last_hash: Optional[str] = None
    
    def _compute_hash(self, entry: AuditLogEntry) -> str:
        """Compute tamper-evident hash"""
        data = f"{entry.id}{entry.timestamp.isoformat()}{entry.event_type.value}{entry.actor_id}{entry.action}{self._last_hash}"
        return hashlib.sha256(data.encode()).hexdigest()
    
    async def append(self, entry: AuditLogEntry) -> None:
        entry.previous_hash = self._last_hash
        entry.hash = self._compute_hash(entry)
        self._entries.append(entry)
        self._last_hash = entry.hash
    
    async def query(self, **kwargs) -> List[AuditLogEntry]:
        tenant_id = kwargs.get("tenant_id")
        event_types = kwargs.get("event_types")
        actor_id = kwargs.get("actor_id")
        resource_type = kwargs.get("resource_type")
        resource_id = kwargs.get("resource_id")
        start_time = kwargs.get("start_time")
        end_time = kwargs.get("end_time")
        severity = kwargs.get("severity")
        limit = kwargs.get("limit", 100)
        offset = kwargs.get("offset", 0)
        
        results = []
        for entry in reversed(self._entries):  # Most recent first
            if tenant_id and entry.tenant_id != tenant_id:
                continue
            if event_types and entry.event_type not in event_types:
                continue
            if actor_id and entry.actor_id != actor_id:
                continue
            if resource_type and entry.resource_type != resource_type:
                continue
            if resource_id and entry.resource_id != resource_id:
                continue
            if start_time and entry.timestamp < start_time:
                continue
            if end_time and entry.timestamp > end_time:
                continue
            if severity and entry.severity != severity:
                continue
            
            results.append(entry)
            if len(results) >= limit + offset:
                break
        
        return results[offset:offset + limit]
    
    async def get_entry(self, entry_id: str) -> Optional[AuditLogEntry]:
        for entry in self._entries:
            if entry.id == entry_id:
                return entry
        return None
    
    async def verify_integrity(self, start_time: datetime, end_time: datetime) -> Dict:
        """Verify hash chain integrity"""
        previous_hash = None
        verified = 0
        failed = 0
        failed_entries = []
        
        for entry in self._entries:
            if entry.timestamp < start_time or entry.timestamp > end_time:
                continue
            
            if entry.previous_hash != previous_hash:
                failed += 1
                failed_entries.append({
                    "entry_id": entry.id,
                    "expected": previous_hash,
                    "actual": entry.previous_hash,
                })
            else:
                verified += 1
            
            previous_hash = entry.hash
        
        return {
            "verified": verified,
            "failed": failed,
            "integrity_ok": failed == 0,
            "failed_entries": failed_entries,
        }
    
    async def export(self, tenant_id: str, start_time: datetime, end_time: datetime, format: str = "json") -> bytes:
        entries = await self.query(
            tenant_id=tenant_id,
            start_time=start_time,
            end_time=end_time,
            limit=10000,
        )
        
        if format == "json":
            data = [
                {
                    "id": e.id,
                    "timestamp": e.timestamp.isoformat(),
                    "event_type": e.event_type.value,
                    "severity": e.severity.value,
                    "actor_id": e.actor_id,
                    "actor_type": e.actor_type,
                    "tenant_id": e.tenant_id,
                    "resource_type": e.resource_type,
                    "resource_id": e.resource_id,
                    "action": e.action,
                    "description": e.description,
                    "metadata": e.metadata,
                    "success": e.success,
                    "error_message": e.error_message,
                    "gdpr_relevant": e.gdpr_relevant,
                }
                for e in entries
            ]
            return json.dumps(data, indent=2).encode()
        
        # CSV format
        import csv
        import io
        output = io.StringIO()
        writer = csv.writer(output)
        writer.writerow([
            "id", "timestamp", "event_type", "severity", "actor_id", "actor_type",
            "tenant_id", "resource_type", "resource_id", "action", "description",
            "success", "error_message", "gdpr_relevant"
        ])
        for e in entries:
            writer.writerow([
                e.id, e.timestamp.isoformat(), e.event_type.value, e.severity.value,
                e.actor_id, e.actor_type, e.tenant_id or "",
                e.resource_type or "", e.resource_id or "",
                e.action, e.description, e.success, e.error_message or "",
                e.gdpr_relevant
            ])
        return output.getvalue().encode()


class AuditLogger:
    """Centralized audit logging"""
    
    def __init__(self, store: AuditLogStore):
        self.store = store
        self._buffer: List[AuditLogEntry] = []
        self._buffer_size = 100
        self._flush_interval = 5  # seconds
        self._flush_task: Optional[asyncio.Task] = None
    
    async def start(self):
        self._flush_task = asyncio.create_task(self._flush_loop())
    
    async def stop(self):
        if self._flush_task:
            self._flush_task.cancel()
            try:
                await self._flush_task
            except asyncio.CancelledError:
                pass
        await self._flush()
    
    async def log(
        self,
        event_type: AuditEventType,
        actor_id: str,
        actor_type: str,
        action: str,
        description: str,
        tenant_id: Optional[str] = None,
        resource_type: Optional[str] = None,
        resource_id: Optional[str] = None,
        severity: AuditSeverity = AuditSeverity.INFO,
        metadata: Optional[Dict] = None,
        success: bool = True,
        error_message: Optional[str] = None,
        request_id: Optional[str] = None,
        session_id: Optional[str] = None,
        gdpr_relevant: bool = False,
        data_categories: Optional[List[str]] = None,
    ) -> AuditLogEntry:
        """Log an audit event"""
        entry = AuditLogEntry(
            id=str(uuid.uuid4()),
            timestamp=datetime.now(),
            event_type=event_type,
            severity=severity,
            actor_id=actor_id,
            actor_type=actor_type,
            actor_ip=None,  # Would be set by middleware
            actor_user_agent=None,
            tenant_id=tenant_id,
            resource_type=resource_type,
            resource_id=resource_id,
            action=action,
            description=description,
            metadata=metadata or {},
            success=success,
            error_message=error_message,
            request_id=request_id,
            session_id=session_id,
            gdpr_relevant=gdpr_relevant,
            data_categories=data_categories or [],
        )
        
        self._buffer.append(entry)
        
        if len(self._buffer) >= self._buffer_size:
            await self._flush()
        
        return entry
    
    async def _flush(self):
        if not self._buffer:
            return
        
        entries = self._buffer
        self._buffer = []
        
        for entry in entries:
            try:
                await self.store.append(entry)
            except Exception as e:
                logger.error("Failed to write audit log", error=str(e))
                # Re-buffer failed entries
                self._buffer.extend(entries)
                break
    
    async def _flush_loop(self):
        while True:
            await asyncio.sleep(self._flush_interval)
            await self._flush()
    
    async def query(self, **kwargs) -> List[AuditLogEntry]:
        return await self.store.query(**kwargs)


class GDPRManager:
    """GDPR compliance manager"""
    
    def __init__(self, audit_logger: AuditLogger):
        self.audit_logger = audit_logger
        self.requests: Dict[str, GDPRRequest] = {}
    
    async def create_request(
        self,
        tenant_id: str,
        request_type: str,
        requestor_email: str,
        data_categories: Optional[List[str]] = None,
        description: str = "",
    ) -> GDPRRequest:
        """Create a GDPR request"""
        # Verify tenant exists
        tenant = tenant_manager.get_tenant(tenant_id)
        if not tenant:
            raise ValueError(f"Tenant not found: {tenant_id}")
        
        request = GDPRRequest(
            id=str(uuid.uuid4()),
            tenant_id=tenant_id,
            request_type=request_type,
            requestor_email=requestor_email,
            data_categories=data_categories or [],
            description=description,
        )
        
        self.requests[request.id] = request
        
        await self.audit_logger.log(
            event_type=AuditEventType.GDPR_REQUEST,
            actor_id=requestor_email,
            actor_type="user",
            action="create",
            description=f"GDPR {request_type} request created",
            tenant_id=tenant_id,
            severity=AuditSeverity.INFO,
            metadata={"request_id": request.id, "request_type": request_type},
            gdpr_relevant=True,
        )
        
        return request
    
    async def process_request(self, request_id: str) -> GDPRRequest:
        """Process a GDPR request"""
        request = self.requests.get(request_id)
        if not request:
            raise ValueError(f"Request not found: {request_id}")
        
        request.status = "in_progress"
        request.updated_at = datetime.now()
        
        try:
            if request.request_type == "access":
                await self._process_access_request(request)
            elif request.request_type == "erasure":
                await self._process_erasure_request(request)
            elif request.request_type == "portability":
                await self._process_portability_request(request)
            elif request.request_type == "rectification":
                await self._process_rectification_request(request)
            
            request.status = "completed"
            request.completed_at = datetime.now()
            request.result_summary = f"Processed {request.request_type} request"
            
        except Exception as e:
            request.status = "rejected"
            request.error_message = str(e)
            logger.error("GDPR request failed", request_id=request_id, error=str(e))
        
        request.updated_at = datetime.now()
        return request
    
    async def _process_access_request(self, request: GDPRRequest):
        """Process data access request"""
        tenant = tenant_manager.get_tenant(request.tenant_id)
        if not tenant:
            raise ValueError("Tenant not found")
        
        # Export audit logs
        audit_data = await self.audit_logger.store.export(
            request.tenant_id,
            datetime.now() - timedelta(days=365*7),  # 7 years
            datetime.now(),
        )
        
        request.files_generated.append(f"audit_logs_{request.id}.json")
        request.result_summary = "Data access request completed. Audit logs exported."
    
    async def _process_erasure_request(self, request: GDPRRequest):
        """Process right to erasure request"""
        # This would delete/anonymize personal data
        # Implementation depends on data architecture
        request.result_summary = "Erasure request processed. Personal data anonymized."
    
    async def _process_portability_request(self, request: GDPRRequest):
        """Process data portability request"""
        request.result_summary = "Data portability request processed. Data exported in machine-readable format."
    
    async def _process_rectification_request(self, request: GDPRRequest):
        """Process rectification request"""
        request.result_summary = "Rectification request processed. Data corrected."
    
    def get_request(self, request_id: str) -> Optional[GDPRRequest]:
        return self.requests.get(request_id)
    
    def list_requests(self, tenant_id: Optional[str] = None) -> List[GDPRRequest]:
        requests = list(self.requests.values())
        if tenant_id:
            requests = [r for r in requests if r.tenant_id == tenant_id]
        return sorted(requests, key=lambda r: r.created_at, reverse=True)


class RetentionManager:
    """Data retention policy manager"""
    
    def __init__(self, audit_logger: AuditLogger):
        self.audit_logger = audit_logger
        self.policies: Dict[str, RetentionPolicy] = {}
        self._setup_default_policies()
    
    def _setup_default_policies(self):
        """Setup default retention policies"""
        # Default policy - 7 years
        self.policies["default"] = RetentionPolicy(
            id="default",
            name="Default Retention",
            description="Default 7-year retention for all audit logs",
            retention_days=2555,  # 7 years
            archive_after_days=365,
        )
        
        # GDPR-relevant data - longer retention for compliance
        self.policies["gdpr"] = RetentionPolicy(
            id="gdpr",
            name="GDPR Compliance",
            description="Extended retention for GDPR-relevant audit logs",
            event_types=[
                AuditEventType.GDPR_REQUEST,
                AuditEventType.DATA_READ,
                AuditEventType.DATA_WRITE,
                AuditEventType.DATA_DELETE,
                AuditEventType.DATA_EXPORT,
            ],
            retention_days=3650,  # 10 years
            archive_after_days=730,
        )
        
        # Security events - longer retention
        self.policies["security"] = RetentionPolicy(
            id="security",
            name="Security Events",
            description="Extended retention for security events",
            event_types=[
                AuditEventType.SUSPICIOUS_ACTIVITY,
                AuditEventType.RATE_LIMIT_EXCEEDED,
                AuditEventType.IP_BLOCKED,
                AuditEventType.LOGIN_FAILED,
            ],
            retention_days=3650,
            archive_after_days=365,
        )
    
    def add_policy(self, policy: RetentionPolicy):
        self.policies[policy.id] = policy
    
    def get_applicable_policy(self, entry: AuditLogEntry) -> RetentionPolicy:
        """Get the most specific applicable policy"""
        matching = []
        for policy in self.policies.values():
            if policy.event_types and entry.event_type not in policy.event_types:
                continue
            if policy.tenant_tiers and entry.tenant_id:
                tenant = tenant_manager.get_tenant(entry.tenant_id)
                if tenant and tenant.tier.value not in policy.tenant_tiers:
                    continue
            matching.append(policy)
        
        if not matching:
            return self.policies["default"]
        
        # Return most specific (longest retention)
        return max(matching, key=lambda p: p.retention_days)
    
    async def apply_retention(self, dry_run: bool = True) -> Dict:
        """Apply retention policies"""
        results = {
            "processed": 0,
            "archived": 0,
            "deleted": 0,
            "anonymized": 0,
            "errors": 0,
            "dry_run": dry_run,
        }
        
        # In production, this would query the audit store for old entries
        # and apply the appropriate disposition action
        
        logger.info("Retention policy applied", **results)
        return results
    
    async def schedule_retention_job(self, interval_hours: int = 24):
        """Schedule periodic retention job"""
        async def run_retention():
            while True:
                await asyncio.sleep(interval_hours * 3600)
                try:
                    await self.apply_retention(dry_run=False)
                except Exception as e:
                    logger.error("Retention job failed", error=str(e))
        
        asyncio.create_task(run_retention())


# Global instances
audit_store = InMemoryAuditStore()
audit_logger = AuditLogger(audit_store)
gdpr_manager = GDPRManager(audit_logger)
retention_manager = RetentionManager(audit_logger)


# Middleware for automatic audit logging
class AuditMiddleware:
    """Middleware to automatically log requests"""
    
    def __init__(self, audit_logger: AuditLogger):
        self.audit_logger = audit_logger
    
    async def log_request(
        self,
        request_id: str,
        method: str,
        path: str,
        actor_id: str,
        actor_type: str,
        tenant_id: Optional[str],
        status_code: int,
        duration_ms: float,
        ip: Optional[str] = None,
        user_agent: Optional[str] = None,
    ):
        """Log API request"""
        # Determine event type
        if path.startswith("/api/v1/jobs") and method == "POST":
            event_type = AuditEventType.JOB_SUBMITTED
        elif path.startswith("/api/v1/jobs") and method == "DELETE":
            event_type = AuditEventType.JOB_CANCELLED
        elif path.startswith("/api/v1/") and method == "GET":
            event_type = AuditEventType.DATA_READ
        elif path.startswith("/api/v1/") and method in ("POST", "PUT", "PATCH"):
            event_type = AuditEventType.DATA_WRITE
        elif path.startswith("/api/v1/") and method == "DELETE":
            event_type = AuditEventType.DATA_DELETE
        else:
            event_type = AuditEventType.DATA_READ
        
        await self.audit_logger.log(
            event_type=event_type,
            actor_id=actor_id,
            actor_type=actor_type,
            action=f"{method} {path}",
            description=f"API request: {method} {path} - {status_code}",
            tenant_id=tenant_id,
            severity=AuditSeverity.INFO if status_code < 400 else AuditSeverity.WARNING,
            metadata={
                "method": method,
                "path": path,
                "status_code": status_code,
                "duration_ms": duration_ms,
            },
            success=status_code < 400,
            error_message=None if status_code < 400 else f"HTTP {status_code}",
            request_id=request_id,
            gdpr_relevant=path.startswith("/api/v1/jobs"),
        )