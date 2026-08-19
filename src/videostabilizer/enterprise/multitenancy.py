from __future__ import annotations

import uuid
from dataclasses import dataclass, field
from datetime import datetime, timedelta
from enum import Enum
from typing import Optional, Dict, List, Set
from collections import defaultdict

from videostabilizer.config.settings import settings
from videostabilizer.utils.logging import get_logger

logger = get_logger(__name__)


class TenantTier(str, Enum):
    FREE = "free"
    STARTER = "starter"
    PROFESSIONAL = "professional"
    ENTERPRISE = "enterprise"
    CUSTOM = "custom"


class ResourceType(str, Enum):
    GPU_SECONDS = "gpu_seconds"
    STORAGE_GB = "storage_gb"
    API_CALLS = "api_calls"
    CONCURRENT_JOBS = "concurrent_jobs"
    MAX_VIDEO_DURATION = "max_video_duration"
    MAX_RESOLUTION = "max_resolution"
    PRIORITY_QUEUE = "priority_queue"
    CUSTOM_MODELS = "custom_models"
    WEBHOOKS = "webhooks"
    SSO = "sso"
    AUDIT_LOGS = "audit_logs"


@dataclass
class TenantLimits:
    """Resource limits for a tenant tier"""
    gpu_seconds_per_month: int = 3600  # 1 hour
    storage_gb: int = 10
    api_calls_per_day: int = 1000
    concurrent_jobs: int = 2
    max_video_duration_seconds: int = 300  # 5 minutes
    max_resolution: str = "1080p"
    priority_queue: bool = False
    custom_models: bool = False
    webhooks: bool = False
    sso: bool = False
    audit_logs: bool = False


TIER_LIMITS = {
    TenantTier.FREE: TenantLimits(
        gpu_seconds_per_month=600,      # 10 min
        storage_gb=5,
        api_calls_per_day=100,
        concurrent_jobs=1,
        max_video_duration_seconds=60,
        max_resolution="720p",
    ),
    TenantTier.STARTER: TenantLimits(
        gpu_seconds_per_month=7200,     # 2 hours
        storage_gb=50,
        api_calls_per_day=10000,
        concurrent_jobs=3,
        max_video_duration_seconds=600,
        max_resolution="1080p",
        priority_queue=True,
        webhooks=True,
    ),
    TenantTier.PROFESSIONAL: TenantLimits(
        gpu_seconds_per_month=86400,    # 24 hours
        storage_gb=500,
        api_calls_per_day=100000,
        concurrent_jobs=10,
        max_video_duration_seconds=3600,
        max_resolution="4k",
        priority_queue=True,
        custom_models=True,
        webhooks=True,
        audit_logs=True,
    ),
    TenantTier.ENTERPRISE: TenantLimits(
        gpu_seconds_per_month=604800,   # 1 week
        storage_gb=10000,
        api_calls_per_day=1000000,
        concurrent_jobs=50,
        max_video_duration_seconds=7200,
        max_resolution="8k",
        priority_queue=True,
        custom_models=True,
        webhooks=True,
        sso=True,
        audit_logs=True,
    ),
}


@dataclass
class Tenant:
    id: str
    name: str
    tier: TenantTier
    owner_id: str
    created_at: datetime = field(default_factory=datetime.now)
    updated_at: datetime = field(default_factory=datetime.now)
    is_active: bool = True
    settings: Dict = field(default_factory=dict)
    custom_limits: Optional[TenantLimits] = None
    
    # Usage tracking
    gpu_seconds_used: int = 0
    storage_used_gb: float = 0.0
    api_calls_today: int = 0
    api_calls_reset: datetime = field(default_factory=datetime.now)
    active_jobs: int = 0
    
    # Billing
    billing_email: Optional[str] = None
    payment_method_id: Optional[str] = None
    subscription_id: Optional[str] = None
    trial_ends_at: Optional[datetime] = None


@dataclass
class TenantUsage:
    tenant_id: str
    period_start: datetime
    period_end: datetime
    gpu_seconds: int = 0
    storage_gb_hours: float = 0.0
    api_calls: int = 0
    jobs_completed: int = 0
    jobs_failed: int = 0
    total_processing_time: float = 0.0
    breakdown: Dict[str, int] = field(default_factory=dict)


class QuotaExceeded(Exception):
    """Raised when tenant exceeds quota"""
    def __init__(self, resource: ResourceType, limit: int, used: int):
        self.resource = resource
        self.limit = limit
        self.used = used
        super().__init__(f"Quota exceeded for {resource.value}: {used}/{limit}")


class TenantManager:
    """Multi-tenant management"""
    
    def __init__(self):
        self._tenants: Dict[str, Tenant] = {}
        self._tenant_by_owner: Dict[str, str] = {}
        self._usage_cache: Dict[str, TenantUsage] = {}
    
    def create_tenant(
        self,
        name: str,
        owner_id: str,
        tier: TenantTier = TenantTier.FREE,
        custom_limits: Optional[TenantLimits] = None,
    ) -> Tenant:
        tenant_id = str(uuid.uuid4())
        tenant = Tenant(
            id=tenant_id,
            name=name,
            tier=tier,
            owner_id=owner_id,
            custom_limits=custom_limits,
        )
        self._tenants[tenant_id] = tenant
        self._tenant_by_owner[owner_id] = tenant_id
        logger.info("Tenant created", tenant_id=tenant_id, name=name, tier=tier.value)
        return tenant
    
    def get_tenant(self, tenant_id: str) -> Optional[Tenant]:
        return self._tenants.get(tenant_id)
    
    def get_tenant_by_owner(self, owner_id: str) -> Optional[Tenant]:
        tenant_id = self._tenant_by_owner.get(owner_id)
        if tenant_id:
            return self._tenants.get(tenant_id)
        return None
    
    def get_tenant_limits(self, tenant: Tenant) -> TenantLimits:
        if tenant.custom_limits:
            return tenant.custom_limits
        return TIER_LIMITS.get(tenant.tier, TIER_LIMITS[TenantTier.FREE])
    
    def check_quota(self, tenant: Tenant, resource: ResourceType, amount: int = 1) -> bool:
        """Check if tenant has quota for resource"""
        limits = self.get_tenant_limits(tenant)
        
        if resource == ResourceType.GPU_SECONDS:
            return tenant.gpu_seconds_used + amount <= limits.gpu_seconds_per_month
        elif resource == ResourceType.STORAGE_GB:
            return tenant.storage_used_gb + amount <= limits.storage_gb
        elif resource == ResourceType.API_CALLS:
            self._reset_daily_calls(tenant)
            return tenant.api_calls_today + amount <= limits.api_calls_per_day
        elif resource == ResourceType.CONCURRENT_JOBS:
            return tenant.active_jobs + amount <= limits.concurrent_jobs
        elif resource == ResourceType.MAX_VIDEO_DURATION:
            return amount <= limits.max_video_duration_seconds
        elif resource == ResourceType.MAX_RESOLUTION:
            return self._check_resolution_limit(limits.max_resolution, amount)
        elif resource in (ResourceType.PRIORITY_QUEUE, ResourceType.CUSTOM_MODELS, 
                          ResourceType.WEBHOOKS, ResourceType.SSO, ResourceType.AUDIT_LOGS):
            return getattr(limits, resource.value.lower().replace("_", ""))
        
        return True
    
    def consume_quota(self, tenant: Tenant, resource: ResourceType, amount: int = 1) -> None:
        """Consume quota for resource"""
        if not self.check_quota(tenant, resource, amount):
            limits = self.get_tenant_limits(tenant)
            current = getattr(tenant, self._resource_to_attr(resource), 0)
            raise QuotaExceeded(resource, getattr(limits, self._resource_to_attr(resource)), current)
        
        if resource == ResourceType.GPU_SECONDS:
            tenant.gpu_seconds_used += amount
        elif resource == ResourceType.STORAGE_GB:
            tenant.storage_used_gb += amount
        elif resource == ResourceType.API_CALLS:
            self._reset_daily_calls(tenant)
            tenant.api_calls_today += amount
        elif resource == ResourceType.CONCURRENT_JOBS:
            tenant.active_jobs += amount
        
        tenant.updated_at = datetime.now()
    
    def release_quota(self, tenant: Tenant, resource: ResourceType, amount: int = 1) -> None:
        """Release quota after job completion"""
        if resource == ResourceType.CONCURRENT_JOBS:
            tenant.active_jobs = max(0, tenant.active_jobs - amount)
        tenant.updated_at = datetime.now()
    
    def _resource_to_attr(self, resource: ResourceType) -> str:
        mapping = {
            ResourceType.GPU_SECONDS: "gpu_seconds_per_month",
            ResourceType.STORAGE_GB: "storage_gb",
            ResourceType.API_CALLS: "api_calls_per_day",
            ResourceType.CONCURRENT_JOBS: "concurrent_jobs",
            ResourceType.MAX_VIDEO_DURATION: "max_video_duration_seconds",
        }
        return mapping.get(resource, "")
    
    def _reset_daily_calls(self, tenant: Tenant) -> None:
        now = datetime.now()
        if (now - tenant.api_calls_reset).days >= 1:
            tenant.api_calls_today = 0
            tenant.api_calls_reset = now
    
    def _check_resolution_limit(self, limit: str, requested: int) -> bool:
        """Check if requested resolution is within limit"""
        resolution_map = {
            "720p": 1280 * 720,
            "1080p": 1920 * 1080,
            "4k": 3840 * 2160,
            "8k": 7680 * 4320,
        }
        limit_pixels = resolution_map.get(limit, 1920 * 1080)
        return requested <= limit_pixels
    
    def record_usage(
        self,
        tenant_id: str,
        gpu_seconds: int = 0,
        storage_gb_hours: float = 0.0,
        api_calls: int = 1,
        job_completed: bool = True,
        processing_time: float = 0.0,
        algorithm: str = "",
    ) -> None:
        """Record usage for billing/analytics"""
        tenant = self._tenants.get(tenant_id)
        if not tenant:
            return
        
        self.consume_quota(tenant, ResourceType.GPU_SECONDS, gpu_seconds)
        self.consume_quota(tenant, ResourceType.API_CALLS, api_calls)
        
        # Update usage cache
        today = datetime.now().replace(hour=0, minute=0, second=0, microsecond=0)
        period_start = today - timedelta(days=today.day - 1)
        period_end = period_start + timedelta(days=32)
        period_end = period_end.replace(day=1) - timedelta(seconds=1)
        
        key = f"{tenant_id}:{period_start.isoformat()}"
        usage = self._usage_cache.get(key)
        if not usage:
            usage = TenantUsage(
                tenant_id=tenant_id,
                period_start=period_start,
                period_end=period_end,
            )
            self._usage_cache[key] = usage
        
        usage.gpu_seconds += gpu_seconds
        usage.storage_gb_hours += storage_gb_hours
        usage.api_calls += api_calls
        usage.total_processing_time += processing_time
        
        if job_completed:
            usage.jobs_completed += 1
        else:
            usage.jobs_failed += 1
        
        if algorithm:
            usage.breakdown[algorithm] = usage.breakdown.get(algorithm, 0) + 1
    
    def get_usage_report(self, tenant_id: str, days: int = 30) -> List[TenantUsage]:
        """Get usage report for tenant"""
        tenant = self._tenants.get(tenant_id)
        if not tenant:
            return []
        
        cutoff = datetime.now() - timedelta(days=days)
        return [
            u for u in self._usage_cache.values()
            if u.tenant_id == tenant_id and u.period_end >= cutoff
        ]
    
    def upgrade_tenant(self, tenant_id: str, new_tier: TenantTier) -> Optional[Tenant]:
        tenant = self._tenants.get(tenant_id)
        if tenant:
            old_tier = tenant.tier
            tenant.tier = new_tier
            tenant.updated_at = datetime.now()
            logger.info("Tenant upgraded", tenant_id=tenant_id, 
                       old_tier=old_tier.value, new_tier=new_tier.value)
        return tenant
    
    def suspend_tenant(self, tenant_id: str) -> bool:
        tenant = self._tenants.get(tenant_id)
        if tenant:
            tenant.is_active = False
            tenant.updated_at = datetime.now()
            return True
        return False
    
    def list_tenants(self, active_only: bool = True) -> List[Tenant]:
        tenants = list(self._tenants.values())
        if active_only:
            tenants = [t for t in tenants if t.is_active]
        return sorted(tenants, key=lambda t: t.created_at, reverse=True)


class TenantMiddleware:
    """FastAPI middleware for tenant resolution"""
    
    def __init__(self, tenant_manager: TenantManager):
        self.tenant_manager = tenant_manager
    
    async def resolve_tenant(self, api_key: str) -> Optional[Tenant]:
        """Resolve tenant from API key"""
        # In production, look up API key in database
        # For now, use simple mapping
        return self.tenant_manager.get_tenant(api_key)
    
    async def check_limits(
        self,
        tenant: Tenant,
        video_duration: float,
        resolution: tuple[int, int],
        priority: bool = False,
    ) -> None:
        """Check all limits for a job request"""
        limits = self.tenant_manager.get_tenant_limits(tenant)
        
        # Check video duration
        if video_duration > limits.max_video_duration_seconds:
            raise QuotaExceeded(
                ResourceType.MAX_VIDEO_DURATION,
                limits.max_video_duration_seconds,
                int(video_duration),
            )
        
        # Check resolution
        pixels = resolution[0] * resolution[1]
        if not self.tenant_manager.check_quota(tenant, ResourceType.MAX_RESOLUTION, pixels):
            raise QuotaExceeded(
                ResourceType.MAX_RESOLUTION,
                pixels,
                pixels,
            )
        
        # Check priority queue access
        if priority and not limits.priority_queue:
            raise QuotaExceeded(
                ResourceType.PRIORITY_QUEUE,
                1,
                0,
            )
        
        # Check concurrent jobs
        if not self.tenant_manager.check_quota(tenant, ResourceType.CONCURRENT_JOBS):
            raise QuotaExceeded(
                ResourceType.CONCURRENT_JOBS,
                limits.concurrent_jobs,
                tenant.active_jobs,
            )


# Global tenant manager
tenant_manager = TenantManager()

# Create default tenant for backwards compatibility
default_tenant = tenant_manager.create_tenant(
    name="Default",
    owner_id="system",
    tier=TenantTier.ENTERPRISE,
)