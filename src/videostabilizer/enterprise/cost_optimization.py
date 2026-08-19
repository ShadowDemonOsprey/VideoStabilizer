from __future__ import annotations

import asyncio
import random
from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from datetime import datetime, timedelta
from enum import Enum
from typing import Any, Dict, List, Optional, Set, Callable
from collections import defaultdict

from videostabilizer.config.settings import settings
from videostabilizer.utils.logging import get_logger

logger = get_logger(__name__)


class InstanceType(str, Enum):
    ON_DEMAND = "on_demand"
    SPOT = "spot"
    RESERVED = "reserved"
    SAVINGS_PLAN = "savings_plan"


class CloudProvider(str, Enum):
    AWS = "aws"
    GCP = "gcp"
    AZURE = "azure"
    ORACLE = "oracle"
    HETZNER = "hetzner"


class GPUType(str, Enum):
    H100 = "h100"
    A100_80GB = "a100_80gb"
    A100_40GB = "a100_40gb"
    A10G = "a10g"
    V100 = "v100"
    T4 = "t4"
    L4 = "l4"
    RTX_4090 = "rtx_4090"
    RTX_3090 = "rtx_3090"


@dataclass
class InstancePrice:
    provider: CloudProvider
    region: str
    instance_type: InstanceType
    gpu_type: GPUType
    gpu_count: int
    cpu_cores: int
    memory_gb: int
    price_per_hour: float
    currency: str = "USD"
    
    # Spot specific
    spot_max_price: Optional[float] = None
    interruption_rate: float = 0.0  # 0-1
    
    # Reserved specific
    reservation_term: Optional[str] = None  # 1yr, 3yr
    payment_option: Optional[str] = None  # all_upfront, partial_upfront, no_upfront


@dataclass
class WorkloadProfile:
    name: str
    min_gpus: int
    max_gpus: int
    preferred_gpu_types: List[GPUType]
    max_price_per_hour: float
    spot_tolerance: float  # 0-1, how much interruption is acceptable
    min_cpu_cores: int = 8
    min_memory_gb: int = 32
    required_regions: List[str] = field(default_factory=list)
    excluded_providers: List[CloudProvider] = field(default_factory=list)
    required_instance_types: List[InstanceType] = field(default_factory=list)
    
    # Scheduling
    can_preempt: bool = True
    max_queue_time_minutes: int = 30
    priority: int = 0  # Higher = more important


@dataclass
class ClusterNode:
    id: str
    provider: CloudProvider
    region: str
    instance_type: InstanceType
    gpu_type: GPUType
    gpu_count: int
    cpu_cores: int
    memory_gb: int
    price_per_hour: float
    
    # Status
    status: str = "pending"  # pending, running, stopping, stopped, error
    workload_id: Optional[str] = None
    created_at: datetime = field(default_factory=datetime.now)
    started_at: Optional[datetime] = None
    stopped_at: Optional[datetime] = None
    
    # Spot
    spot_instance_id: Optional[str] = None
    interruption_notice: Optional[datetime] = None
    
    # Metadata
    labels: Dict[str, str] = field(default_factory=dict)
    taints: List[str] = field(default_factory=list)


class PriceProvider(ABC):
    """Abstract price data provider"""
    
    @abstractmethod
    async def get_prices(
        self,
        gpu_type: GPUType,
        regions: List[str],
        instance_types: List[InstanceType],
    ) -> List[InstancePrice]:
        pass
    
    @abstractmethod
    async def get_spot_price_history(
        self,
        gpu_type: GPUType,
        region: str,
        hours: int = 24,
    ) -> List[Dict]:
        pass


class AWSPricingProvider(PriceProvider):
    """AWS pricing via API or static data"""
    
    def __init__(self):
        # In production, use AWS Price List API
        # For now, use approximate pricing
        self._prices = {
            (GPUType.H100, "us-east-1", InstanceType.ON_DEMAND): 30.00,
            (GPUType.H100, "us-east-1", InstanceType.SPOT): 9.00,
            (GPUType.A100_80GB, "us-east-1", InstanceType.ON_DEMAND): 15.00,
            (GPUType.A100_80GB, "us-east-1", InstanceType.SPOT): 4.50,
            (GPUType.A100_40GB, "us-east-1", InstanceType.ON_DEMAND): 10.00,
            (GPUType.A100_40GB, "us-east-1", InstanceType.SPOT): 3.00,
            (GPUType.A10G, "us-east-1", InstanceType.ON_DEMAND): 4.50,
            (GPUType.A10G, "us-east-1", InstanceType.SPOT): 1.35,
            (GPUType.V100, "us-east-1", InstanceType.ON_DEMAND): 3.00,
            (GPUType.V100, "us-east-1", InstanceType.SPOT): 0.90,
            (GPUType.T4, "us-east-1", InstanceType.ON_DEMAND): 0.53,
            (GPUType.T4, "us-east-1", InstanceType.SPOT): 0.16,
            (GPUType.L4, "us-east-1", InstanceType.ON_DEMAND): 0.75,
            (GPUType.L4, "us-east-1", InstanceType.SPOT): 0.22,
        }
    
    async def get_prices(
        self,
        gpu_type: GPUType,
        regions: List[str],
        instance_types: List[InstanceType],
    ) -> List[InstancePrice]:
        prices = []
        base_region = regions[0] if regions else "us-east-1"
        
        for region in regions:
            for itype in instance_types:
                key = (gpu_type, region, itype)
                price = self._prices.get(key)
                if price is None and region != base_region:
                    # Try base region price
                    key = (gpu_type, base_region, itype)
                    price = self._prices.get(key)
                    if price:
                        price *= 1.1  # Assume 10% markup for other regions
                
                if price:
                    prices.append(InstancePrice(
                        provider=CloudProvider.AWS,
                        region=region,
                        instance_type=itype,
                        gpu_type=gpu_type,
                        gpu_count=1,
                        cpu_cores=16,
                        memory_gb=64,
                        price_per_hour=price,
                        spot_max_price=price * 0.3 if itype == InstanceType.SPOT else None,
                        interruption_rate=0.05 if itype == InstanceType.SPOT else 0.0,
                    ))
        
        return prices
    
    async def get_spot_price_history(
        self,
        gpu_type: GPUType,
        region: str,
        hours: int = 24,
    ) -> List[Dict]:
        # Simulated spot price history
        base = self._prices.get((gpu_type, region, InstanceType.ON_DEMAND), 10.0)
        return [
            {"timestamp": (datetime.now() - timedelta(hours=i)).isoformat(), "price": base * 0.3 * (0.8 + 0.4 * random.random())}
            for i in range(hours)
        ]


class GCPPricingProvider(PriceProvider):
    """GCP pricing"""
    
    def __init__(self):
        self._prices = {
            (GPUType.H100, "us-central1", InstanceType.ON_DEMAND): 28.00,
            (GPUType.H100, "us-central1", InstanceType.SPOT): 8.40,
            (GPUType.A100_80GB, "us-central1", InstanceType.ON_DEMAND): 14.00,
            (GPUType.A100_80GB, "us-central1", InstanceType.SPOT): 4.20,
            (GPUType.A100_40GB, "us-central1", InstanceType.ON_DEMAND): 9.50,
            (GPUType.A100_40GB, "us-central1", InstanceType.SPOT): 2.85,
            (GPUType.V100, "us-central1", InstanceType.ON_DEMAND): 2.50,
            (GPUType.V100, "us-central1", InstanceType.SPOT): 0.75,
            (GPUType.T4, "us-central1", InstanceType.ON_DEMAND): 0.35,
            (GPUType.T4, "us-central1", InstanceType.SPOT): 0.10,
            (GPUType.L4, "us-central1", InstanceType.ON_DEMAND): 0.60,
            (GPUType.L4, "us-central1", InstanceType.SPOT): 0.18,
        }
    
    async def get_prices(
        self,
        gpu_type: GPUType,
        regions: List[str],
        instance_types: List[InstanceType],
    ) -> List[InstancePrice]:
        prices = []
        base_region = regions[0] if regions else "us-central1"
        
        for region in regions:
            for itype in instance_types:
                key = (gpu_type, region, itype)
                price = self._prices.get(key)
                if price is None and region != base_region:
                    key = (gpu_type, base_region, itype)
                    price = self._prices.get(key)
                    if price:
                        price *= 1.1
                
                if price:
                    prices.append(InstancePrice(
                        provider=CloudProvider.GCP,
                        region=region,
                        instance_type=itype,
                        gpu_type=gpu_type,
                        gpu_count=1,
                        cpu_cores=16,
                        memory_gb=64,
                        price_per_hour=price,
                        spot_max_price=price * 0.3 if itype == InstanceType.SPOT else None,
                        interruption_rate=0.03 if itype == InstanceType.SPOT else 0.0,
                    ))
        
        return prices
    
    async def get_spot_price_history(
        self,
        gpu_type: GPUType,
        region: str,
        hours: int = 24,
    ) -> List[Dict]:
        base = self._prices.get((gpu_type, region, InstanceType.ON_DEMAND), 10.0)
        return [
            {"timestamp": (datetime.now() - timedelta(hours=i)).isoformat(), "price": base * 0.3 * (0.85 + 0.3 * random.random())}
            for i in range(hours)
        ]


class AzurePricingProvider(PriceProvider):
    """Azure pricing"""
    
    def __init__(self):
        self._prices = {
            (GPUType.H100, "eastus", InstanceType.ON_DEMAND): 32.00,
            (GPUType.H100, "eastus", InstanceType.SPOT): 9.60,
            (GPUType.A100_80GB, "eastus", InstanceType.ON_DEMAND): 16.00,
            (GPUType.A100_80GB, "eastus", InstanceType.SPOT): 4.80,
            (GPUType.V100, "eastus", InstanceType.ON_DEMAND): 3.50,
            (GPUType.V100, "eastus", InstanceType.SPOT): 1.05,
            (GPUType.T4, "eastus", InstanceType.ON_DEMAND): 0.60,
            (GPUType.T4, "eastus", InstanceType.SPOT): 0.18,
        }
    
    async def get_prices(
        self,
        gpu_type: GPUType,
        regions: List[str],
        instance_types: List[InstanceType],
    ) -> List[InstancePrice]:
        prices = []
        base_region = regions[0] if regions else "eastus"
        
        for region in regions:
            for itype in instance_types:
                key = (gpu_type, region, itype)
                price = self._prices.get(key)
                if price is None and region != base_region:
                    key = (gpu_type, base_region, itype)
                    price = self._prices.get(key)
                    if price:
                        price *= 1.1
                
                if price:
                    prices.append(InstancePrice(
                        provider=CloudProvider.AZURE,
                        region=region,
                        instance_type=itype,
                        gpu_type=gpu_type,
                        gpu_count=1,
                        cpu_cores=16,
                        memory_gb=64,
                        price_per_hour=price,
                        spot_max_price=price * 0.3 if itype == InstanceType.SPOT else None,
                        interruption_rate=0.04 if itype == InstanceType.SPOT else 0.0,
                    ))
        
        return prices
    
    async def get_spot_price_history(
        self,
        gpu_type: GPUType,
        region: str,
        hours: int = 24,
    ) -> List[Dict]:
        base = self._prices.get((gpu_type, region, InstanceType.ON_DEMAND), 10.0)
        return [
            {"timestamp": (datetime.now() - timedelta(hours=i)).isoformat(), "price": base * 0.3 * (0.8 + 0.4 * random.random())}
            for i in range(hours)
        ]


class CostOptimizer:
    """Optimizes GPU cluster costs"""
    
    def __init__(self):
        self.providers: Dict[CloudProvider, PriceProvider] = {
            CloudProvider.AWS: AWSPricingProvider(),
            CloudProvider.GCP: GCPPricingProvider(),
            CloudProvider.AZURE: AzurePricingProvider(),
        }
        self.active_nodes: Dict[str, ClusterNode] = {}
        self.workload_profiles: Dict[str, WorkloadProfile] = {}
        self.optimization_policies: Dict[str, Dict] = {}
    
    def register_workload(self, profile: WorkloadProfile):
        self.workload_profiles[profile.name] = profile
    
    async def find_optimal_instances(
        self,
        workload_name: str,
        count: int = 1,
    ) -> List[InstancePrice]:
        """Find optimal instances for workload"""
        profile = self.workload_profiles.get(workload_name)
        if not profile:
            raise ValueError(f"Workload profile not found: {workload_name}")
        
        all_prices = []
        
        for provider in CloudProvider:
            if provider in profile.excluded_providers:
                continue
            
            price_provider = self.providers.get(provider)
            if not price_provider:
                continue
            
            for gpu_type in profile.preferred_gpu_types:
                prices = await price_provider.get_prices(
                    gpu_type,
                    profile.required_regions or ["us-east-1"],
                    profile.required_instance_types or [InstanceType.ON_DEMAND, InstanceType.SPOT],
                )
                
                for price in prices:
                    # Filter by requirements
                    if price.price_per_hour > profile.max_price_per_hour:
                        continue
                    if price.interruption_rate > profile.spot_tolerance:
                        continue
                    if price.gpu_count < profile.min_gpus:
                        continue
                    if price.cpu_cores < profile.min_cpu_cores:
                        continue
                    if price.memory_gb < profile.min_memory_gb:
                        continue
                    
                    all_prices.append(price)
        
        # Sort by cost-effectiveness
        all_prices.sort(key=lambda p: p.price_per_hour / p.gpu_count)
        
        return all_prices[:count]
    
    async def estimate_monthly_cost(
        self,
        workload_name: str,
        hours_per_month: int = 720,
    ) -> Dict:
        """Estimate monthly cost for workload"""
        profile = self.workload_profiles.get(workload_name)
        if not profile:
            raise ValueError(f"Workload profile not found: {workload_name}")
        
        prices = await self.find_optimal_instances(workload_name, profile.max_gpus)
        
        if not prices:
            return {"error": "No suitable instances found"}
        
        # Use cheapest option
        best_price = prices[0]
        gpus_needed = min(profile.max_gpus, max(profile.min_gpus, 1))
        instances_needed = (gpus_needed + best_price.gpu_count - 1) // best_price.gpu_count
        
        hourly_cost = best_price.price_per_hour * instances_needed
        monthly_cost = hourly_cost * hours_per_month
        
        return {
            "workload": workload_name,
            "recommended_instance": {
                "provider": best_price.provider.value,
                "region": best_price.region,
                "instance_type": best_price.instance_type.value,
                "gpu_type": best_price.gpu_type.value,
                "price_per_hour": best_price.price_per_hour,
            },
            "instances_needed": instances_needed,
            "total_gpus": instances_needed * best_price.gpu_count,
            "hourly_cost": hourly_cost,
            "monthly_cost": monthly_cost,
            "annual_cost": monthly_cost * 12,
            "spot_savings": (
                (best_price.price_per_hour / 0.3 - best_price.price_per_hour) * instances_needed * hours_per_month
                if best_price.instance_type == InstanceType.SPOT else 0
            ),
        }
    
    async def optimize_active_cluster(self) -> List[Dict]:
        """Optimize currently running cluster"""
        recommendations = []
        
        for node_id, node in self.active_nodes.items():
            if node.status != "running":
                continue
            
            # Check if node is underutilized
            # In production, would check actual GPU utilization
            
            # Check for cheaper alternatives
            prices = await self.find_optimal_instances("default", 1)
            if prices and prices[0].price_per_hour < node.price_per_hour * 0.9:
                savings = (node.price_per_hour - prices[0].price_per_hour) * 720
                recommendations.append({
                    "node_id": node_id,
                    "current_cost_monthly": node.price_per_hour * 720,
                    "recommended": {
                        "provider": prices[0].provider.value,
                        "region": prices[0].region,
                        "instance_type": prices[0].instance_type.value,
                        "gpu_type": prices[0].gpu_type.value,
                        "price_per_hour": prices[0].price_per_hour,
                    },
                    "monthly_savings": savings,
                })
        
        return recommendations


class SpotInstanceManager:
    """Manages spot instance lifecycle"""
    
    def __init__(self, cost_optimizer: CostOptimizer):
        self.cost_optimizer = cost_optimizer
        self.interruption_handlers: List[Callable] = []
        self._monitoring_task: Optional[asyncio.Task] = None
    
    def register_interruption_handler(self, handler: Callable):
        self.interruption_handlers.append(handler)
    
    async def start_monitoring(self, interval_seconds: int = 60):
        """Start spot interruption monitoring"""
        self._monitoring_task = asyncio.create_task(self._monitor_loop(interval_seconds))
    
    async def stop_monitoring(self):
        if self._monitoring_task:
            self._monitoring_task.cancel()
            try:
                await self._monitoring_task
            except asyncio.CancelledError:
                pass
    
    async def _monitor_loop(self, interval: int):
        while True:
            await asyncio.sleep(interval)
            
            for node_id, node in self.cost_optimizer.active_nodes.items():
                if node.instance_type != InstanceType.SPOT:
                    continue
                
                # Check for interruption notice (provider-specific)
                # In production, would query provider metadata service
                await self._check_interruption(node)
    
    async def _check_interruption(self, node: ClusterNode):
        """Check if spot instance is about to be interrupted"""
        # Simulated - in production, check provider metadata
        # AWS: http://169.254.169.254/latest/meta-data/spot/termination-time
        # GCP: metadata.google.internal/computeMetadata/v1/instance/preempted
        # Azure: http://169.254.169.254/metadata/scheduledevents
        
        # Simulate 5% chance of interruption per check
        if random.random() < 0.05:
            node.interruption_notice = datetime.now() + timedelta(minutes=2)
            logger.warning("Spot interruption detected", node_id=node.id)
            
            # Trigger handlers
            for handler in self.interruption_handlers:
                try:
                    await handler(node)
                except Exception as e:
                    logger.error("Interruption handler failed", error=str(e))
    
    async def handle_interruption(self, node: ClusterNode):
        """Handle spot instance interruption"""
        logger.info("Handling spot interruption", node_id=node.id)
        
        # Graceful shutdown
        node.status = "stopping"
        
        # Drain workloads
        if node.workload_id:
            # In production, would reschedule workload
            logger.info("Rescheduling workload", workload_id=node.workload_id)
        
        # Find replacement
        prices = await self.cost_optimizer.find_optimal_instances("default", 1)
        if prices:
            # Provision replacement
            logger.info("Provisioning replacement instance")
        
        node.status = "stopped"
        node.stopped_at = datetime.now()


class MultiRegionDeployment:
    """Manages multi-region deployments"""
    
    def __init__(self, cost_optimizer: CostOptimizer):
        self.cost_optimizer = cost_optimizer
        self.regions: Dict[str, Dict] = {}
        self.traffic_weights: Dict[str, float] = {}
        self.health_checks: Dict[str, Callable] = {}
    
    def register_region(
        self,
        region: str,
        provider: CloudProvider,
        capacity_gpus: int,
        endpoint: str,
        health_check: Callable,
        weight: float = 1.0,
    ):
        self.regions[region] = {
            "provider": provider,
            "capacity_gpus": capacity_gpus,
            "endpoint": endpoint,
            "available_gpus": capacity_gpus,
        }
        self.traffic_weights[region] = weight
        self.health_checks[region] = health_check
    
    async def get_optimal_region(
        self,
        required_gpus: int,
        latency_sensitive: bool = True,
    ) -> Optional[str]:
        """Get optimal region for workload"""
        healthy_regions = []
        
        for region, info in self.regions.items():
            if info["available_gpus"] >= required_gpus:
                # Health check
                health_check = self.health_checks.get(region)
                if health_check:
                    try:
                        healthy = await health_check(info["endpoint"])
                        if not healthy:
                            continue
                    except Exception:
                        continue
                
                healthy_regions.append(region)
        
        if not healthy_regions:
            return None
        
        if latency_sensitive:
            # Return region with lowest latency (would measure in production)
            return healthy_regions[0]
        
        # Weighted random selection
        total_weight = sum(self.traffic_weights.get(r, 1.0) for r in healthy_regions)
        r = random.random() * total_weight
        
        cumulative = 0
        for region in healthy_regions:
            cumulative += self.traffic_weights.get(region, 1.0)
            if r <= cumulative:
                return region
        
        return healthy_regions[0]
    
    async def allocate_capacity(self, region: str, gpus: int) -> bool:
        """Allocate GPU capacity in region"""
        if region not in self.regions:
            return False
        
        if self.regions[region]["available_gpus"] >= gpus:
            self.regions[region]["available_gpus"] -= gpus
            return True
        
        return False
    
    async def release_capacity(self, region: str, gpus: int):
        """Release GPU capacity in region"""
        if region in self.regions:
            self.regions[region]["available_gpus"] += gpus
            self.regions[region]["available_gpus"] = min(
                self.regions[region]["available_gpus"],
                self.regions[region]["capacity_gpus"]
            )
    
    def get_region_status(self) -> Dict[str, Dict]:
        return {
            region: {
                **info,
                "utilization": 1.0 - (info["available_gpus"] / info["capacity_gpus"]),
                "weight": self.traffic_weights.get(region, 1.0),
            }
            for region, info in self.regions.items()
        }


class CostAnalyzer:
    """Analyzes and reports on costs"""
    
    def __init__(self, cost_optimizer: CostOptimizer):
        self.cost_optimizer = cost_optimizer
        self.cost_history: List[Dict] = []
        self.budget_alerts: Dict[str, float] = {}
    
    async def record_usage(
        self,
        workload: str,
        instance: ClusterNode,
        duration_hours: float,
        gpu_utilization: float,
    ):
        """Record usage for cost analysis"""
        cost = instance.price_per_hour * duration_hours
        
        entry = {
            "timestamp": datetime.now().isoformat(),
            "workload": workload,
            "node_id": instance.id,
            "provider": instance.provider.value,
            "region": instance.region,
            "instance_type": instance.instance_type.value,
            "gpu_type": instance.gpu_type.value,
            "duration_hours": duration_hours,
            "cost": cost,
            "gpu_utilization": gpu_utilization,
        }
        
        self.cost_history.append(entry)
        
        # Check budget alerts
        await self._check_budget_alerts(workload, cost)
    
    async def _check_budget_alerts(self, workload: str, cost: float):
        if workload in self.budget_alerts:
            monthly_spent = sum(
                e["cost"] for e in self.cost_history
                if e["workload"] == workload
                and datetime.fromisoformat(e["timestamp"]) > datetime.now() - timedelta(days=30)
            )
            
            if monthly_spent > self.budget_alerts[workload]:
                logger.warning(
                    "Budget alert",
                    workload=workload,
                    spent=monthly_spent,
                    budget=self.budget_alerts[workload],
                )
    
    def set_budget(self, workload: str, monthly_budget: float):
        self.budget_alerts[workload] = monthly_budget
    
    async def generate_report(
        self,
        start_time: datetime,
        end_time: datetime,
        group_by: str = "workload",
    ) -> Dict:
        """Generate cost report"""
        entries = [
            e for e in self.cost_history
            if start_time <= datetime.fromisoformat(e["timestamp"]) <= end_time
        ]
        
        total_cost = sum(e["cost"] for e in entries)
        total_hours = sum(e["duration_hours"] for e in entries)
        
        # Group by specified field
        groups = defaultdict(lambda: {"cost": 0.0, "hours": 0.0, "count": 0})
        
        for entry in entries:
            key = entry.get(group_by, "unknown")
            groups[key]["cost"] += entry["cost"]
            groups[key]["hours"] += entry["duration_hours"]
            groups[key]["count"] += 1
        
        return {
            "period": {
                "start": start_time.isoformat(),
                "end": end_time.isoformat(),
            },
            "total_cost": total_cost,
            "total_gpu_hours": total_hours,
            "average_cost_per_hour": total_cost / total_hours if total_hours > 0 else 0,
            "by_group": dict(groups),
            "recommendations": await self._generate_recommendations(entries),
        }
    
    async def _generate_recommendations(self, entries: List[Dict]) -> List[Dict]:
        """Generate cost optimization recommendations"""
        recommendations = []
        
        # Check for spot instance opportunities
        on_demand_cost = sum(e["cost"] for e in entries if e["instance_type"] == "on_demand")
        spot_cost = sum(e["cost"] for e in entries if e["instance_type"] == "spot")
        
        if on_demand_cost > 0 and spot_cost / (on_demand_cost + spot_cost) < 0.5:
            potential_savings = on_demand_cost * 0.7  # ~70% savings
            recommendations.append({
                "type": "spot_instances",
                "description": "Consider using spot instances for fault-tolerant workloads",
                "potential_monthly_savings": potential_savings,
            })
        
        # Check for right-sizing
        # Would analyze GPU utilization in production
        
        return recommendations


# Global instances
cost_optimizer = CostOptimizer()
spot_manager = SpotInstanceManager(cost_optimizer)
multi_region = MultiRegionDeployment(cost_optimizer)
cost_analyzer = CostAnalyzer(cost_optimizer)


# Default workload profiles
cost_optimizer.register_workload(WorkloadProfile(
    name="video_stabilization",
    min_gpus=1,
    max_gpus=8,
    preferred_gpu_types=[GPUType.A100_80GB, GPUType.A100_40GB, GPUType.A10G],
    max_price_per_hour=15.00,
    spot_tolerance=0.05,
    min_cpu_cores=16,
    min_memory_gb=64,
    required_regions=["us-east-1", "us-west-2", "eu-west-1"],
    can_preempt=True,
))

cost_optimizer.register_workload(WorkloadProfile(
    name="model_training",
    min_gpus=4,
    max_gpus=64,
    preferred_gpu_types=[GPUType.H100, GPUType.A100_80GB],
    max_price_per_hour=35.00,
    spot_tolerance=0.0,  # No interruption for training
    min_cpu_cores=32,
    min_memory_gb=128,
    required_regions=["us-east-1"],
    required_instance_types=[InstanceType.ON_DEMAND, InstanceType.RESERVED],
    can_preempt=False,
    priority=10,
))

cost_optimizer.register_workload(WorkloadProfile(
    name="realtime_stabilization",
    min_gpus=1,
    max_gpus=4,
    preferred_gpu_types=[GPUType.T4, GPUType.L4, GPUType.A10G],
    max_price_per_hour=5.00,
    spot_tolerance=0.1,
    min_cpu_cores=8,
    min_memory_gb=32,
    required_regions=["us-east-1", "us-west-2", "eu-west-1", "ap-southeast-1"],
    can_preempt=True,
))