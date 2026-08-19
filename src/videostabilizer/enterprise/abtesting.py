from __future__ import annotations

import hashlib
import json
import random
import uuid
from dataclasses import dataclass, field
from datetime import datetime
from enum import Enum
from typing import Dict, List, Optional, Callable, Any
from collections import defaultdict

from videostabilizer.enterprise.multitenancy import tenant_manager, Tenant
from videostabilizer.utils.logging import get_logger

logger = get_logger(__name__)


class ExperimentStatus(str, Enum):
    DRAFT = "draft"
    RUNNING = "running"
    PAUSED = "paused"
    COMPLETED = "completed"
    ARCHIVED = "archived"


class TrafficAllocation(str, Enum):
    FIXED = "fixed"
    GRADUAL = "gradual"
    BAYESIAN = "bayesian"


@dataclass
class ExperimentVariant:
    id: str
    name: str
    description: str
    config: Dict[str, Any]
    traffic_percentage: float
    is_control: bool = False
    
    # Metrics
    impressions: int = 0
    conversions: int = 0
    total_latency_ms: float = 0.0
    total_quality_score: float = 0.0
    errors: int = 0


@dataclass
class Experiment:
    id: str
    name: str
    description: str
    tenant_id: str
    status: ExperimentStatus = ExperimentStatus.DRAFT
    created_at: datetime = field(default_factory=datetime.now)
    started_at: Optional[datetime] = None
    ended_at: Optional[datetime] = None
    
    variants: List[ExperimentVariant] = field(default_factory=list)
    traffic_allocation: TrafficAllocation = TrafficAllocation.FIXED
    
    # Targeting
    target_tenant_tiers: List[str] = field(default_factory=list)
    target_algorithms: List[str] = field(default_factory=list)
    min_sample_size: int = 1000
    confidence_level: float = 0.95
    
    # Results
    winner_variant_id: Optional[str] = None
    statistical_significance: bool = False
    p_value: Optional[float] = None


class ABTestManager:
    """A/B testing framework for stabilization algorithms"""
    
    def __init__(self):
        self.experiments: Dict[str, Experiment] = {}
        self.user_assignments: Dict[str, Dict[str, str]] = defaultdict(dict)  # experiment_id -> user_id -> variant_id
    
    def create_experiment(
        self,
        name: str,
        description: str,
        tenant_id: str,
        variants: List[Dict],
        traffic_allocation: TrafficAllocation = TrafficAllocation.FIXED,
        target_tenant_tiers: Optional[List[str]] = None,
        target_algorithms: Optional[List[str]] = None,
    ) -> Experiment:
        """Create a new A/B experiment"""
        experiment_id = f"exp_{uuid.uuid4().hex[:12]}"
        
        exp_variants = []
        for i, v in enumerate(variants):
            variant = ExperimentVariant(
                id=v.get("id", f"var_{i}"),
                name=v["name"],
                description=v.get("description", ""),
                config=v["config"],
                traffic_percentage=v.get("traffic_percentage", 100.0 / len(variants)),
                is_control=v.get("is_control", i == 0),
            )
            exp_variants.append(variant)
        
        # Validate traffic percentages sum to 100
        total_traffic = sum(v.traffic_percentage for v in exp_variants)
        if abs(total_traffic - 100.0) > 0.01:
            raise ValueError(f"Traffic percentages must sum to 100, got {total_traffic}")
        
        experiment = Experiment(
            id=experiment_id,
            name=name,
            description=description,
            tenant_id=tenant_id,
            variants=exp_variants,
            traffic_allocation=traffic_allocation,
            target_tenant_tiers=target_tenant_tiers or [],
            target_algorithms=target_algorithms or [],
        )
        
        self.experiments[experiment_id] = experiment
        logger.info("Created experiment", experiment_id=experiment_id, name=name)
        return experiment
    
    def get_experiment(self, experiment_id: str) -> Optional[Experiment]:
        return self.experiments.get(experiment_id)
    
    def list_experiments(
        self,
        tenant_id: Optional[str] = None,
        status: Optional[ExperimentStatus] = None,
    ) -> List[Experiment]:
        experiments = list(self.experiments.values())
        
        if tenant_id:
            experiments = [e for e in experiments if e.tenant_id == tenant_id]
        if status:
            experiments = [e for e in experiments if e.status == status]
        
        return sorted(experiments, key=lambda e: e.created_at, reverse=True)
    
    def start_experiment(self, experiment_id: str) -> bool:
        experiment = self.experiments.get(experiment_id)
        if not experiment:
            return False
        
        if experiment.status != ExperimentStatus.DRAFT:
            return False
        
        experiment.status = ExperimentStatus.RUNNING
        experiment.started_at = datetime.now()
        logger.info("Started experiment", experiment_id=experiment_id)
        return True
    
    def pause_experiment(self, experiment_id: str) -> bool:
        experiment = self.experiments.get(experiment_id)
        if not experiment:
            return False
        
        experiment.status = ExperimentStatus.PAUSED
        return True
    
    def complete_experiment(self, experiment_id: str) -> Optional[Experiment]:
        experiment = self.experiments.get(experiment_id)
        if not experiment:
            return None
        
        experiment.status = ExperimentStatus.COMPLETED
        experiment.ended_at = datetime.now()
        
        # Analyze results
        self._analyze_results(experiment)
        
        logger.info("Completed experiment", experiment_id=experiment_id)
        return experiment
    
    def get_variant_for_user(
        self,
        experiment_id: str,
        user_id: str,
        context: Optional[Dict] = None,
    ) -> Optional[ExperimentVariant]:
        """Get variant assignment for user"""
        experiment = self.experiments.get(experiment_id)
        if not experiment or experiment.status != ExperimentStatus.RUNNING:
            return None
        
        # Check targeting
        if context:
            if experiment.target_tenant_tiers:
                tenant = tenant_manager.get_tenant(context.get("tenant_id", ""))
                if tenant and tenant.tier.value not in experiment.target_tenant_tiers:
                    return None
            
            if experiment.target_algorithms:
                if context.get("algorithm") not in experiment.target_algorithms:
                    return None
        
        # Check existing assignment
        if user_id in self.user_assignments[experiment_id]:
            variant_id = self.user_assignments[experiment_id][user_id]
            return next((v for v in experiment.variants if v.id == variant_id), None)
        
        # Assign variant based on traffic allocation
        variant = self._assign_variant(experiment, user_id)
        if variant:
            self.user_assignments[experiment_id][user_id] = variant.id
            variant.impressions += 1
        
        return variant
    
    def _assign_variant(self, experiment: Experiment, user_id: str) -> Optional[ExperimentVariant]:
        """Assign variant using consistent hashing"""
        if experiment.traffic_allocation == TrafficAllocation.FIXED:
            # Consistent hashing
            hash_input = f"{experiment.id}:{user_id}".encode()
            hash_value = int(hashlib.md5(hash_input).hexdigest(), 16)
            percentile = (hash_value % 10000) / 100.0
            
            cumulative = 0.0
            for variant in experiment.variants:
                cumulative += variant.traffic_percentage
                if percentile < cumulative:
                    return variant
            
            return experiment.variants[-1]  # Fallback
        
        elif experiment.traffic_allocation == TrafficAllocation.GRADUAL:
            # Gradual rollout - increase treatment over time
            # Implementation would ramp up non-control variants
            return self._assign_variant_gradual(experiment, user_id)
        
        elif experiment.traffic_allocation == TrafficAllocation.BAYESIAN:
            # Bayesian bandit - allocate more traffic to better variants
            return self._assign_variant_bayesian(experiment, user_id)
        
        return experiment.variants[0]
    
    def _assign_variant_gradual(self, experiment: Experiment, user_id: str) -> ExperimentVariant:
        """Gradual rollout assignment"""
        # Simple implementation: ramp up treatment variants linearly
        days_running = (datetime.now() - experiment.started_at).days if experiment.started_at else 0
        ramp_days = 14
        
        if days_running >= ramp_days:
            return self._assign_variant(experiment, user_id)  # Full allocation
        
        # During ramp, reduce treatment traffic
        ramp_factor = days_running / ramp_days
        control = next((v for v in experiment.variants if v.is_control), experiment.variants[0])
        
        hash_input = f"{experiment.id}:{user_id}".encode()
        hash_value = int(hashlib.md5(hash_input).hexdigest(), 16)
        percentile = (hash_value % 10000) / 100.0
        
        control_traffic = control.traffic_percentage + (100 - control.traffic_percentage) * (1 - ramp_factor)
        
        if percentile < control_traffic:
            return control
        
        # Assign to treatment variants proportionally
        remaining = 100 - control_traffic
        treatment_variants = [v for v in experiment.variants if not v.is_control]
        
        cumulative = control_traffic
        for variant in treatment_variants:
            variant_traffic = (variant.traffic_percentage / sum(v.traffic_percentage for v in treatment_variants)) * remaining
            cumulative += variant_traffic
            if percentile < cumulative:
                return variant
        
        return control
    
    def _assign_variant_bayesian(self, experiment: Experiment, user_id: str) -> ExperimentVariant:
        """Thompson sampling for Bayesian bandit"""
        import numpy as np
        
        # Calculate beta distribution parameters for each variant
        # Alpha = conversions + 1, Beta = impressions - conversions + 1
        best_variant = None
        best_sample = -1
        
        for variant in experiment.variants:
            alpha = variant.conversions + 1
            beta = variant.impressions - variant.conversions + 1
            sample = np.random.beta(alpha, beta)
            
            if sample > best_sample:
                best_sample = sample
                best_variant = variant
        
        return best_variant or experiment.variants[0]
    
    def record_conversion(
        self,
        experiment_id: str,
        user_id: str,
        metric_value: float,
        metric_type: str = "quality",
    ) -> bool:
        """Record a conversion/event for a user"""
        experiment = self.experiments.get(experiment_id)
        if not experiment:
            return False
        
        variant_id = self.user_assignments[experiment_id].get(user_id)
        if not variant_id:
            return False
        
        variant = next((v for v in experiment.variants if v.id == variant_id), None)
        if not variant:
            return False
        
        variant.conversions += 1
        
        if metric_type == "latency":
            variant.total_latency_ms += metric_value
        elif metric_type == "quality":
            variant.total_quality_score += metric_value
        
        return True
    
    def record_error(self, experiment_id: str, user_id: str) -> bool:
        """Record an error for a user"""
        experiment = self.experiments.get(experiment_id)
        if not experiment:
            return False
        
        variant_id = self.user_assignments[experiment_id].get(user_id)
        if not variant_id:
            return False
        
        variant = next((v for v in experiment.variants if v.id == variant_id), None)
        if variant:
            variant.errors += 1
            return True
        
        return False
    
    def _analyze_results(self, experiment: Experiment):
        """Statistical analysis of experiment results"""
        from scipy import stats
        import numpy as np
        
        control = next((v for v in experiment.variants if v.is_control), None)
        if not control:
            return
        
        treatments = [v for v in experiment.variants if not v.is_control]
        if not treatments:
            return
        
        best_treatment = None
        best_p_value = 1.0
        
        for treatment in treatments:
            if control.impressions < experiment.min_sample_size or treatment.impressions < experiment.min_sample_size:
                continue
            
            # Chi-square test for conversion rates
            control_rate = control.conversions / control.impressions
            treatment_rate = treatment.conversions / treatment.impressions
            
            # Two-proportion z-test
            pooled_rate = (control.conversions + treatment.conversions) / (control.impressions + treatment.impressions)
            se = np.sqrt(pooled_rate * (1 - pooled_rate) * (1/control.impressions + 1/treatment.impressions))
            z = (treatment_rate - control_rate) / se if se > 0 else 0
            p_value = 2 * (1 - stats.norm.cdf(abs(z)))
            
            if p_value < best_p_value:
                best_p_value = p_value
                best_treatment = treatment
        
        if best_treatment and best_p_value < (1 - experiment.confidence_level):
            experiment.winner_variant_id = best_treatment.id
            experiment.statistical_significance = True
            experiment.p_value = best_p_value
            logger.info(
                "Experiment winner found",
                experiment_id=experiment.id,
                winner=best_treatment.id,
                p_value=best_p_value,
            )
    
    def get_experiment_results(self, experiment_id: str) -> Optional[Dict]:
        """Get detailed experiment results"""
        experiment = self.experiments.get(experiment_id)
        if not experiment:
            return None
        
        results = {
            "experiment_id": experiment.id,
            "name": experiment.name,
            "status": experiment.status.value,
            "variants": [],
        }
        
        for variant in experiment.variants:
            conversion_rate = variant.conversions / variant.impressions if variant.impressions > 0 else 0
            avg_latency = variant.total_latency_ms / variant.conversions if variant.conversions > 0 else 0
            avg_quality = variant.total_quality_score / variant.conversions if variant.conversions > 0 else 0
            error_rate = variant.errors / variant.impressions if variant.impressions > 0 else 0
            
            results["variants"].append({
                "id": variant.id,
                "name": variant.name,
                "is_control": variant.is_control,
                "traffic_percentage": variant.traffic_percentage,
                "impressions": variant.impressions,
                "conversions": variant.conversions,
                "conversion_rate": conversion_rate,
                "avg_latency_ms": avg_latency,
                "avg_quality_score": avg_quality,
                "error_rate": error_rate,
            })
        
        if experiment.winner_variant_id:
            results["winner"] = experiment.winner_variant_id
            results["significant"] = experiment.statistical_significance
            results["p_value"] = experiment.p_value
        
        return results


# Global A/B test manager
ab_test_manager = ABTestManager()


# Context manager for automatic assignment
class ExperimentContext:
    """Context manager for experiment participation"""
    
    def __init__(
        self,
        experiment_id: str,
        user_id: str,
        context: Optional[Dict] = None,
    ):
        self.experiment_id = experiment_id
        self.user_id = user_id
        self.context = context or {}
        self.variant: Optional[ExperimentVariant] = None
    
    def __enter__(self) -> Optional[ExperimentVariant]:
        self.variant = ab_test_manager.get_variant_for_user(
            self.experiment_id, self.user_id, self.context
        )
        return self.variant
    
    def __exit__(self, exc_type, exc_val, exc_tb):
        if exc_type is not None:
            # Record error
            ab_test_manager.record_error(self.experiment_id, self.user_id)
        elif self.variant:
            # Record successful completion
            ab_test_manager.record_conversion(
                self.experiment_id,
                self.user_id,
                metric_value=1.0,
                metric_type="completion",
            )


def run_experiment(
    experiment_id: str,
    user_id: str,
    context: Optional[Dict] = None,
) -> ExperimentContext:
    """Create experiment context"""
    return ExperimentContext(experiment_id, user_id, context)