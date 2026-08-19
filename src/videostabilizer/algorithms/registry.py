from __future__ import annotations

from typing import Optional, Dict, Callable
from videostabilizer.algorithms.base import StabilizationAlgorithm
from videostabilizer.algorithms.traditional import TraditionalStabilizer, create_traditional_stabilizer
from videostabilizer.algorithms.hybrid import HybridStabilizer, create_hybrid_stabilizer
from videostabilizer.algorithms.deep_learning import (
    DLStabilizer,
    create_raft_stabilizer,
    create_stable_net_stabilizer,
)
from videostabilizer.core.types import AlgorithmType
from videostabilizer.utils.logging import get_logger

logger = get_logger(__name__)

# Algorithm registry
_ALGORITHM_FACTORIES: Dict[AlgorithmType, Callable] = {
    AlgorithmType.TRADITIONAL: create_traditional_stabilizer,
    AlgorithmType.HYBRID: create_hybrid_stabilizer,
    AlgorithmType.RAFT: create_raft_stabilizer,
    AlgorithmType.STABLE_NET: create_stable_net_stabilizer,
    AlgorithmType.DIFRINT: create_stable_net_stabilizer,  # Uses same architecture
}


def register_algorithm(
    algorithm_type: AlgorithmType,
    factory: Callable,
) -> None:
    """Register a new algorithm factory"""
    _ALGORITHM_FACTORIES[algorithm_type] = factory
    logger.info("Registered algorithm", algorithm=algorithm_type.value)


def get_algorithm(
    algorithm_type: AlgorithmType,
    config: Optional[dict] = None,
) -> StabilizationAlgorithm:
    """Get algorithm instance by type"""
    factory = _ALGORITHM_FACTORIES.get(algorithm_type)
    if factory is None:
        raise ValueError(f"Unknown algorithm: {algorithm_type}")
    
    logger.info("Creating algorithm", algorithm=algorithm_type.value)
    return factory(config)


def list_algorithms() -> list[AlgorithmType]:
    """List available algorithms"""
    return list(_ALGORITHM_FACTORIES.keys())


def create_default_config(algorithm_type: AlgorithmType) -> dict:
    """Create default config for algorithm"""
    defaults = {
        AlgorithmType.TRADITIONAL: {
            "feature_detector": "ORB",
            "max_features": 2000,
            "match_ratio": 0.75,
            "ransac_threshold": 3.0,
            "smoothing_window": 30,
            "smoothing_method": "gaussian",
        },
        AlgorithmType.HYBRID: {
            "global_method": "traditional",
            "global_config": {
                "feature_detector": "ORB",
                "max_features": 3000,
            },
            "local_method": "raft",
            "local_model_path": None,
            "fusion_weight_global": 0.7,
            "fusion_weight_local": 0.3,
            "rolling_shutter_correction": True,
            "smoothing_method": "gaussian",
            "smoothing_window": 30,
        },
        AlgorithmType.RAFT: {
            "small": False,
        },
        AlgorithmType.STABLE_NET: {},
        AlgorithmType.DIFRINT: {},
    }
    return defaults.get(algorithm_type, {})