from __future__ import annotations

import abc
from typing import Optional, Protocol
import numpy as np
from dataclasses import dataclass

from videostabilizer.core.types import VideoMetadata, StabilizationMetrics, AlgorithmType


@dataclass
class StabilizationResult:
    """Result of stabilization processing"""
    frames: list[np.ndarray]  # Stabilized frames
    transformations: list[np.ndarray]  # Transformation matrices per frame
    crop_region: tuple[int, int, int, int]  # x, y, w, h of valid region
    metrics: StabilizationMetrics
    metadata: dict  # Algorithm-specific metadata


class StabilizationAlgorithm(Protocol):
    """Protocol for stabilization algorithms"""
    
    @property
    def algorithm_type(self) -> AlgorithmType:
        ...

    @property
    def name(self) -> str:
        ...

    def estimate_motion(
        self,
        frames: list[np.ndarray],
        **kwargs,
    ) -> list[np.ndarray]:
        """Estimate camera motion between frames.
        Returns: List of transformation matrices (3x3 homography or 2x3 affine)"""
        ...

    def smooth_trajectory(
        self,
        transformations: list[np.ndarray],
        strength: float = 0.8,
        **kwargs,
    ) -> list[np.ndarray]:
        """Smooth the camera trajectory.
        Returns: Smoothed transformation matrices"""
        ...

    def apply_stabilization(
        self,
        frames: list[np.ndarray],
        transformations: list[np.ndarray],
        crop_factor: float = 0.1,
        **kwargs,
    ) -> StabilizationResult:
        """Apply stabilized transformations to frames.
        Returns: Stabilized frames and metadata"""
        ...

    def process(
        self,
        frames: list[np.ndarray],
        strength: float = 0.8,
        crop_factor: float = 0.1,
        rolling_shutter_correction: bool = True,
        **kwargs,
    ) -> StabilizationResult:
        """Full stabilization pipeline"""
        transformations = self.estimate_motion(frames, **kwargs)
        smoothed = self.smooth_trajectory(transformations, strength, **kwargs)
        return self.apply_stabilization(frames, smoothed, crop_factor, **kwargs)


class BaseStabilizationAlgorithm(abc.ABC):
    """Base class for stabilization algorithms"""
    
    def __init__(self, config: Optional[dict] = None):
        self.config = config or {}
        self._initialized = False

    @property
    @abc.abstractmethod
    def algorithm_type(self) -> AlgorithmType:
        pass

    @property
    @abc.abstractmethod
    def name(self) -> str:
        pass

    @abc.abstractmethod
    def initialize(self) -> None:
        """Initialize algorithm (load models, compile kernels, etc.)"""
        pass

    @abc.abstractmethod
    def estimate_motion(
        self,
        frames: list[np.ndarray],
        **kwargs,
    ) -> list[np.ndarray]:
        pass

    @abc.abstractmethod
    def smooth_trajectory(
        self,
        transformations: list[np.ndarray],
        strength: float = 0.8,
        **kwargs,
    ) -> list[np.ndarray]:
        pass

    @abc.abstractmethod
    def apply_stabilization(
        self,
        frames: list[np.ndarray],
        transformations: list[np.ndarray],
        crop_factor: float = 0.1,
        **kwargs,
    ) -> StabilizationResult:
        pass

    def process(
        self,
        frames: list[np.ndarray],
        strength: float = 0.8,
        crop_factor: float = 0.1,
        rolling_shutter_correction: bool = True,
        **kwargs,
    ) -> StabilizationResult:
        if not self._initialized:
            self.initialize()
            self._initialized = True
        
        transformations = self.estimate_motion(frames, **kwargs)
        smoothed = self.smooth_trajectory(transformations, strength, **kwargs)
        return self.apply_stabilization(frames, smoothed, crop_factor, **kwargs)

    def cleanup(self) -> None:
        """Cleanup resources"""
        pass

    def __enter__(self):
        if not self._initialized:
            self.initialize()
            self._initialized = True
        return self

    def __exit__(self, *args):
        self.cleanup()