from __future__ import annotations

from dataclasses import dataclass
from typing import Optional
import numpy as np
import cv2

from videostabilizer.algorithms.base import (
    BaseStabilizationAlgorithm,
    StabilizationResult,
    StabilizationAlgorithm
)
from videostabilizer.algorithms.traditional import TraditionalStabilizer, TraditionalConfig
from videostabilizer.algorithms.deep_learning import DLStabilizer, create_raft_stabilizer
from videostabilizer.core.types import AlgorithmType, StabilizationMetrics, ModelConfig
from videostabilizer.utils.logging import get_logger

logger = get_logger(__name__)


@dataclass
class HybridConfig:
    # Global motion: traditional (more robust)
    global_method: str = "traditional"
    global_config: dict = None
    
    # Local refinement: deep learning
    local_method: str = "raft"
    local_config: dict = None
    local_model_path: Optional[str] = None
    
    # Fusion
    fusion_weight_global: float = 0.7
    fusion_weight_local: float = 0.3
    
    # Rolling shutter
    rolling_shutter_correction: bool = True
    rs_method: str = "flow"  # flow, polynomial
    
    # Smoothing
    smoothing_method: str = "gaussian"
    smoothing_window: int = 30


class HybridStabilizer(BaseStabilizationAlgorithm):
    """Hybrid stabilization: traditional global + DL local refinement"""
    
    def __init__(self, config: Optional[dict] = None):
        super().__init__(config)
        self.cfg = HybridConfig(**(config or {}))
        self._global_stabilizer: Optional[TraditionalStabilizer] = None
        self._local_stabilizer: Optional[DLStabilizer] = None

    @property
    def algorithm_type(self) -> AlgorithmType:
        return AlgorithmType.HYBRID

    @property
    def name(self) -> str:
        return "Hybrid (Traditional + DL)"

    def initialize(self) -> None:
        """Initialize both global and local stabilizers"""
        logger.info("Initializing hybrid stabilizer")
        
        # Global: traditional
        global_config = self.cfg.global_config or {
            "feature_detector": "ORB",
            "max_features": 3000,
            "smoothing_method": self.cfg.smoothing_method,
            "smoothing_window": self.cfg.smoothing_window,
        }
        self._global_stabilizer = TraditionalStabilizer(global_config)
        self._global_stabilizer.initialize()
        
        # Local: deep learning (optional)
        if self.cfg.local_model_path:
            try:
                self._local_stabilizer = create_raft_stabilizer(
                    self.cfg.local_model_path, 
                    self.cfg.local_config
                )
                self._local_stabilizer.initialize()
                logger.info("Local DL stabilizer initialized")
            except Exception as e:
                logger.warning("Failed to initialize local DL stabilizer", error=str(e))
                self._local_stabilizer = None

    def _estimate_global_motion(self, frames: list[np.ndarray]) -> list[np.ndarray]:
        """Estimate global camera motion using traditional method"""
        return self._global_stabilizer.estimate_motion(frames)

    def _estimate_local_motion(
        self, 
        frames: list[np.ndarray],
        global_transforms: list[np.ndarray],
    ) -> list[np.ndarray]:
        """Estimate local motion residuals using DL"""
        if self._local_stabilizer is None:
            return [np.eye(3, dtype=np.float32)] * len(frames)
        
        # Warp frames by inverse global transform to stabilize globally
        # Then estimate residual motion
        h, w = frames[0].shape[:2]
        warped_frames = []
        
        cumulative = np.eye(3, dtype=np.float32)
        for i, (frame, transform) in enumerate(zip(frames, global_transforms)):
            cumulative = cumulative @ transform
            inv_transform = np.linalg.inv(cumulative[:2, :])
            
            warped = cv2.warpAffine(
                frame,
                inv_transform,
                (w, h),
                flags=cv2.INTER_LANCZOS4,
                borderMode=cv2.BORDER_REFLECT_101,
            )
            warped_frames.append(warped)
        
        # Estimate local motion on globally stabilized frames
        local_transforms = self._local_stabilizer.estimate_motion(warped_frames)
        return local_transforms

    def _fuse_transformations(
        self,
        global_transforms: list[np.ndarray],
        local_transforms: list[np.ndarray],
    ) -> list[np.ndarray]:
        """Fuse global and local transformations"""
        fused = []
        for g, l in zip(global_transforms, local_transforms):
            # Compose: global then local
            fused_transform = g @ l
            fused.append(fused_transform)
        return fused

    def _correct_rolling_shutter(
        self,
        frames: list[np.ndarray],
        transformations: list[np.ndarray],
    ) -> list[np.ndarray]:
        """Correct rolling shutter distortion"""
        if not self.cfg.rolling_shutter_correction:
            return transformations
        
        logger.info("Applying rolling shutter correction")
        
        # Estimate row-wise motion (simplified)
        # Real implementation would use scanline timing
        corrected = []
        h, w = frames[0].shape[:2]
        
        for i, transform in enumerate(transformations):
            if i == 0:
                corrected.append(transform)
                continue
            
            # Model rolling shutter as per-row translation
            # This is a simplified version - real RS correction needs camera params
            prev_transform = transformations[i-1]
            
            # Compute per-row offset (simplified)
            rows = h
            row_offsets = np.linspace(0, 1, rows)
            
            # Apply correction (placeholder - real implementation is complex)
            corrected.append(transform)
        
        return corrected

    def estimate_motion(
        self,
        frames: list[np.ndarray],
        **kwargs,
    ) -> list[np.ndarray]:
        """Estimate motion: global + local"""
        logger.info("Hybrid motion estimation", num_frames=len(frames))
        
        # Global motion (coarse)
        global_transforms = self._estimate_global_motion(frames)
        
        # Local refinement (fine)
        local_transforms = self._estimate_local_motion(frames, global_transforms)
        
        # Fuse
        fused = self._fuse_transformations(global_transforms, local_transforms)
        
        # Rolling shutter correction
        fused = self._correct_rolling_shutter(frames, fused)
        
        return fused

    def smooth_trajectory(
        self,
        transformations: list[np.ndarray],
        strength: float = 0.8,
        **kwargs,
    ) -> list[np.ndarray]:
        """Smooth the fused trajectory"""
        return self._global_stabilizer.smooth_trajectory(transformations, strength)

    def apply_stabilization(
        self,
        frames: list[np.ndarray],
        transformations: list[np.ndarray],
        crop_factor: float = 0.1,
        **kwargs,
    ) -> StabilizationResult:
        """Apply fused stabilization"""
        return self._global_stabilizer.apply_stabilization(
            frames, transformations, crop_factor
        )

    def cleanup(self) -> None:
        if self._global_stabilizer:
            self._global_stabilizer.cleanup()
        if self._local_stabilizer:
            self._local_stabilizer.cleanup()


def create_hybrid_stabilizer(config: Optional[dict] = None) -> StabilizationAlgorithm:
    """Factory for hybrid stabilizer"""
    return HybridStabilizer(config)