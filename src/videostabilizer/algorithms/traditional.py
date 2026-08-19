from __future__ import annotations

import cv2
import numpy as np
from typing import Optional
from dataclasses import dataclass

from videostabilizer.algorithms.base import (
    BaseStabilizationAlgorithm, 
    StabilizationResult,
    StabilizationAlgorithm
)
from videostabilizer.core.types import AlgorithmType, StabilizationMetrics
from videostabilizer.utils.logging import get_logger

logger = get_logger(__name__)


@dataclass
class TraditionalConfig:
    feature_detector: str = "ORB"  # ORB, SIFT, AKAZE
    max_features: int = 2000
    match_ratio: float = 0.75
    ransac_threshold: float = 3.0
    smoothing_window: int = 30
    smoothing_method: str = "gaussian"  # gaussian, kalman, exponential
    border_mode: int = cv2.BORDER_REFLECT_101
    interpolation: int = cv2.INTER_LANCZOS4


class TraditionalStabilizer(BaseStabilizationAlgorithm):
    """Traditional computer vision-based video stabilization using feature matching"""
    
    def __init__(self, config: Optional[dict] = None):
        super().__init__(config)
        self.cfg = TraditionalConfig(**(config or {}))
        self._detector = None
        self._matcher = None

    @property
    def algorithm_type(self) -> AlgorithmType:
        return AlgorithmType.TRADITIONAL

    @property
    def name(self) -> str:
        return "Traditional CV (Feature-based)"

    def initialize(self) -> None:
        """Initialize feature detector and matcher"""
        if self.cfg.feature_detector == "ORB":
            self._detector = cv2.ORB_create(nfeatures=self.cfg.max_features)
        elif self.cfg.feature_detector == "SIFT":
            self._detector = cv2.SIFT_create(nfeatures=self.cfg.max_features)
        elif self.cfg.feature_detector == "AKAZE":
            self._detector = cv2.AKAZE_create()
        else:
            raise ValueError(f"Unknown detector: {self.cfg.feature_detector}")

        # Use FLANN for SIFT, BFMatcher for ORB/AKAZE
        if self.cfg.feature_detector == "SIFT":
            index_params = dict(algorithm=1, trees=5)
            search_params = dict(checks=50)
            self._matcher = cv2.FlannBasedMatcher(index_params, search_params)
        else:
            self._matcher = cv2.BFMatcher(cv2.NORM_HAMMING, crossCheck=False)

        logger.info("Traditional stabilizer initialized", 
                   detector=self.cfg.feature_detector,
                   max_features=self.cfg.max_features)

    def _extract_features(self, frame: np.ndarray) -> tuple[list, np.ndarray]:
        """Extract keypoints and descriptors from frame"""
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        kp, des = self._detector.detectAndCompute(gray, None)
        return kp, des

    def _match_features(
        self, 
        des1: np.ndarray, 
        des2: np.ndarray
    ) -> list[cv2.DMatch]:
        """Match features between two frames"""
        if des1 is None or des2 is None or len(des1) == 0 or len(des2) == 0:
            return []
        
        matches = self._matcher.knnMatch(des1, des2, k=2)
        good = []
        for m, n in matches:
            if m.distance < self.cfg.match_ratio * n.distance:
                good.append(m)
        return good

    def _estimate_transform(
        self, 
        kp1: list, 
        kp2: list, 
        matches: list[cv2.DMatch]
    ) -> Optional[np.ndarray]:
        """Estimate affine transformation from matched features"""
        if len(matches) < 4:
            return None
        
        src_pts = np.float32([kp1[m.queryIdx].pt for m in matches]).reshape(-1, 1, 2)
        dst_pts = np.float32([kp2[m.trainIdx].pt for m in matches]).reshape(-1, 1, 2)
        
        # Estimate affine transform (more stable than homography for stabilization)
        transform, inliers = cv2.estimateAffinePartial2D(
            src_pts, dst_pts,
            method=cv2.RANSAC,
            ransacReprojThreshold=self.cfg.ransac_threshold,
            maxIters=2000,
            confidence=0.99,
            refineIters=10,
        )
        
        if transform is None:
            return None
        
        # Convert to 3x3 for consistency
        transform_3x3 = np.eye(3, dtype=np.float32)
        transform_3x3[:2, :] = transform
        return transform_3x3

    def estimate_motion(
        self,
        frames: list[np.ndarray],
        **kwargs,
    ) -> list[np.ndarray]:
        """Estimate frame-to-frame transformations"""
        logger.info("Estimating motion", num_frames=len(frames))
        
        transformations = [np.eye(3, dtype=np.float32)]  # First frame is identity
        
        # Extract features for first frame
        prev_frame = frames[0]
        prev_kp, prev_des = self._extract_features(prev_frame)
        
        for i in range(1, len(frames)):
            curr_frame = frames[i]
            curr_kp, curr_des = self._extract_features(curr_frame)
            
            matches = self._match_features(prev_des, curr_des)
            transform = self._estimate_transform(prev_kp, curr_kp, matches)
            
            if transform is not None:
                transformations.append(transform)
            else:
                # Use identity if estimation fails
                transformations.append(np.eye(3, dtype=np.float32))
                logger.warning("Transform estimation failed, using identity", frame=i)
            
            prev_kp, prev_des = curr_kp, curr_des
            
            if i % 100 == 0:
                logger.debug("Motion estimation progress", frame=i, total=len(frames))
        
        return transformations

    def smooth_trajectory(
        self,
        transformations: list[np.ndarray],
        strength: float = 0.8,
        **kwargs,
    ) -> list[np.ndarray]:
        """Smooth camera trajectory using Gaussian filtering"""
        logger.info("Smoothing trajectory", num_frames=len(transformations), strength=strength)
        
        # Convert transforms to trajectory (cumulative)
        trajectory = []
        cumulative = np.eye(3, dtype=np.float32)
        for t in transformations:
            cumulative = cumulative @ t
            trajectory.append(cumulative.copy())
        
        trajectory = np.array(trajectory)  # [N, 3, 3]
        
        # Extract translation and rotation components
        translations = trajectory[:, :2, 2]  # [N, 2]
        
        # Extract rotation angle from affine matrix
        angles = []
        for i in range(len(trajectory)):
            a = trajectory[i, 0, 0]
            b = trajectory[i, 0, 1]
            angle = np.arctan2(b, a)
            angles.append(angle)
        angles = np.array(angles)
        
        # Smooth each component
        window = self.cfg.smoothing_window
        if self.cfg.smoothing_method == "gaussian":
            kernel = cv2.getGaussianKernel(window, window / 3)
            kernel = kernel @ kernel.T
            smooth_translations = cv2.filter2D(translations, -1, kernel)
            smooth_angles = cv2.filter1D(angles, -1, kernel.flatten())
        elif self.cfg.smoothing_method == "exponential":
            alpha = 1.0 - strength
            smooth_translations = np.zeros_like(translations)
            smooth_angles = np.zeros_like(angles)
            smooth_translations[0] = translations[0]
            smooth_angles[0] = angles[0]
            for i in range(1, len(translations)):
                smooth_translations[i] = alpha * smooth_translations[i-1] + (1-alpha) * translations[i]
                smooth_angles[i] = alpha * smooth_angles[i-1] + (1-alpha) * angles[i]
        else:  # kalman - simplified
            smooth_translations = translations.copy()
            smooth_angles = angles.copy()
        
        # Blend original and smoothed based on strength
        final_translations = strength * smooth_translations + (1 - strength) * translations
        final_angles = strength * smooth_angles + (1 - strength) * angles
        
        # Reconstruct transformation matrices
        smoothed = []
        for i in range(len(transformations)):
            # Get scale from original
            orig_t = trajectory[i]
            scale_x = np.sqrt(orig_t[0, 0]**2 + orig_t[0, 1]**2)
            scale_y = np.sqrt(orig_t[1, 0]**2 + orig_t[1, 1]**2)
            
            angle = final_angles[i]
            cos_a, sin_a = np.cos(angle), np.sin(angle)
            
            transform = np.eye(3, dtype=np.float32)
            transform[0, 0] = cos_a * scale_x
            transform[0, 1] = -sin_a * scale_y
            transform[1, 0] = sin_a * scale_x
            transform[1, 1] = cos_a * scale_y
            transform[0, 2] = final_translations[i, 0]
            transform[1, 2] = final_translations[i, 1]
            
            smoothed.append(transform)
        
        # Convert back to relative transforms
        relative = [smoothed[0]]
        inv_prev = np.linalg.inv(smoothed[0])
        for i in range(1, len(smoothed)):
            relative.append(inv_prev @ smoothed[i])
            inv_prev = np.linalg.inv(smoothed[i])
        
        return relative

    def apply_stabilization(
        self,
        frames: list[np.ndarray],
        transformations: list[np.ndarray],
        crop_factor: float = 0.1,
        **kwargs,
    ) -> StabilizationResult:
        """Apply stabilized transformations to frames"""
        logger.info("Applying stabilization", num_frames=len(frames))
        
        h, w = frames[0].shape[:2]
        
        # Compute cumulative transforms for warp
        cumulative = np.eye(3, dtype=np.float32)
        cumulative_transforms = []
        for t in transformations:
            cumulative = cumulative @ t
            cumulative_transforms.append(cumulative[:2, :])  # 2x3 for warpAffine
        
        # Determine crop region
        corners = np.array([
            [0, 0], [w, 0], [w, h], [0, h]
        ], dtype=np.float32).reshape(-1, 1, 2)
        
        all_warped_corners = []
        for transform in cumulative_transforms:
            warped = cv2.transform(corners, transform)
            all_warped_corners.append(warped)
        
        all_corners = np.concatenate(all_warped_corners, axis=0)
        min_x, min_y = all_corners[:, :, 0].min(), all_corners[:, :, 1].min()
        max_x, max_y = all_corners[:, :, 0].max(), all_corners[:, :, 1].max()
        
        # Apply crop factor
        crop_w = int((max_x - min_x) * (1 - 2 * crop_factor))
        crop_h = int((max_y - min_y) * (1 - 2 * crop_factor))
        crop_x = int(min_x + (max_x - min_x) * crop_factor)
        crop_y = int(min_y + (max_y - min_y) * crop_factor)
        
        # Ensure crop region is valid
        crop_x = max(0, min(crop_x, w - crop_w))
        crop_y = max(0, min(crop_y, h - crop_h))
        crop_w = min(crop_w, w - crop_x)
        crop_h = min(crop_h, h - crop_y)
        
        crop_region = (crop_x, crop_y, crop_w, crop_h)
        
        # Warp frames
        stabilized_frames = []
        for i, frame in enumerate(frames):
            transform = cumulative_transforms[i]
            # Adjust transform for crop offset
            transform_adj = transform.copy()
            transform_adj[0, 2] -= crop_x
            transform_adj[1, 2] -= crop_y
            
            warped = cv2.warpAffine(
                frame,
                transform_adj,
                (crop_w, crop_h),
                flags=self.cfg.interpolation,
                borderMode=self.cfg.border_mode,
            )
            stabilized_frames.append(warped)
        
        # Compute metrics
        metrics = self._compute_metrics(frames, stabilized_frames, transformations)
        
        return StabilizationResult(
            frames=stabilized_frames,
            transformations=cumulative_transforms,
            crop_region=crop_region,
            metrics=metrics,
            metadata={
                "algorithm": "traditional",
                "feature_detector": self.cfg.feature_detector,
                "num_features": self.cfg.max_features,
            }
        )

    def _compute_metrics(
        self,
        original: list[np.ndarray],
        stabilized: list[np.ndarray],
        transformations: list[np.ndarray],
    ) -> StabilizationMetrics:
        """Compute quality metrics"""
        # Motion smoothness: variance of frame-to-frame displacement
        displacements = []
        for i in range(1, len(transformations)):
            t = transformations[i]
            dx, dy = t[0, 2], t[1, 2]
            displacements.append(np.sqrt(dx**2 + dy**2))
        
        motion_smoothness = float(np.std(displacements)) if displacements else 0.0
        
        # Distortion: how much the transform deviates from rigid
        distortions = []
        for t in transformations:
            # Check orthogonality of rotation part
            R = t[:2, :2]
            ortho_error = np.abs(R[0, 0]*R[1, 0] + R[0, 1]*R[1, 1])  # Should be 0
            scale_x = np.sqrt(R[0, 0]**2 + R[0, 1]**2)
            scale_y = np.sqrt(R[1, 0]**2 + R[1, 1]**2)
            scale_error = np.abs(scale_x - scale_y)  # Should be equal
            distortions.append(ortho_error + scale_error)
        
        distortion_score = float(np.mean(distortions)) if distortions else 0.0
        
        # Crop ratio
        orig_area = original[0].shape[0] * original[0].shape[1]
        crop_area = stabilized[0].shape[0] * stabilized[0].shape[1]
        crop_ratio = crop_area / orig_area if orig_area > 0 else 1.0
        
        return StabilizationMetrics(
            motion_smoothness=min(motion_smoothness / 10.0, 1.0),  # Normalize
            distortion_score=min(distortion_score, 1.0),
            crop_ratio=crop_ratio,
            processing_fps=0.0,  # Will be set by caller
        )

    def cleanup(self) -> None:
        self._detector = None
        self._matcher = None


def create_traditional_stabilizer(config: Optional[dict] = None) -> StabilizationAlgorithm:
    """Factory function for traditional stabilizer"""
    return TraditionalStabilizer(config)