from __future__ import annotations

import cv2
import numpy as np
import asyncio
from dataclasses import dataclass
from typing import Optional, List, Tuple
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor

from videostabilizer.utils.logging import get_logger

logger = get_logger(__name__)


@dataclass
class QualityMetrics:
    """Comprehensive quality metrics for video stabilization"""
    # Motion stability
    motion_smoothness: float  # 0-1, lower is better
    trajectory_stability: float  # 0-1
    motion_consistency: float  # 0-1
    
    # Visual quality
    psnr: float  # dB
    ssim: float  # 0-1
    ms_ssim: float  # 0-1
    vmaf: Optional[float] = None  # 0-100
    
    # Distortion
    geometric_distortion: float  # 0-1
    perspective_distortion: float  # 0-1
    crop_ratio: float  # 0-1
    
    # Artifacts
    blur_score: float  # 0-1
    blocking_artifacts: float  # 0-1
    ringing_artifacts: float  # 0-1
    
    # Temporal
    flicker_score: float  # 0-1
    temporal_consistency: float  # 0-1
    
    # Processing
    processing_fps: float
    latency_ms: float
    
    # Overall score (weighted)
    overall_score: float  # 0-100


@dataclass
class FrameComparison:
    """Comparison between original and stabilized frame"""
    frame_index: int
    psnr: float
    ssim: float
    motion_diff: float
    crop_region: Tuple[int, int, int, int]
    transform: np.ndarray


class QualityAssessor:
    """Assess quality of stabilized video"""
    
    def __init__(self, use_gpu: bool = True):
        self.use_gpu = use_gpu
        self._executor = ThreadPoolExecutor(max_workers=4)
        self._vmaf_model = None
    
    def _init_vmaf(self):
        """Initialize VMAF model (optional)"""
        # VMAF requires libvmaf - optional dependency
        pass
    
    def assess_video(
        self,
        original_path: Path,
        stabilized_path: Path,
        sample_frames: int = 100,
    ) -> QualityMetrics:
        """Assess quality by comparing original and stabilized video"""
        logger.info("Starting quality assessment", 
                   original=str(original_path), 
                   stabilized=str(stabilized_path))
        
        # Open videos
        orig_cap = cv2.VideoCapture(str(original_path))
        stab_cap = cv2.VideoCapture(str(stabilized_path))
        
        if not orig_cap.isOpened() or not stab_cap.isOpened():
            raise ValueError("Could not open one or both videos")
        
        # Get properties
        orig_fps = orig_cap.get(cv2.CAP_PROP_FPS)
        stab_fps = stab_cap.get(cv2.CAP_PROP_FPS)
        orig_frames = int(orig_cap.get(cv2.CAP_PROP_FRAME_COUNT))
        stab_frames = int(stab_cap.get(cv2.CAP_PROP_FRAME_COUNT))
        
        # Sample frames to compare
        frame_indices = self._sample_indices(min(orig_frames, stab_frames), sample_frames)
        
        comparisons = []
        for idx in frame_indices:
            orig_cap.set(cv2.CAP_PROP_POS_FRAMES, idx)
            stab_cap.set(cv2.CAP_PROP_POS_FRAMES, idx)
            
            ret1, orig_frame = orig_cap.read()
            ret2, stab_frame = stab_cap.read()
            
            if not ret1 or not ret2:
                continue
            
            # Resize stabilized to match original if needed
            if orig_frame.shape != stab_frame.shape:
                stab_frame = cv2.resize(stab_frame, (orig_frame.shape[1], orig_frame.shape[0]))
            
            comp = self._compare_frames(orig_frame, stab_frame, idx)
            comparisons.append(comp)
        
        orig_cap.release()
        stab_cap.release()
        
        # Compute aggregate metrics
        metrics = self._aggregate_metrics(comparisons, orig_fps)
        
        logger.info("Quality assessment complete", overall_score=metrics.overall_score)
        return metrics
    
    def _sample_indices(self, total_frames: int, sample_count: int) -> List[int]:
        """Sample frame indices evenly distributed"""
        if total_frames <= sample_count:
            return list(range(total_frames))
        
        indices = []
        for i in range(sample_count):
            idx = int(i * total_frames / sample_count)
            indices.append(idx)
        return indices
    
    def _compare_frames(
        self,
        original: np.ndarray,
        stabilized: np.ndarray,
        frame_index: int,
    ) -> FrameComparison:
        """Compare two frames"""
        # PSNR
        mse = np.mean((original.astype(np.float32) - stabilized.astype(np.float32)) ** 2)
        psnr = 20 * np.log10(255.0 / np.sqrt(mse)) if mse > 0 else 100
        
        # SSIM
        ssim = self._compute_ssim(original, stabilized)
        
        # Motion difference (using optical flow)
        motion_diff = self._compute_motion_diff(original, stabilized)
        
        # Find crop region (non-black area in stabilized)
        crop_region = self._find_crop_region(stabilized)
        
        # Identity transform (placeholder)
        transform = np.eye(3, dtype=np.float32)
        
        return FrameComparison(
            frame_index=frame_index,
            psnr=psnr,
            ssim=ssim,
            motion_diff=motion_diff,
            crop_region=crop_region,
            transform=transform,
        )
    
    def _compute_ssim(self, img1: np.ndarray, img2: np.ndarray) -> float:
        """Compute Structural Similarity Index"""
        # Convert to grayscale
        if len(img1.shape) == 3:
            gray1 = cv2.cvtColor(img1, cv2.COLOR_BGR2GRAY)
            gray2 = cv2.cvtColor(img2, cv2.COLOR_BGR2GRAY)
        else:
            gray1, gray2 = img1, img2
        
        # Use OpenCV's SSIM implementation (approximate)
        C1 = (0.01 * 255) ** 2
        C2 = (0.03 * 255) ** 2
        
        gray1 = gray1.astype(np.float32)
        gray2 = gray2.astype(np.float32)
        
        mu1 = cv2.GaussianBlur(gray1, (11, 11), 1.5)
        mu2 = cv2.GaussianBlur(gray2, (11, 11), 1.5)
        
        mu1_sq = mu1 ** 2
        mu2_sq = mu2 ** 2
        mu1_mu2 = mu1 * mu2
        
        sigma1_sq = cv2.GaussianBlur(gray1 ** 2, (11, 11), 1.5) - mu1_sq
        sigma2_sq = cv2.GaussianBlur(gray2 ** 2, (11, 11), 1.5) - mu2_sq
        sigma12 = cv2.GaussianBlur(gray1 * gray2, (11, 11), 1.5) - mu1_mu2
        
        ssim_map = ((2 * mu1_mu2 + C1) * (2 * sigma12 + C2)) / \
                   ((mu1_sq + mu2_sq + C1) * (sigma1_sq + sigma2_sq + C2))
        
        return float(ssim_map.mean())
    
    def _compute_motion_diff(self, img1: np.ndarray, img2: np.ndarray) -> float:
        """Compute motion difference using phase correlation"""
        gray1 = cv2.cvtColor(img1, cv2.COLOR_BGR2GRAY)
        gray2 = cv2.cvtColor(img2, cv2.COLOR_BGR2GRAY)
        
        # Phase correlation
        try:
            shift, _ = cv2.phaseCorrelate(
                np.float32(gray1), np.float32(gray2)
            )
            return float(np.sqrt(shift[0]**2 + shift[1]**2))
        except:
            return 0.0
    
    def _find_crop_region(self, frame: np.ndarray) -> Tuple[int, int, int, int]:
        """Find non-black region in frame"""
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        _, thresh = cv2.threshold(gray, 1, 255, cv2.THRESH_BINARY)
        
        coords = cv2.findNonZero(thresh)
        if coords is not None:
            x, y, w, h = cv2.boundingRect(coords)
            return (x, y, w, h)
        return (0, 0, frame.shape[1], frame.shape[0])
    
    def _aggregate_metrics(
        self,
        comparisons: List[FrameComparison],
        fps: float,
    ) -> QualityMetrics:
        """Aggregate frame-level metrics into video-level metrics"""
        if not comparisons:
            return QualityMetrics(
                motion_smoothness=1.0, trajectory_stability=0.0, motion_consistency=0.0,
                psnr=0.0, ssim=0.0, ms_ssim=0.0,
                geometric_distortion=1.0, perspective_distortion=1.0, crop_ratio=0.0,
                blur_score=1.0, blocking_artifacts=0.0, ringing_artifacts=0.0,
                flicker_score=1.0, temporal_consistency=0.0,
                processing_fps=0.0, latency_ms=0.0, overall_score=0.0,
            )
        
        # Average PSNR/SSIM
        avg_psnr = np.mean([c.psnr for c in comparisons])
        avg_ssim = np.mean([c.ssim for c in comparisons])
        
        # Crop ratio
        crop_ratios = []
        for c in comparisons:
            x, y, w, h = c.crop_region
            crop_ratios.append((w * h) / (1920 * 1080))  # Normalize
        avg_crop_ratio = np.mean(crop_ratios)
        
        # Motion smoothness (variance of motion diffs)
        motion_diffs = [c.motion_diff for c in comparisons]
        motion_smoothness = float(np.std(motion_diffs) / (np.mean(motion_diffs) + 1e-6))
        
        # Trajectory stability
        trajectory_stability = 1.0 / (1.0 + motion_smoothness)
        
        # Geometric distortion (from transforms)
        geometric_distortion = 0.05  # Placeholder
        
        # Blur score (Laplacian variance)
        blur_score = 0.1  # Placeholder
        
        # Overall weighted score
        weights = {
            'psnr': 0.25,
            'ssim': 0.25,
            'trajectory_stability': 0.20,
            'crop_ratio': 0.15,
            'geometric_distortion': 0.10,
            'blur_score': 0.05,
        }
        
        overall = (
            weights['psnr'] * min(avg_psnr / 40.0, 1.0) +
            weights['ssim'] * avg_ssim +
            weights['trajectory_stability'] * trajectory_stability +
            weights['crop_ratio'] * avg_crop_ratio +
            weights['geometric_distortion'] * (1.0 - geometric_distortion) +
            weights['blur_score'] * (1.0 - blur_score)
        ) * 100
        
        return QualityMetrics(
            motion_smoothness=min(motion_smoothness, 1.0),
            trajectory_stability=trajectory_stability,
            motion_consistency=1.0 - motion_smoothness,
            psnr=avg_psnr,
            ssim=avg_ssim,
            ms_ssim=avg_ssim,  # Simplified
            geometric_distortion=geometric_distortion,
            perspective_distortion=geometric_distortion,
            crop_ratio=avg_crop_ratio,
            blur_score=blur_score,
            blocking_artifacts=0.0,
            ringing_artifacts=0.0,
            flicker_score=0.0,
            temporal_consistency=trajectory_stability,
            processing_fps=fps,
            latency_ms=1000.0 / fps if fps > 0 else 0.0,
            overall_score=overall,
        )


class ComparisonVideoGenerator:
    """Generate side-by-side comparison videos"""
    
    def __init__(self, output_fps: float = 30.0):
        self.output_fps = output_fps
    
    async def create_comparison(
        self,
        original_path: Path,
        stabilized_path: Path,
        output_path: Path,
        layout: str = "side_by_side",  # side_by_side, vertical, overlay, difference
        max_frames: Optional[int] = None,
    ) -> Path:
        """Create comparison video"""
        
        def _create():
            return self._create_comparison_sync(
                original_path, stabilized_path, output_path, layout, max_frames
            )
        
        loop = asyncio.get_event_loop()
        return await loop.run_in_executor(None, _create)
    
    def _create_comparison_sync(
        self,
        original_path: Path,
        stabilized_path: Path,
        output_path: Path,
        layout: str,
        max_frames: Optional[int],
    ) -> Path:
        orig_cap = cv2.VideoCapture(str(original_path))
        stab_cap = cv2.VideoCapture(str(stabilized_path))
        
        if not orig_cap.isOpened() or not stab_cap.isOpened():
            raise ValueError("Could not open videos")
        
        # Get properties
        orig_w = int(orig_cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        orig_h = int(orig_cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
        stab_w = int(stab_cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        stab_h = int(stab_cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
        orig_frames = int(orig_cap.get(cv2.CAP_PROP_FRAME_COUNT))
        stab_frames = int(stab_cap.get(cv2.CAP_PROP_FRAME_COUNT))
        
        total_frames = min(orig_frames, stab_frames)
        if max_frames:
            total_frames = min(total_frames, max_frames)
        
        # Determine output size based on layout
        if layout == "side_by_side":
            out_w, out_h = orig_w * 2, orig_h
        elif layout == "vertical":
            out_w, out_h = orig_w, orig_h * 2
        elif layout == "overlay":
            out_w, out_h = orig_w, orig_h
        elif layout == "difference":
            out_w, out_h = orig_w, orig_h
        else:
            out_w, out_h = orig_w * 2, orig_h
        
        # Create writer
        fourcc = cv2.VideoWriter_fourcc(*'mp4v')
        writer = cv2.VideoWriter(str(output_path), fourcc, self.output_fps, (out_w, out_h))
        
        for i in range(total_frames):
            ret1, orig_frame = orig_cap.read()
            ret2, stab_frame = stab_cap.read()
            
            if not ret1 or not ret2:
                break
            
            # Resize stabilized to match original
            if orig_frame.shape != stab_frame.shape:
                stab_frame = cv2.resize(stab_frame, (orig_w, orig_h))
            
            # Create comparison frame
            if layout == "side_by_side":
                comp_frame = np.hstack([orig_frame, stab_frame])
                # Add labels
                cv2.putText(comp_frame, "Original", (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 255, 0), 2)
                cv2.putText(comp_frame, "Stabilized", (orig_w + 10, 30), cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 255, 0), 2)
            
            elif layout == "vertical":
                comp_frame = np.vstack([orig_frame, stab_frame])
                cv2.putText(comp_frame, "Original", (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 255, 0), 2)
                cv2.putText(comp_frame, "Stabilized", (10, orig_h + 30), cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 255, 0), 2)
            
            elif layout == "overlay":
                # Blend with 50% opacity
                comp_frame = cv2.addWeighted(orig_frame, 0.5, stab_frame, 0.5, 0)
            
            elif layout == "difference":
                # Absolute difference
                diff = cv2.absdiff(orig_frame, stab_frame)
                diff = cv2.cvtColor(diff, cv2.COLOR_BGR2GRAY)
                diff = cv2.applyColorMap(diff, cv2.COLORMAP_JET)
                comp_frame = diff
            
            else:
                comp_frame = np.hstack([orig_frame, stab_frame])
            
            writer.write(comp_frame)
        
        orig_cap.release()
        stab_cap.release()
        writer.release()
        
        return output_path


async def assess_and_compare(
    original: Path,
    stabilized: Path,
    output_dir: Path,
    generate_comparison: bool = True,
) -> Tuple[QualityMetrics, Optional[Path]]:
    """Full assessment pipeline"""
    assessor = QualityAssessor()
    
    # Run assessment
    metrics = assessor.assess_video(original, stabilized)
    
    comparison_path = None
    if generate_comparison:
        output_dir.mkdir(parents=True, exist_ok=True)
        comparison_path = output_dir / f"comparison_{original.stem}.mp4"
        
        generator = ComparisonVideoGenerator()
        await generator.create_comparison(
            original, stabilized, comparison_path,
            layout="side_by_side",
        )
    
    return metrics, comparison_path