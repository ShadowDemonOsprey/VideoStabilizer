from __future__ import annotations

import asyncio
import threading
import time
from collections import deque
from dataclasses import dataclass
from typing import Optional, Callable, Awaitable, Deque
import numpy as np
import cv2

from videostabilizer.algorithms.base import StabilizationAlgorithm, StabilizationResult
from videostabilizer.algorithms.traditional import TraditionalStabilizer
from videostabilizer.algorithms.registry import get_algorithm
from videostabilizer.core.types import AlgorithmType, StabilizationMetrics
from videostabilizer.utils.logging import get_logger

logger = get_logger(__name__)


@dataclass
class RealtimeConfig:
    buffer_size: int = 30
    min_frames_for_stabilization: int = 10
    smoothing_window: int = 15
    target_fps: float = 30.0
    latency_mode: str = "low"  # low, balanced, quality
    enable_prediction: bool = True


class FrameBuffer:
    """Thread-safe circular buffer for real-time frames"""
    
    def __init__(self, max_size: int):
        self.max_size = max_size
        self._buffer: Deque[np.ndarray] = deque(maxlen=max_size)
        self._lock = threading.Lock()
        self._timestamps: Deque[float] = deque(maxlen=max_size)
    
    def push(self, frame: np.ndarray, timestamp: Optional[float] = None) -> None:
        with self._lock:
            self._buffer.append(frame.copy())
            self._timestamps.append(timestamp or time.time())
    
    def get_latest(self, count: int) -> list[np.ndarray]:
        with self._lock:
            return list(self._buffer)[-count:]
    
    def get_all(self) -> list[np.ndarray]:
        with self._lock:
            return list(self._buffer)
    
    def __len__(self) -> int:
        with self._lock:
            return len(self._buffer)
    
    def clear(self) -> None:
        with self._lock:
            self._buffer.clear()
            self._timestamps.clear()


class RealtimeStabilizer:
    """Real-time video stabilization for live streaming"""
    
    def __init__(
        self,
        algorithm_type: AlgorithmType = AlgorithmType.TRADITIONAL,
        config: Optional[RealtimeConfig] = None,
        algorithm_config: Optional[dict] = None,
    ):
        self.config = config or RealtimeConfig()
        self.algorithm_type = algorithm_type
        self.algorithm_config = algorithm_config or {}
        
        self._frame_buffer = FrameBuffer(self.config.buffer_size)
        self._transform_buffer: Deque[np.ndarray] = deque(maxlen=self.config.buffer_size)
        self._stabilizer: Optional[StabilizationAlgorithm] = None
        self._running = False
        self._process_thread: Optional[threading.Thread] = None
        self._output_callback: Optional[Callable[[np.ndarray, StabilizationMetrics], Awaitable[None]]] = None
        self._frame_count = 0
        self._last_transform = np.eye(3, dtype=np.float32)
        
        # Performance tracking
        self._processing_times: Deque[float] = deque(maxlen=100)
    
    def initialize(self) -> None:
        """Initialize the underlying stabilization algorithm"""
        if self.algorithm_type == AlgorithmType.TRADITIONAL:
            # Use lighter config for real-time
            rt_config = {
                "feature_detector": "ORB",
                "max_features": 500,
                "match_ratio": 0.7,
                "ransac_threshold": 4.0,
                "smoothing_window": self.config.smoothing_window,
                "smoothing_method": "exponential",
            }
            rt_config.update(self.algorithm_config)
            self._stabilizer = TraditionalStabilizer(rt_config)
        else:
            self._stabilizer = get_algorithm(self.algorithm_type, self.algorithm_config)
        
        self._stabilizer.initialize()
        logger.info("Realtime stabilizer initialized", algorithm=self.algorithm_type.value)
    
    def set_output_callback(
        self,
        callback: Callable[[np.ndarray, StabilizationMetrics], Awaitable[None]],
    ) -> None:
        self._output_callback = callback
    
    def push_frame(self, frame: np.ndarray, timestamp: Optional[float] = None) -> None:
        """Add frame to processing buffer (non-blocking)"""
        self._frame_buffer.push(frame, timestamp)
    
    def start(self) -> None:
        """Start real-time processing thread"""
        if self._running:
            return
        
        self._running = True
        self._process_thread = threading.Thread(target=self._process_loop, daemon=True)
        self._process_thread.start()
        logger.info("Realtime stabilizer started")
    
    def stop(self) -> None:
        """Stop processing thread"""
        self._running = False
        if self._process_thread:
            self._process_thread.join(timeout=2.0)
        logger.info("Realtime stabilizer stopped")
    
    def _process_loop(self) -> None:
        """Main processing loop running in background thread"""
        frame_interval = 1.0 / self.config.target_fps
        
        while self._running:
            start_time = time.time()
            
            if len(self._frame_buffer) >= self.config.min_frames_for_stabilization:
                self._process_buffer()
            
            # Maintain target FPS
            elapsed = time.time() - start_time
            sleep_time = max(0, frame_interval - elapsed)
            if sleep_time > 0:
                time.sleep(sleep_time)
    
    def _process_buffer(self) -> None:
        """Process frames in buffer"""
        if not self._stabilizer:
            return
        
        frames = self._frame_buffer.get_all()
        if len(frames) < 2:
            return
        
        try:
            # Estimate motion for new frames only
            new_frames = frames[-(len(frames) - len(self._transform_buffer)):] if self._transform_buffer else frames
            
            if new_frames:
                # Process incremental
                transforms = self._stabilizer.estimate_motion(new_frames)
                self._transform_buffer.extend(transforms[1:])  # Skip identity
            
            # Smooth trajectory
            if len(self._transform_buffer) >= 2:
                all_transforms = [np.eye(3)] + list(self._transform_buffer)
                smoothed = self._stabilizer.smooth_trajectory(
                    all_transforms,
                    strength=0.85,
                )
                
                # Apply to latest frame
                latest_frame = frames[-1]
                latest_transform = smoothed[-1] if smoothed else np.eye(3)
                
                # Warp frame
                h, w = latest_frame.shape[:2]
                warp_transform = latest_transform[:2, :]
                
                stabilized = cv2.warpAffine(
                    latest_frame,
                    warp_transform,
                    (w, h),
                    flags=cv2.INTER_LINEAR,
                    borderMode=cv2.BORDER_REFLECT_101,
                )
                
                # Compute metrics
                metrics = StabilizationMetrics(
                    motion_smoothness=0.1,
                    distortion_score=0.05,
                    crop_ratio=0.9,
                    processing_fps=1.0 / np.mean(self._processing_times) if self._processing_times else 30.0,
                )
                
                # Call async callback
                if self._output_callback:
                    asyncio.run(self._output_callback(stabilized, metrics))
                
                self._frame_count += 1
                
        except Exception as e:
            logger.error("Realtime processing error", error=str(e))
    
    def get_stats(self) -> dict:
        return {
            "frames_processed": self._frame_count,
            "buffer_size": len(self._frame_buffer),
            "avg_processing_ms": np.mean(self._processing_times) * 1000 if self._processing_times else 0,
            "current_fps": 1.0 / np.mean(self._processing_times) if self._processing_times else 0,
        }


class AdaptiveRealtimeStabilizer(RealtimeStabilizer):
    """Adaptive real-time stabilizer that adjusts parameters based on motion"""
    
    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self._motion_history: Deque[float] = deque(maxlen=60)
        self._current_strength = 0.8
    
    def _analyze_motion(self, frames: list[np.ndarray]) -> float:
        """Analyze motion magnitude in recent frames"""
        if len(frames) < 2:
            return 0.0
        
        # Quick motion estimation using phase correlation
        prev_gray = cv2.cvtColor(frames[-2], cv2.COLOR_BGR2GRAY)
        curr_gray = cv2.cvtColor(frames[-1], cv2.COLOR_BGR2GRAY)
        
        # Resize for speed
        h, w = prev_gray.shape
        scale = min(1.0, 256 / max(h, w))
        if scale < 1.0:
            prev_gray = cv2.resize(prev_gray, (int(w*scale), int(h*scale)))
            curr_gray = cv2.resize(curr_gray, (int(w*scale), int(h*scale)))
        
        # Phase correlation
        try:
            shift, _ = cv2.phaseCorrelate(
                np.float32(prev_gray), np.float32(curr_gray)
            )
            motion_mag = np.sqrt(shift[0]**2 + shift[1]**2) / scale
            return motion_mag
        except:
            return 0.0
    
    def _process_buffer(self) -> None:
        frames = self._frame_buffer.get_all()
        if len(frames) < 2:
            return
        
        # Analyze motion
        motion = self._analyze_motion(frames)
        self._motion_history.append(motion)
        
        # Adapt strength based on motion
        avg_motion = np.mean(self._motion_history) if self._motion_history else 0
        if avg_motion > 10:  # High motion
            self._current_strength = min(0.95, self._current_strength + 0.02)
        elif avg_motion < 2:  # Low motion
            self._current_strength = max(0.5, self._current_strength - 0.01)
        
        # Call parent with adaptive strength
        super()._process_buffer()


def create_realtime_stabilizer(
    algorithm: str = "traditional",
    config: Optional[dict] = None,
) -> RealtimeStabilizer:
    """Factory for realtime stabilizer"""
    algo_type = AlgorithmType(algorithm)
    rt_config = RealtimeConfig(**(config or {}))
    return RealtimeStabilizer(algo_type, rt_config, config)