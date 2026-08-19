from __future__ import annotations

import logging
from pathlib import Path
from typing import Optional, Union
import cv2
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from videostabilizer.algorithms.base import (
    BaseStabilizationAlgorithm,
    StabilizationResult,
    StabilizationAlgorithm
)
from videostabilizer.core.types import AlgorithmType, StabilizationMetrics, ModelConfig
from videostabilizer.utils.logging import get_logger

logger = get_logger(__name__)


class FlowNet(nn.Module):
    """RAFT-style optical flow network for motion estimation"""
    
    def __init__(self, small: bool = False):
        super().__init__()
        self.small = small
        
        # Feature encoder
        if small:
            self.encoder = nn.Sequential(
                nn.Conv2d(6, 64, 7, 2, 3),
                nn.ReLU(inplace=True),
                nn.Conv2d(64, 128, 3, 2, 1),
                nn.ReLU(inplace=True),
                nn.Conv2d(128, 256, 3, 2, 1),
                nn.ReLU(inplace=True),
            )
            self.decoder_channels = 256
        else:
            self.encoder = nn.Sequential(
                nn.Conv2d(6, 64, 7, 2, 3),
                nn.ReLU(inplace=True),
                nn.Conv2d(64, 128, 3, 2, 1),
                nn.ReLU(inplace=True),
                nn.Conv2d(128, 256, 3, 2, 1),
                nn.ReLU(inplace=True),
                nn.Conv2d(256, 512, 3, 2, 1),
                nn.ReLU(inplace=True),
            )
            self.decoder_channels = 512
        
        # Correlation pyramid (simplified)
        self.corr_block = nn.ModuleList([
            nn.Conv2d(81, 256, 1),
            nn.ReLU(inplace=True),
            nn.Conv2d(256, 256, 1),
        ])
        
        # Motion encoder
        self.motion_encoder = nn.Sequential(
            nn.Conv2d(self.decoder_channels + 256, 256, 3, 1, 1),
            nn.ReLU(inplace=True),
            nn.Conv2d(256, 256, 3, 1, 1),
        )
        
        # GRU update
        self.gru = nn.GRUCell(256, 256)
        
        # Flow head
        self.flow_head = nn.Sequential(
            nn.Conv2d(256, 256, 3, 1, 1),
            nn.ReLU(inplace=True),
            nn.Conv2d(256, 2, 3, 1, 1),
        )

    def forward(self, img1: torch.Tensor, img2: torch.Tensor, iters: int = 12) -> torch.Tensor:
        """Estimate optical flow from img1 to img2
        Args:
            img1: [B, 3, H, W]
            img2: [B, 3, H, W]
        Returns:
            flow: [B, 2, H, W] - flow from img1 to img2
        """
        # This is a simplified implementation
        # Real RAFT uses correlation pyramid and iterative refinement
        B, C, H, W = img1.shape
        
        # Concatenate and encode
        x = torch.cat([img1, img2], dim=1)
        features = self.encoder(x)
        
        # Initialize flow
        flow = torch.zeros(B, 2, H//8, W//8, device=img1.device)
        
        for _ in range(iters):
            # Simplified correlation lookup
            # In real RAFT: correlation pyramid + lookup
            corr = torch.cat([features, flow], dim=1)
            motion = self.motion_encoder(corr)
            
            # GRU update (simplified)
            hidden = motion.flatten(2).mean(-1)  # Global pooling
            hidden = self.gru(hidden, hidden)
            motion = hidden.view(B, 256, 1, 1).expand(-1, -1, H//8, W//8)
            
            # Flow update
            delta_flow = self.flow_head(motion)
            flow = flow + delta_flow
        
        # Upsample
        flow = F.interpolate(flow, size=(H, W), mode='bilinear', align_corners=True)
        flow[:, 0] *= W / (W//8)
        flow[:, 1] *= H // (H//8)
        
        return flow


class StabilizationNet(nn.Module):
    """End-to-end stabilization network (StableNet-style)"""
    
    def __init__(self, in_channels: int = 6, out_channels: int = 3):
        super().__init__()
        
        # Encoder
        self.enc1 = self._block(in_channels, 64)
        self.enc2 = self._block(64, 128, downsample=True)
        self.enc3 = self._block(128, 256, downsample=True)
        self.enc4 = self._block(256, 512, downsample=True)
        
        # Bottleneck
        self.bottleneck = self._block(512, 512)
        
        # Decoder
        self.dec4 = self._block(512 + 512, 256, upsample=True)
        self.dec3 = self._block(256 + 256, 128, upsample=True)
        self.dec2 = self._block(128 + 128, 64, upsample=True)
        self.dec1 = self._block(64 + 64, 64)
        
        # Output
        self.output = nn.Conv2d(64, out_channels, 3, 1, 1)
        
        # Trajectory smoothing head
        self.traj_head = nn.Sequential(
            nn.AdaptiveAvgPool2d(1),
            nn.Flatten(),
            nn.Linear(512, 256),
            nn.ReLU(),
            nn.Linear(256, 6),  # Affine parameters
        )

    def _block(self, in_c: int, out_c: int, downsample: bool = False, upsample: bool = False):
        layers = []
        if downsample:
            layers.append(nn.Conv2d(in_c, out_c, 4, 2, 1))
        elif upsample:
            layers.append(nn.ConvTranspose2d(in_c, out_c, 4, 2, 1))
        else:
            layers.append(nn.Conv2d(in_c, out_c, 3, 1, 1))
        layers.extend([
            nn.InstanceNorm2d(out_c),
            nn.ReLU(inplace=True),
            nn.Conv2d(out_c, out_c, 3, 1, 1),
            nn.InstanceNorm2d(out_c),
            nn.ReLU(inplace=True),
        ])
        return nn.Sequential(*layers)

    def forward(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """Forward pass
        Args:
            x: [B, 6, H, W] - concatenated (frame_t, frame_t+1)
        Returns:
            stabilized: [B, 3, H, W]
            trajectory: [B, 6] - affine parameters
        """
        e1 = self.enc1(x)
        e2 = self.enc2(e1)
        e3 = self.enc3(e2)
        e4 = self.enc4(e3)
        
        b = self.bottleneck(e4)
        
        d4 = self.dec4(torch.cat([b, e4], dim=1))
        d3 = self.dec3(torch.cat([d4, e3], dim=1))
        d2 = self.dec2(torch.cat([d3, e2], dim=1))
        d1 = self.dec1(torch.cat([d2, e1], dim=1))
        
        stabilized = torch.tanh(self.output(d1))
        trajectory = self.traj_head(b)
        
        return stabilized, trajectory


class DLStabilizer(BaseStabilizationAlgorithm):
    """Base class for deep learning stabilizers"""
    
    def __init__(
        self,
        model_config: ModelConfig,
        config: Optional[dict] = None,
    ):
        super().__init__(config)
        self.model_config = model_config
        self.model: Optional[nn.Module] = None
        self.device = torch.device(model_config.device)
        self.precision = model_config.precision

    @property
    def algorithm_type(self) -> AlgorithmType:
        return self.model_config.algorithm

    @property
    def name(self) -> str:
        return f"Deep Learning ({self.model_config.name})"

    def initialize(self) -> None:
        """Load model and prepare for inference"""
        logger.info("Initializing DL model", model=self.model_config.name, device=self.device)
        
        # Load model architecture
        if self.model_config.algorithm == AlgorithmType.RAFT:
            self.model = FlowNet(small=self.config.get("small", False))
        elif self.model_config.algorithm == AlgorithmType.STABLE_NET:
            self.model = StabilizationNet()
        elif self.model_config.algorithm == AlgorithmType.DIFRINT:
            # DIFRINT uses frame interpolation - simplified
            self.model = StabilizationNet(in_channels=9, out_channels=3)  # 3 frames
        else:
            raise ValueError(f"Unknown algorithm: {self.model_config.algorithm}")
        
        # Load weights
        if self.model_config.model_path and Path(self.model_config.model_path).exists():
            state_dict = torch.load(self.model_config.model_path, map_location="cpu")
            self.model.load_state_dict(state_dict, strict=False)
            logger.info("Loaded model weights", path=self.model_config.model_path)
        else:
            logger.warning("No model weights found, using random initialization")
        
        self.model = self.model.to(self.device)
        self.model.eval()
        
        # Compile for faster inference (PyTorch 2.0+)
        if hasattr(torch, "compile") and self.config.get("compile", True):
            self.model = torch.compile(self.model, mode="reduce-overhead")
        
        # TensorRT optimization
        if self.model_config.tensorrt_engine_path and Path(self.model_config.tensorrt_engine_path).exists():
            logger.info("Loading TensorRT engine", path=self.model_config.tensorrt_engine_path)
            # TensorRT loading would go here
        
        # Set precision
        if self.precision == "fp16":
            self.model = self.model.half()
        elif self.precision == "int8":
            # Would require quantization
            pass
        
        logger.info("DL model initialized", precision=self.precision)

    def _preprocess_frames(self, frames: list[np.ndarray]) -> torch.Tensor:
        """Preprocess frames to tensor"""
        tensors = []
        for frame in frames:
            # Convert BGR to RGB, normalize to [-1, 1]
            frame_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            frame_tensor = torch.from_numpy(frame_rgb).permute(2, 0, 1).float() / 127.5 - 1.0
            tensors.append(frame_tensor)
        return torch.stack(tensors).to(self.device)

    def _postprocess_frames(self, tensors: torch.Tensor) -> list[np.ndarray]:
        """Postprocess tensor to frames"""
        frames = []
        for t in tensors:
            t = (t.clamp(-1, 1) + 1) * 127.5
            frame = t.byte().permute(1, 2, 0).cpu().numpy()
            frame = cv2.cvtColor(frame, cv2.COLOR_RGB2BGR)
            frames.append(frame)
        return frames

    def estimate_motion(
        self,
        frames: list[np.ndarray],
        **kwargs,
    ) -> list[np.ndarray]:
        """Estimate motion using deep learning"""
        if self.model is None:
            raise RuntimeError("Model not initialized")
        
        logger.info("Estimating motion with DL", num_frames=len(frames))
        
        # Process in batches
        batch_size = self.model_config.max_batch_size
        transformations = [np.eye(3, dtype=np.float32)]
        
        with torch.no_grad(), torch.autocast(device_type=self.device.type, enabled=self.precision=="fp16"):
            for i in range(0, len(frames) - 1, batch_size):
                batch_frames = frames[i:i+batch_size+1]
                if len(batch_frames) < 2:
                    break
                
                input_tensor = self._preprocess_frames(batch_frames)
                
                # Pair consecutive frames
                img1 = input_tensor[:-1]
                img2 = input_tensor[1:]
                
                # Estimate flow/transform
                if isinstance(self.model, FlowNet):
                    flow = self.model(img1, img2)
                    # Convert flow to affine transform (simplified)
                    for b in range(flow.shape[0]):
                        f = flow[b].cpu().numpy()
                        # Compute dominant motion from flow
                        transform = self._flow_to_affine(f)
                        transformations.append(transform)
                else:
                    # StabilizationNet
                    stabilized, traj = self.model(torch.cat([img1, img2], dim=1))
                    for b in range(traj.shape[0]):
                        transform = self._traj_to_affine(traj[b].cpu().numpy())
                        transformations.append(transform)
        
        return transformations

    def _flow_to_affine(self, flow: np.ndarray) -> np.ndarray:
        """Convert dense flow to affine transform (dominant motion)"""
        h, w = flow.shape[1:]
        y, x = np.mgrid[:h, :w]
        
        # Sample flow at grid points
        step = max(h, w) // 20
        y_idx = y[::step, ::step].flatten()
        x_idx = x[::step, ::step].flatten()
        
        fx = flow[0, y_idx, x_idx]
        fy = flow[1, y_idx, x_idx]
        
        # Fit affine
        src = np.column_stack([x_idx, y_idx])
        dst = src + np.column_stack([fx, fy])
        
        transform, _ = cv2.estimateAffinePartial2D(
            src.reshape(-1, 1, 2).astype(np.float32),
            dst.reshape(-1, 1, 2).astype(np.float32),
            method=cv2.RANSAC,
        )
        
        if transform is not None:
            transform_3x3 = np.eye(3, dtype=np.float32)
            transform_3x3[:2, :] = transform
            return transform_3x3
        return np.eye(3, dtype=np.float32)

    def _traj_to_affine(self, traj: np.ndarray) -> np.ndarray:
        """Convert trajectory params to affine matrix"""
        transform = np.eye(3, dtype=np.float32)
        transform[0, 0] = traj[0]
        transform[0, 1] = traj[1]
        transform[0, 2] = traj[2]
        transform[1, 0] = traj[3]
        transform[1, 1] = traj[4]
        transform[1, 2] = traj[5]
        return transform

    def smooth_trajectory(
        self,
        transformations: list[np.ndarray],
        strength: float = 0.8,
        **kwargs,
    ) -> list[np.ndarray]:
        """Smooth trajectory using learned or traditional smoothing"""
        # Use traditional smoothing for now
        from videostabilizer.algorithms.traditional import TraditionalStabilizer
        temp = TraditionalStabilizer({"smoothing_method": "gaussian"})
        return temp.smooth_trajectory(transformations, strength)

    def apply_stabilization(
        self,
        frames: list[np.ndarray],
        transformations: list[np.ndarray],
        crop_factor: float = 0.1,
        **kwargs,
    ) -> StabilizationResult:
        """Apply stabilization - can use DL warping or traditional"""
        # For now, use traditional warping
        from videostabilizer.algorithms.traditional import TraditionalStabilizer
        temp = TraditionalStabilizer({"border_mode": cv2.BORDER_REFLECT_101})
        result = temp.apply_stabilization(frames, transformations, crop_factor)
        
        result.metadata.update({
            "algorithm": self.model_config.algorithm.value,
            "model": self.model_config.name,
        })
        return result

    def cleanup(self) -> None:
        if self.model is not None:
            del self.model
            torch.cuda.empty_cache()


def create_raft_stabilizer(model_path: str, config: Optional[dict] = None) -> StabilizationAlgorithm:
    """Factory for RAFT-based stabilizer"""
    model_config = ModelConfig(
        name="RAFT",
        version="1.0",
        algorithm=AlgorithmType.RAFT,
        model_path=Path(model_path),
        config_path=Path(config.get("config_path")) if config and config.get("config_path") else None,
    )
    return DLStabilizer(model_config, config)


def create_stable_net_stabilizer(model_path: str, config: Optional[dict] = None) -> StabilizationAlgorithm:
    """Factory for StableNet stabilizer"""
    model_config = ModelConfig(
        name="StableNet",
        version="1.0",
        algorithm=AlgorithmType.STABLE_NET,
        model_path=Path(model_path),
    )
    return DLStabilizer(model_config, config)