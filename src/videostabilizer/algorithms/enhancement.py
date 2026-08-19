from __future__ import annotations

import cv2
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from typing import Optional, Tuple
from dataclasses import dataclass

from videostabilizer.utils.logging import get_logger

logger = get_logger(__name__)


@dataclass
class EnhancementConfig:
    enable_super_resolution: bool = False
    sr_scale: int = 2
    enable_deblur: bool = False
    enable_denoise: bool = False
    enable_color_correction: bool = False
    preserve_original_colors: bool = True


class SuperResolutionNet(nn.Module):
    """Lightweight super-resolution (ESRGAN-style)"""
    
    def __init__(self, scale: int = 2, num_blocks: int = 16):
        super().__init__()
        self.scale = scale
        
        # Shallow feature extraction
        self.shallow = nn.Conv2d(3, 64, 3, 1, 1)
        
        # Residual blocks
        self.blocks = nn.ModuleList([
            self._make_residual_block(64) for _ in range(num_blocks)
        ])
        
        # Upsampling
        self.upsample = nn.Sequential(
            nn.Conv2d(64, 64 * scale * scale, 3, 1, 1),
            nn.PixelShuffle(scale),
            nn.Conv2d(64, 64, 3, 1, 1),
            nn.ReLU(inplace=True),
        )
        
        # Output
        self.output = nn.Conv2d(64, 3, 3, 1, 1)
    
    def _make_residual_block(self, channels: int):
        return nn.Sequential(
            nn.Conv2d(channels, channels, 3, 1, 1),
            nn.ReLU(inplace=True),
            nn.Conv2d(channels, channels, 3, 1, 1),
        )
    
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        feat = self.shallow(x)
        res = feat
        for block in self.blocks:
            res = block(res) + res
        feat = feat + res
        feat = self.upsample(feat)
        return torch.tanh(self.output(feat))


class DeblurNet(nn.Module):
    """Motion deblur network (NAFNet-style lightweight)"""
    
    def __init__(self):
        super().__init__()
        
        self.enc1 = self._block(3, 32)
        self.enc2 = self._block(32, 64, down=True)
        self.enc3 = self._block(64, 128, down=True)
        
        self.middle = nn.Sequential(*[self._block(128, 128) for _ in range(4)])
        
        self.dec3 = self._block(256, 64, up=True)
        self.dec2 = self._block(128, 32, up=True)
        self.dec1 = self._block(64, 32)
        
        self.output = nn.Conv2d(32, 3, 3, 1, 1)
    
    def _block(self, in_c, out_c, down=False, up=False):
        layers = []
        if down:
            layers.append(nn.Conv2d(in_c, out_c, 4, 2, 1))
        elif up:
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
    
    def forward(self, x):
        e1 = self.enc1(x)
        e2 = self.enc2(e1)
        e3 = self.enc3(e2)
        
        m = self.middle(e3)
        
        d3 = self.dec3(torch.cat([m, e3], 1))
        d2 = self.dec2(torch.cat([d3, e2], 1))
        d1 = self.dec1(torch.cat([d2, e1], 1))
        
        return torch.tanh(self.output(d1))


class VideoEnhancer:
    """Post-processing enhancements for stabilized video"""
    
    def __init__(self, config: EnhancementConfig, device: str = "cuda"):
        self.config = config
        self.device = torch.device(device)
        self._sr_model: Optional[SuperResolutionNet] = None
        self._deblur_model: Optional[DeblurNet] = None
        self._initialized = False
    
    def initialize(self) -> None:
        if self._initialized:
            return
        
        if self.config.enable_super_resolution:
            self._sr_model = SuperResolutionNet(scale=self.config.sr_scale).to(self.device)
            self._sr_model.eval()
            logger.info("Super-resolution model loaded", scale=self.config.sr_scale)
        
        if self.config.enable_deblur:
            self._deblur_model = DeblurNet().to(self.device)
            self._deblur_model.eval()
            logger.info("Deblur model loaded")
        
        self._initialized = True
    
    def enhance_frame(
        self,
        frame: np.ndarray,
        original_frame: Optional[np.ndarray] = None,
    ) -> np.ndarray:
        """Apply enhancements to a single frame"""
        if not self._initialized:
            self.initialize()
        
        result = frame.copy()
        
        # Convert to tensor
        tensor = self._frame_to_tensor(result)
        
        with torch.no_grad(), torch.autocast(device_type=self.device.type):
            # Super-resolution
            if self.config.enable_super_resolution and self._sr_model:
                tensor = self._sr_model(tensor)
            
            # Deblur
            if self.config.enable_deblur and self._deblur_model:
                tensor = self._deblur_model(tensor)
        
        result = self._tensor_to_frame(tensor)
        
        # Classical enhancements
        if self.config.enable_denoise:
            result = self._denoise_frame(result)
        
        if self.config.enable_color_correction and original_frame is not None:
            result = self._match_colors(result, original_frame)
        
        return result
    
    def enhance_batch(self, frames: list[np.ndarray]) -> list[np.ndarray]:
        """Enhance multiple frames efficiently"""
        if not frames:
            return []
        
        self.initialize()
        
        # Batch process for SR/Deblur
        tensors = torch.stack([self._frame_to_tensor(f) for f in frames]).to(self.device)
        
        with torch.no_grad(), torch.autocast(device_type=self.device.type):
            if self.config.enable_super_resolution and self._sr_model:
                tensors = self._sr_model(tensors)
            if self.config.enable_deblur and self._deblur_model:
                tensors = self._deblur_model(tensors)
        
        results = [self._tensor_to_frame(t) for t in tensors]
        
        # Post-process each
        for i, frame in enumerate(results):
            if self.config.enable_denoise:
                results[i] = self._denoise_frame(frame)
        
        return results
    
    def _frame_to_tensor(self, frame: np.ndarray) -> torch.Tensor:
        frame_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        tensor = torch.from_numpy(frame_rgb).permute(2, 0, 1).float() / 127.5 - 1.0
        return tensor.unsqueeze(0)
    
    def _tensor_to_frame(self, tensor: torch.Tensor) -> np.ndarray:
        tensor = (tensor.squeeze(0).clamp(-1, 1) + 1) * 127.5
        frame = tensor.byte().permute(1, 2, 0).cpu().numpy()
        return cv2.cvtColor(frame, cv2.COLOR_RGB2BGR)
    
    def _denoise_frame(self, frame: np.ndarray) -> np.ndarray:
        """Fast non-local means denoising"""
        return cv2.fastNlMeansDenoisingColored(frame, None, 3, 3, 7, 21)
    
    def _match_colors(self, frame: np.ndarray, reference: np.ndarray) -> np.ndarray:
        """Match color histogram to reference"""
        # Simple histogram matching in LAB space
        frame_lab = cv2.cvtColor(frame, cv2.COLOR_BGR2LAB)
        ref_lab = cv2.cvtColor(reference, cv2.COLOR_BGR2LAB)
        
        for i in range(3):
            frame_hist = cv2.calcHist([frame_lab], [i], None, [256], [0, 256])
            ref_hist = cv2.calcHist([ref_lab], [i], None, [256], [0, 256])
            
            # Compute CDF
            frame_cdf = frame_hist.cumsum() / frame_hist.sum()
            ref_cdf = ref_hist.cumsum() / ref_hist.sum()
            
            # Create lookup table
            lut = np.zeros(256, dtype=np.uint8)
            for j in range(256):
                lut[j] = np.argmin(np.abs(ref_cdf - frame_cdf[j]))
            
            frame_lab[:, :, i] = cv2.LUT(frame_lab[:, :, i], lut)
        
        return cv2.cvtColor(frame_lab, cv2.COLOR_LAB2BGR)


class MotionBlurReducer:
    """Reduce motion blur in stabilized frames"""
    
    def __init__(self, strength: float = 0.5):
        self.strength = strength
    
    def reduce_blur(self, frame: np.ndarray, motion_vector: Optional[Tuple[float, float]] = None) -> np.ndarray:
        """Apply deconvolution based on motion vector"""
        if motion_vector is None:
            return frame
        
        dx, dy = motion_vector
        length = np.sqrt(dx*dx + dy*dy)
        
        if length < 1.0:
            return frame
        
        # Create motion blur kernel
        kernel_size = max(3, int(length * 2) | 1)
        kernel = np.zeros((kernel_size, kernel_size), dtype=np.float32)
        
        # Draw line kernel
        center = kernel_size // 2
        angle = np.arctan2(dy, dx)
        for i in range(kernel_size):
            x = int(center + (i - center) * np.cos(angle))
            y = int(center + (i - center) * np.sin(angle))
            if 0 <= x < kernel_size and 0 <= y < kernel_size:
                kernel[y, x] = 1.0
        
        kernel /= kernel.sum()
        
        # Wiener deconvolution (simplified)
        # In practice, use more sophisticated methods
        deblurred = cv2.filter2D(frame, -1, kernel * self.strength + 
                                 (1 - self.strength) * np.eye(kernel_size, dtype=np.float32)[kernel_size//2])
        
        return deblurred


def create_enhancer(config: Optional[dict] = None) -> VideoEnhancer:
    """Factory for video enhancer"""
    enh_config = EnhancementConfig(**(config or {}))
    return VideoEnhancer(enh_config)