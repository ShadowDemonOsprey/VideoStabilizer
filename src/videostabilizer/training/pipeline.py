from __future__ import annotations

import asyncio
import json
import os
import shutil
from dataclasses import dataclass, field
from datetime import datetime
from pathlib import Path
from typing import Dict, List, Optional, Any
from enum import Enum

import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader, Dataset
from torch.utils.tensorboard import SummaryWriter

from videostabilizer.algorithms.deep_learning import FlowNet, StabilizationNet
from videostabilizer.utils.logging import get_logger
from videostabilizer.enterprise.multitenancy import tenant_manager, Tenant

logger = get_logger(__name__)


class ModelType(str, Enum):
    FLOWNET = "flownet"
    STABLENET = "stablenet"
    DIFRINT = "difrint"


class TrainingStatus(str, Enum):
    PENDING = "pending"
    PREPARING = "preparing"
    TRAINING = "training"
    VALIDATING = "validating"
    COMPLETED = "completed"
    FAILED = "failed"
    CANCELLED = "cancelled"


@dataclass
class TrainingConfig:
    model_type: ModelType
    model_name: str
    tenant_id: str
    
    # Data
    train_data_path: Path
    val_data_path: Optional[Path] = None
    synthetic_data_ratio: float = 0.3
    
    # Training
    epochs: int = 100
    batch_size: int = 16
    learning_rate: float = 1e-4
    weight_decay: float = 1e-5
    gradient_clip: float = 1.0
    
    # Optimization
    optimizer: str = "adamw"
    scheduler: str = "cosine"
    warmup_epochs: int = 5
    mixed_precision: bool = True
    
    # Model
    pretrained_path: Optional[Path] = None
    freeze_backbone: bool = False
    
    # Augmentation
    random_crop: bool = True
    crop_size: tuple = (256, 256)
    color_jitter: float = 0.1
    motion_augmentation: bool = True
    
    # Checkpointing
    save_every_n_epochs: int = 10
    keep_best_n: int = 3
    early_stopping_patience: int = 20
    
    # Distributed
    distributed: bool = False
    world_size: int = 1
    rank: int = 0


@dataclass
class TrainingJob:
    id: str
    config: TrainingConfig
    status: TrainingStatus = TrainingStatus.PENDING
    created_at: datetime = field(default_factory=datetime.now)
    started_at: Optional[datetime] = None
    completed_at: Optional[datetime] = None
    
    # Progress
    current_epoch: int = 0
    total_epochs: int = 0
    best_val_loss: float = float('inf')
    best_epoch: int = 0
    
    # Metrics
    train_losses: List[float] = field(default_factory=list)
    val_losses: List[float] = field(default_factory=list)
    learning_rates: List[float] = field(default_factory=list)
    
    # Artifacts
    checkpoint_dir: Optional[Path] = None
    best_model_path: Optional[Path] = None
    tensorboard_dir: Optional[Path] = None
    
    # Error
    error_message: Optional[str] = None


class StabilizationDataset(Dataset):
    """Dataset for video stabilization training"""
    
    def __init__(
        self,
        data_path: Path,
        crop_size: tuple = (256, 256),
        augment: bool = True,
        synthetic_ratio: float = 0.0,
    ):
        self.data_path = data_path
        self.crop_size = crop_size
        self.augment = augment
        self.synthetic_ratio = synthetic_ratio
        
        # Load metadata
        self.samples = self._load_samples()
        logger.info(f"Loaded {len(self.samples)} samples from {data_path}")
    
    def _load_samples(self) -> List[Dict]:
        samples = []
        
        # Look for paired stable/unstable videos
        for video_file in self.data_path.rglob("*.mp4"):
            if "_stable" in video_file.stem or "_unstable" in video_file.stem:
                continue
            
            # Check for corresponding stable version
            stable_name = video_file.stem + "_stable" + video_file.suffix
            stable_path = video_file.parent / stable_name
            
            if stable_path.exists():
                samples.append({
                    "unstable": str(video_file),
                    "stable": str(stable_path),
                    "type": "real",
                })
            elif self.synthetic_ratio > 0:
                # Generate synthetic unstable from stable
                samples.append({
                    "stable": str(video_file),
                    "type": "synthetic",
                })
        
        return samples
    
    def __len__(self) -> int:
        return len(self.samples)
    
    def __getitem__(self, idx: int) -> Dict[str, torch.Tensor]:
        sample = self.samples[idx]
        
        if sample["type"] == "real":
            unstable_frames = self._load_video(sample["unstable"])
            stable_frames = self._load_video(sample["stable"])
        else:
            # Generate synthetic unstable
            stable_frames = self._load_video(sample["stable"])
            unstable_frames = self._add_synthetic_shake(stable_frames)
        
        # Random crop
        if self.augment and self.crop_size:
            h, w = self.crop_size
            unstable_frames = self._random_crop(unstable_frames, h, w)
            stable_frames = self._random_crop(stable_frames, h, w)
        
        return {
            "unstable": unstable_frames,
            "stable": stable_frames,
        }
    
    def _load_video(self, path: str, max_frames: int = 30) -> torch.Tensor:
        import cv2
        cap = cv2.VideoCapture(path)
        frames = []
        
        while len(frames) < max_frames:
            ret, frame = cap.read()
            if not ret:
                break
            frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            frames.append(frame)
        
        cap.release()
        
        if not frames:
            # Return dummy
            return torch.zeros(3, *self.crop_size)
        
        # Convert to tensor [T, C, H, W]
        tensor = torch.stack([
            torch.from_numpy(f).permute(2, 0, 1).float() / 255.0
            for f in frames
        ])
        return tensor
    
    def _add_synthetic_shake(self, stable_frames: torch.Tensor) -> torch.Tensor:
        # Add synthetic camera shake
        T, C, H, W = stable_frames.shape
        unstable = stable_frames.clone()
        
        # Generate random trajectory
        trajectory = torch.randn(T, 3) * 5.0  # pixels
        trajectory = trajectory.cumsum(dim=0)
        
        # Apply affine transforms
        for t in range(T):
            tx, ty, rot = trajectory[t]
            # Apply transform (simplified)
            # Real implementation would use kornia or custom warp
        
        return unstable
    
    def _random_crop(self, frames: torch.Tensor, h: int, w: int) -> torch.Tensor:
        _, _, H, W = frames.shape
        if H <= h or W <= w:
            return frames
        
        top = torch.randint(0, H - h + 1, (1,)).item()
        left = torch.randint(0, W - w + 1, (1,)).item()
        return frames[:, :, top:top+h, left:left+w]


class ModelTrainer:
    """Handles model training with distributed support"""
    
    def __init__(self, job: TrainingJob, progress_callback: Optional[callable] = None):
        self.job = job
        self.config = job.config
        self.progress_callback = progress_callback
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self.model: Optional[nn.Module] = None
        self.optimizer: Optional[optim.Optimizer] = None
        self.scheduler: Optional[optim.lr_scheduler._LRScheduler] = None
        self.scaler = torch.cuda.amp.GradScaler(enabled=self.config.mixed_precision)
        self.writer: Optional[SummaryWriter] = None
        self._stop_requested = False
    
    def setup(self):
        """Setup model, data, optimizer"""
        # Create model
        if self.config.model_type == ModelType.FLOWNET:
            self.model = FlowNet(small=False)
        elif self.config.model_type in (ModelType.STABLENET, ModelType.DIFRINT):
            in_ch = 9 if self.config.model_type == ModelType.DIFRINT else 6
            self.model = StabilizationNet(in_channels=in_ch)
        else:
            raise ValueError(f"Unknown model type: {self.config.model_type}")
        
        # Load pretrained
        if self.config.pretrained_path and self.config.pretrained_path.exists():
            state_dict = torch.load(self.config.pretrained_path, map_location="cpu")
            self.model.load_state_dict(state_dict, strict=False)
            logger.info(f"Loaded pretrained weights from {self.config.pretrained_path}")
        
        if self.config.freeze_backbone:
            for param in self.model.parameters():
                param.requires_grad = False
            # Unfreeze last layers
            for param in self.model.output.parameters():
                param.requires_grad = True
        
        self.model = self.model.to(self.device)
        
        # Compile for faster training (PyTorch 2.0+)
        if hasattr(torch, "compile"):
            self.model = torch.compile(self.model)
        
        # Data
        train_dataset = StabilizationDataset(
            self.config.train_data_path,
            crop_size=self.config.crop_size,
            augment=True,
            synthetic_ratio=self.config.synthetic_data_ratio,
        )
        
        self.train_loader = DataLoader(
            train_dataset,
            batch_size=self.config.batch_size,
            shuffle=True,
            num_workers=4,
            pin_memory=True,
            drop_last=True,
        )
        
        if self.config.val_data_path:
            val_dataset = StabilizationDataset(
                self.config.val_data_path,
                crop_size=self.config.crop_size,
                augment=False,
            )
            self.val_loader = DataLoader(
                val_dataset,
                batch_size=self.config.batch_size,
                shuffle=False,
                num_workers=2,
                pin_memory=True,
            )
        else:
            self.val_loader = None
        
        # Optimizer
        if self.config.optimizer == "adamw":
            self.optimizer = optim.AdamW(
                self.model.parameters(),
                lr=self.config.learning_rate,
                weight_decay=self.config.weight_decay,
            )
        elif self.config.optimizer == "adam":
            self.optimizer = optim.Adam(
                self.model.parameters(),
                lr=self.config.learning_rate,
                weight_decay=self.config.weight_decay,
            )
        else:
            raise ValueError(f"Unknown optimizer: {self.config.optimizer}")
        
        # Scheduler
        total_steps = len(self.train_loader) * self.config.epochs
        warmup_steps = len(self.train_loader) * self.config.warmup_epochs
        
        if self.config.scheduler == "cosine":
            self.scheduler = optim.lr_scheduler.CosineAnnealingLR(
                self.optimizer, T_max=total_steps - warmup_steps
            )
        elif self.config.scheduler == "onecycle":
            self.scheduler = optim.lr_scheduler.OneCycleLR(
                self.optimizer,
                max_lr=self.config.learning_rate,
                total_steps=total_steps,
                pct_start=warmup_steps / total_steps,
            )
        
        # Tensorboard
        if self.job.tensorboard_dir:
            self.writer = SummaryWriter(str(self.job.tensorboard_dir))
        
        # Checkpoint dir
        self.job.checkpoint_dir.mkdir(parents=True, exist_ok=True)
    
    def train_epoch(self, epoch: int) -> Dict[str, float]:
        """Train for one epoch"""
        self.model.train()
        total_loss = 0.0
        num_batches = 0
        
        for batch_idx, batch in enumerate(self.train_loader):
            if self._stop_requested:
                break
            
            unstable = batch["unstable"].to(self.device)  # [B, T, C, H, W]
            stable = batch["stable"].to(self.device)
            
            # Use consecutive frames for flow estimation
            B, T, C, H, W = unstable.shape
            
            # Process pairs
            loss = 0.0
            for t in range(T - 1):
                frame1 = unstable[:, t]
                frame2 = unstable[:, t + 1]
                target = stable[:, t]
                
                self.optimizer.zero_grad()
                
                with torch.cuda.amp.autocast(enabled=self.config.mixed_precision):
                    if isinstance(self.model, FlowNet):
                        flow = self.model(frame1, frame2)
                        # Warp frame1 with flow to match frame2
                        # Loss against target
                        warped = self._warp(frame1, flow)
                        loss_t = nn.functional.mse_loss(warped, target)
                    else:
                        # StabilizationNet
                        input_pair = torch.cat([frame1, frame2], dim=1)
                        pred, traj = self.model(input_pair)
                        loss_t = nn.functional.mse_loss(pred, target)
                        
                        # Trajectory smoothness loss
                        if t > 0:
                            smooth_loss = nn.functional.mse_loss(traj, prev_traj)
                            loss_t += 0.1 * smooth_loss
                        prev_traj = traj.detach()
                
                self.scaler.scale(loss_t).backward()
                
                if self.config.gradient_clip > 0:
                    self.scaler.unscale_(self.optimizer)
                    torch.nn.utils.clip_grad_norm_(
                        self.model.parameters(), self.config.gradient_clip
                    )
                
                self.scaler.step(self.optimizer)
                self.scaler.update()
                
                if self.scheduler and self.config.scheduler != "cosine":
                    self.scheduler.step()
                
                loss += loss_t.item()
                num_batches += 1
            
            # Logging
            if batch_idx % 50 == 0:
                logger.info(f"Epoch {epoch}, Batch {batch_idx}, Loss: {loss/num_batches:.4f}")
        
        avg_loss = loss / max(num_batches, 1)
        
        if self.scheduler and self.config.scheduler == "cosine":
            self.scheduler.step()
        
        return {"train_loss": avg_loss}
    
    def validate(self) -> Dict[str, float]:
        """Validation epoch"""
        if not self.val_loader:
            return {}
        
        self.model.eval()
        total_loss = 0.0
        num_batches = 0
        
        with torch.no_grad():
            for batch in self.val_loader:
                unstable = batch["unstable"].to(self.device)
                stable = batch["stable"].to(self.device)
                
                B, T, C, H, W = unstable.shape
                loss = 0.0
                
                for t in range(T - 1):
                    frame1 = unstable[:, t]
                    frame2 = unstable[:, t + 1]
                    target = stable[:, t]
                    
                    with torch.cuda.amp.autocast(enabled=self.config.mixed_precision):
                        if isinstance(self.model, FlowNet):
                            flow = self.model(frame1, frame2)
                            warped = self._warp(frame1, flow)
                            loss_t = nn.functional.mse_loss(warped, target)
                        else:
                            input_pair = torch.cat([frame1, frame2], dim=1)
                            pred, _ = self.model(input_pair)
                            loss_t = nn.functional.mse_loss(pred, target)
                    
                    loss += loss_t.item()
                    num_batches += 1
        
        avg_loss = loss / max(num_batches, 1)
        return {"val_loss": avg_loss}
    
    def _warp(self, img: torch.Tensor, flow: torch.Tensor) -> torch.Tensor:
        """Warp image with optical flow"""
        B, C, H, W = img.shape
        
        # Create grid
        grid_y, grid_x = torch.meshgrid(
            torch.linspace(-1, 1, H, device=img.device),
            torch.linspace(-1, 1, W, device=img.device),
            indexing='ij'
        )
        grid = torch.stack([grid_x, grid_y], dim=0).unsqueeze(0).repeat(B, 1, 1, 1)
        
        # Normalize flow
        flow_norm = flow.clone()
        flow_norm[:, 0] = flow_norm[:, 0] * 2 / (W - 1)
        flow_norm[:, 1] = flow_norm[:, 1] * 2 / (H - 1)
        
        grid = grid + flow_norm
        grid = grid.permute(0, 2, 3, 1)
        
        warped = nn.functional.grid_sample(
            img, grid, mode='bilinear', padding_mode='border', align_corners=True
        )
        return warped
    
    def save_checkpoint(self, epoch: int, is_best: bool = False):
        """Save model checkpoint"""
        checkpoint = {
            "epoch": epoch,
            "model_state_dict": self.model.state_dict(),
            "optimizer_state_dict": self.optimizer.state_dict(),
            "scheduler_state_dict": self.scheduler.state_dict() if self.scheduler else None,
            "scaler_state_dict": self.scaler.state_dict(),
            "config": self.config.__dict__,
            "job_id": self.job.id,
        }
        
        # Regular checkpoint
        if epoch % self.config.save_every_n_epochs == 0:
            path = self.job.checkpoint_dir / f"checkpoint_epoch_{epoch}.pt"
            torch.save(checkpoint, path)
            logger.info(f"Saved checkpoint: {path}")
        
        # Best model
        if is_best:
            best_path = self.job.checkpoint_dir / "best_model.pt"
            torch.save(checkpoint, best_path)
            self.job.best_model_path = best_path
            logger.info(f"Saved best model: {best_path}")
        
        # Cleanup old checkpoints
        self._cleanup_checkpoints()
    
    def _cleanup_checkpoints(self):
        """Keep only best N checkpoints"""
        checkpoints = sorted(self.job.checkpoint_dir.glob("checkpoint_epoch_*.pt"))
        if len(checkpoints) > self.config.keep_best_n:
            for cp in checkpoints[:-self.config.keep_best_n]:
                cp.unlink()
    
    def train(self) -> TrainingJob:
        """Main training loop"""
        self.job.status = TrainingStatus.TRAINING
        self.job.started_at = datetime.now()
        self.job.total_epochs = self.config.epochs
        
        logger.info(f"Starting training job {self.job.id}")
        
        for epoch in range(self.config.epochs):
            if self._stop_requested:
                self.job.status = TrainingStatus.CANCELLED
                break
            
            self.job.current_epoch = epoch + 1
            
            # Train
            train_metrics = self.train_epoch(epoch)
            self.job.train_losses.append(train_metrics["train_loss"])
            
            # Validate
            val_metrics = {}
            if self.val_loader and (epoch + 1) % 5 == 0:
                self.job.status = TrainingStatus.VALIDATING
                val_metrics = self.validate()
                self.job.val_losses.append(val_metrics.get("val_loss", 0))
                
                # Check for best model
                is_best = val_metrics.get("val_loss", float('inf')) < self.job.best_val_loss
                if is_best:
                    self.job.best_val_loss = val_metrics["val_loss"]
                    self.job.best_epoch = epoch + 1
                
                self.save_checkpoint(epoch + 1, is_best=is_best)
            
            # Learning rate
            current_lr = self.optimizer.param_groups[0]["lr"]
            self.job.learning_rates.append(current_lr)
            
            # Tensorboard logging
            if self.writer:
                self.writer.add_scalar("Loss/train", train_metrics["train_loss"], epoch)
                if val_metrics:
                    self.writer.add_scalar("Loss/val", val_metrics.get("val_loss", 0), epoch)
                self.writer.add_scalar("LR", current_lr, epoch)
            
            # Progress callback
            if self.progress_callback:
                asyncio.run(self.progress_callback(
                    self.job.id,
                    (epoch + 1) / self.config.epochs * 100,
                    train_metrics,
                    val_metrics,
                ))
            
            # Early stopping
            if epoch - self.job.best_epoch >= self.config.early_stopping_patience:
                logger.info(f"Early stopping at epoch {epoch + 1}")
                break
        
        self.job.completed_at = datetime.now()
        self.job.status = TrainingStatus.COMPLETED
        
        if self.writer:
            self.writer.close()
        
        logger.info(f"Training completed for job {self.job.id}")
        return self.job
    
    def stop(self):
        """Request training stop"""
        self._stop_requested = True


class TrainingPipeline:
    """Manages training jobs"""
    
    def __init__(self):
        self.jobs: Dict[str, TrainingJob] = {}
        self.trainers: Dict[str, ModelTrainer] = {}
    
    def create_job(self, config: TrainingConfig) -> TrainingJob:
        job_id = f"train_{config.model_type.value}_{datetime.now().strftime('%Y%m%d_%H%M%S')}"
        
        job = TrainingJob(
            id=job_id,
            config=config,
        )
        
        # Setup directories
        base_dir = Path(f"./training_runs/{job_id}")
        job.checkpoint_dir = base_dir / "checkpoints"
        job.tensorboard_dir = base_dir / "tensorboard"
        
        self.jobs[job_id] = job
        return job
    
    async def start_job(self, job_id: str) -> TrainingJob:
        job = self.jobs.get(job_id)
        if not job:
            raise ValueError(f"Job not found: {job_id}")
        
        trainer = ModelTrainer(job, progress_callback=self._progress_callback)
        self.trainers[job_id] = trainer
        
        trainer.setup()
        result = await asyncio.get_event_loop().run_in_executor(None, trainer.train)
        
        del self.trainers[job_id]
        return result
    
    def cancel_job(self, job_id: str) -> bool:
        trainer = self.trainers.get(job_id)
        if trainer:
            trainer.stop()
            return True
        return False
    
    def get_job(self, job_id: str) -> Optional[TrainingJob]:
        return self.jobs.get(job_id)
    
    def list_jobs(self) -> List[TrainingJob]:
        return list(self.jobs.values())
    
    async def _progress_callback(
        self,
        job_id: str,
        progress: float,
        train_metrics: Dict,
        val_metrics: Dict,
    ):
        """Handle progress updates"""
        job = self.jobs.get(job_id)
        if job:
            # Update tenant usage
            tenant_manager.record_usage(
                job.config.tenant_id,
                gpu_seconds=int(3600 * progress / 100),  # Estimate
                api_calls=1,
            )


# Global training pipeline
training_pipeline = TrainingPipeline()


async def create_training_job(
    model_type: ModelType,
    model_name: str,
    tenant_id: str,
    train_data_path: str,
    **kwargs,
) -> TrainingJob:
    """Create and start a training job"""
    config = TrainingConfig(
        model_type=model_type,
        model_name=model_name,
        tenant_id=tenant_id,
        train_data_path=Path(train_data_path),
        **kwargs,
    )
    
    job = training_pipeline.create_job(config)
    return await training_pipeline.start_job(job.id)