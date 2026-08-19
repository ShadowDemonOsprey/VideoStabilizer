# Algorithm Comparison Guide

Understanding the different stabilization algorithms to choose the best one for your use case.

## Algorithm Overview

### Traditional (Feature-Based)
**Best for:** Quick processing, CPU-only environments, simple handheld shake

**How it works:**
1. Detects feature points (ORB/SIFT/AKAZE) in each frame
2. Matches features between consecutive frames
3. Estimates camera motion using RANSAC
4. Smooths trajectory with Gaussian/exponential filtering
5. Warps frames to stabilized positions

**Pros:**
- ⚡ Very fast (30-60 FPS on CPU)
- 💰 No GPU required
- 🔧 Tunable parameters
- 📦 Lightweight deployment

**Cons:**
- ❌ Struggles with motion blur
- ❌ Fails in low-texture scenes
- ❌ No rolling shutter correction (basic)
- ❌ Limited handling of parallax

**Configuration:**
```python
{
    "feature_detector": "ORB",      # ORB, SIFT, AKAZE
    "max_features": 2000,           # Features per frame
    "match_ratio": 0.75,            # Lowe's ratio test
    "ransac_threshold": 3.0,        # RANSAC reprojection threshold
    "smoothing_method": "gaussian", # gaussian, kalman, exponential
    "smoothing_window": 30          # Frames for smoothing
}
```

---

### Hybrid (Traditional + Deep Learning)
**Best for:** Production use, balanced quality/speed, varied content

**How it works:**
1. **Global motion**: Traditional feature-based for robust camera trajectory
2. **Local refinement**: Deep optical flow (RAFT) for residual motion
3. **Fusion**: Combines global + local with learned weights
4. **Rolling shutter**: Optional per-scanline correction

**Pros:**
- ⚡ Fast (20-30 FPS on GPU)
- 🎯 Excellent quality for most content
- 🔄 Handles rolling shutter
- 🛡️ Robust fallback to traditional

**Cons:**
- ❌ Requires GPU for best performance
- ❌ More complex deployment
- ❌ Model weights needed

**Configuration:**
```python
{
    "global_method": "traditional",
    "global_config": {
        "feature_detector": "ORB",
        "max_features": 3000
    },
    "local_method": "raft",
    "local_model_path": "/models/raft.pth",
    "fusion_weight_global": 0.7,
    "fusion_weight_local": 0.3,
    "rolling_shutter_correction": true,
    "smoothing_method": "gaussian",
    "smoothing_window": 30
}
```

---

### RAFT (Recurrent All-Pairs Field Transforms)
**Best for:** High-quality optical flow, research, maximum motion accuracy

**How it works:**
1. Builds correlation pyramid between frame pairs
2. Iteratively refines flow using GRU update operator
3. Predicts dense per-pixel motion vectors
4. Converts flow to camera motion

**Pros:**
- 🎯 State-of-the-art optical flow accuracy
- 📐 Dense motion estimation
- 🔬 Handles complex motion patterns

**Cons:**
- 🐌 Slow (8-15 FPS on GPU)
- 💾 High memory usage
- 🎮 Requires modern GPU (8GB+ VRAM)

**Configuration:**
```python
{
    "small": false,  # Use RAFT-Small for speed
    "iters": 12,     # Refinement iterations
}
```

---

### StableNet (End-to-End Learned)
**Best for:** Learned stabilization, automatic parameter tuning

**How it works:**
1. Encoder-decoder architecture (U-Net style)
2. Takes consecutive frames as input
3. Directly predicts stabilized frame
4. Auxiliary trajectory regression head

**Pros:**
- 🤖 Fully learned, minimal tuning
- ⚡ Fast inference (10 FPS on GPU)
- 🎨 Learns optimal stabilization

**Cons:**
- 📦 Requires training data
- ❓ Black-box behavior
- 🔄 May hallucinate content

**Configuration:**
```python
{
    "model_path": "/models/stable_net.pth",
}
```

---

### DIFRINT (Deep Iterative Frame Interpolation)
**Best for:** Maximum quality, cinematic content, offline processing

**How it works:**
1. Google Research method (CVPR 2022)
2. Iteratively interpolates frames
3. Uses learned frame synthesis
4. Optimizes for temporal consistency

**Pros:**
- 🏆 Best visual quality
- 🎬 Cinematic results
- ⏱️ Handles large motions

**Cons:**
- 🐌 Very slow (2-5 FPS on GPU)
- 💾 Very high memory (16GB+ VRAM)
- ⏰ Long processing times

**Configuration:**
```python
{
    "model_path": "/models/difrint.pth",
    "interpolation_steps": 4,
}
```

---

## Performance Comparison

| Metric | Traditional | Hybrid | RAFT | StableNet | DIFRINT |
|--------|-------------|--------|------|-----------|---------|
| **Speed (1080p, GPU)** | 60 FPS | 25 FPS | 12 FPS | 10 FPS | 3 FPS |
| **Speed (1080p, CPU)** | 30 FPS | 5 FPS | 2 FPS | 2 FPS | 1 FPS |
| **Motion Smoothness** | 0.15 | 0.08 | 0.06 | 0.07 | 0.04 |
| **Distortion** | 0.08 | 0.04 | 0.03 | 0.04 | 0.02 |
| **Crop Ratio** | 0.82 | 0.88 | 0.90 | 0.89 | 0.92 |
| **Rolling Shutter** | Basic | ✅ Full | ❌ No | ❌ No | ✅ Full |
| **VRAM (1080p)** | 0.5 GB | 2 GB | 4 GB | 3 GB | 8 GB |
| **Model Size** | N/A | 50 MB | 120 MB | 80 MB | 200 MB |

---

## Quality Metrics Explained

### Motion Smoothness (0-1, lower is better)
Standard deviation of frame-to-frame displacement after stabilization. Lower = smoother.

### Distortion Score (0-1, lower is better)
Geometric distortion from non-rigid transformations. Measures orthogonality and scale consistency.

### Crop Ratio (0-1, higher is better)
Fraction of original frame retained after stabilization. Higher = less zoom.

### PSNR (dB, higher is better)
Peak Signal-to-Noise Ratio vs original. >35dB = excellent.

### SSIM (0-1, higher is better)
Structural Similarity Index. >0.95 = excellent.

---

## Decision Matrix

```
START: What's your priority?
│
├─ SPEED → Traditional (CPU) or Hybrid (GPU)
│
├─ QUALITY → DIFRINT (offline) or Hybrid/RAFT (online)
│
├─ BALANCE → Hybrid (recommended default)
│
├─ NO GPU → Traditional only
│
├─ ROLLING SHUTTER → Hybrid or DIFRINT
│
├─ LOW TEXTURE → Hybrid (global helps)
│
├─ LARGE MOTIONS → DIFRINT or Hybrid
│
├─ REAL-TIME → Traditional or Hybrid
│
└─ BATCH/ARCHIVE → DIFRINT for best quality
```

---

## A/B Testing Recommendations

For production deployment, run A/B tests:

```python
# Experiment configuration
experiment = ab_test_manager.create_experiment(
    name="Algorithm Comparison Q1 2024",
    description="Compare Hybrid vs Traditional for mobile videos",
    tenant_id="your-tenant",
    variants=[
        {
            "id": "control",
            "name": "Traditional",
            "config": {"algorithm": "traditional"},
            "traffic_percentage": 50,
            "is_control": true,
        },
        {
            "id": "treatment",
            "name": "Hybrid",
            "config": {"algorithm": "hybrid"},
            "traffic_percentage": 50,
        },
    ],
    traffic_allocation="bayesian",  # Auto-optimize
    target_tenant_tiers=["professional", "enterprise"],
    min_sample_size=1000,
)
```

---

## Custom Algorithm Development

To add a new algorithm:

1. **Implement the protocol:**
```python
from videostabilizer.algorithms.base import StabilizationAlgorithm

class MyCustomAlgorithm:
    @property
    def algorithm_type(self) -> AlgorithmType:
        return AlgorithmType.CUSTOM
    
    @property
    def name(self) -> str:
        return "My Custom Algorithm"
    
    def initialize(self):
        # Load models, compile kernels
        pass
    
    def estimate_motion(self, frames, **kwargs):
        # Return list of 3x3 transform matrices
        pass
    
    def smooth_trajectory(self, transforms, strength, **kwargs):
        # Return smoothed transforms
        pass
    
    def apply_stabilization(self, frames, transforms, crop_factor, **kwargs):
        # Return StabilizationResult
        pass
```

2. **Register in registry:**
```python
from videostabilizer.algorithms.registry import register_algorithm
register_algorithm(AlgorithmType.CUSTOM, create_my_custom_algorithm)
```

3. **Add default config:**
```python
# In registry.py
AlgorithmType.CUSTOM: {
    "param1": "value1",
}
```

---

## Benchmarking Your Videos

Run the benchmark tool:

```bash
# Benchmark all algorithms on your content
videostabilizer benchmark ./test_videos/ --output ./benchmark_results/

# Compare specific algorithms
videostabilizer benchmark ./video.mp4 --algorithms traditional,hybrid,raft --iterations 3
```

Results include:
- Processing time per frame
- Quality metrics (PSNR, SSIM, smoothness)
- GPU/CPU utilization
- Memory usage
- Output video for visual comparison

---

## Recommendations by Use Case

| Use Case | Recommended Algorithm | Strength | Notes |
|----------|----------------------|----------|-------|
| **Mobile app (real-time)** | Traditional | 0.7 | CPU only, <30ms/frame |
| **Social media upload** | Hybrid | 0.8 | Best balance |
| **Action camera (GoPro)** | Hybrid + RS | 0.85 | Rolling shutter critical |
| **Drone footage** | Hybrid | 0.75 | Parallax handling |
| **Cinematic/film** | DIFRINT | 0.9 | Offline, quality first |
| **Security cameras** | Traditional | 0.6 | 24/7, CPU efficient |
| **Live streaming** | Traditional/RT | 0.7 | Low latency |
| **Archival restoration** | DIFRINT | 0.9 | Maximum quality |
| **Sports/action** | RAFT/Hybrid | 0.85 | Fast motion handling |
| **Vlog/selfie** | Hybrid | 0.8 | Rolling shutter + face stability |