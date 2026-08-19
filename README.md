# Video Stabilizer

Production-grade AI service that transforms shaky phone videos into smooth, stable footage by removing hand movement using state-of-the-art computer vision and deep learning algorithms.

## Features

- **Multiple Algorithms**: Traditional CV (ORB/SIFT), Deep Learning (RAFT, StableNet, DIFRINT), Hybrid
- **GPU Acceleration**: CUDA, TensorRT (FP16/INT8), NVENC encoding
- **Distributed Processing**: Redis/Celery or Ray for horizontal scaling
- **Production Ready**: Kubernetes, Docker, Prometheus/Grafana monitoring
- **Async API**: FastAPI with WebSocket progress streaming
- **Rolling Shutter Correction**: Automatic detection and correction

## Quick Start

### Docker Compose (Development)

```bash
cd docker
docker-compose up -d
```

API will be available at `http://localhost:8000/docs`

### Kubernetes (Production)

```bash
cd k8s/base
kustomize build . | kubectl apply -f -
```

### CLI Usage

```bash
# Install
pip install -e ".[dev]"

# Stabilize a video
videostabilizer stabilize input.mp4 output.mp4 --algorithm hybrid --strength 0.8

# Start API server
videostabilizer serve --host 0.0.0.0 --port 8000
```

## Architecture

```
┌─────────────┐     ┌─────────────┐     ┌──────────────────┐
│   Client    │────▶│  API Gateway │────▶│  Job Queue (Redis) │
└─────────────┘     └─────────────┘     └────────┬─────────┘
                                                  │
                    ┌─────────────────────────────┼─────────────┐
                    ▼                             ▼             ▼
            ┌───────────────┐            ┌───────────────┐ ┌───────────────┐
            │ Worker (CPU)  │            │ Worker (GPU)  │ │ Worker (GPU)  │
            │ Traditional   │            │ RAFT/StableNet│ │ DIFRINT       │
            └───────┬───────┘            └───────┬───────┘ └───────┬───────┘
                    │                            │                 │
                    └────────────────────────────┼─────────────────┘
                                                 ▼
                                        ┌───────────────┐
                                        │ Object Storage │
                                        │   (S3/MinIO)   │
                                        └───────────────┘
```

## Algorithms

| Algorithm | Type | Speed | Quality | GPU Required |
|-----------|------|-------|---------|--------------|
| Traditional | Feature-based | Fast | Good | No |
| RAFT | Optical Flow | Medium | Excellent | Yes |
| StableNet | End-to-end DL | Medium | Excellent | Yes |
| DIFRINT | Frame Interpolation | Slow | Best | Yes |
| Hybrid | Traditional + DL | Fast | Excellent | Optional |

## API Endpoints

### Submit Job
```bash
POST /api/v1/jobs
{
  "input_url": "s3://bucket/video.mp4",
  "algorithm": "hybrid",
  "strength": 0.8,
  "output_format": "mp4",
  "rolling_shutter_correction": true
}
```

### Get Status
```bash
GET /api/v1/jobs/{job_id}
```

### WebSocket Progress
```bash
WS /api/v1/jobs/{job_id}/stream
```

## Configuration

Environment variables:

```bash
# App
ENVIRONMENT=production
DEBUG=false
SECRET_KEY=your-secret-key

# Database
DATABASE_URL=postgresql+asyncpg://user:pass@host:5432/db

# Redis
REDIS_URL=redis://localhost:6379/0
CELERY_BROKER_URL=redis://localhost:6379/1

# Storage
STORAGE_TYPE=s3
STORAGE_S3_BUCKET=my-bucket
STORAGE_S3_REGION=us-east-1

# GPU
GPU_ENABLED=true
GPU_DEVICE_IDS=0,1
TENSORRT_ENABLED=true
TENSORRT_PRECISION=fp16

# Models
MODELS_DIR=/models
DIFRINT_MODEL_PATH=/models/difrint.pth
```

## Monitoring

- **Prometheus**: `http://localhost:9090`
- **Grafana**: `http://localhost:3000` (admin/admin)
- **Metrics**: `/api/v1/metrics` (Prometheus format)

## Development

### Running Tests

```bash
pytest tests/ -v --cov=videostabilizer
```

### Code Quality

```bash
ruff check src/
ruff format src/
mypy src/
```

### Adding New Algorithms

1. Implement `StabilizationAlgorithm` protocol in `algorithms/`
2. Register in `algorithms/registry.py`
3. Add config in `create_default_config()`
4. Write tests in `tests/unit/test_algorithms.py`

## Deployment

### Requirements

- Kubernetes 1.28+
- NVIDIA GPU Operator (for GPU workloads)
- NFS/CSI driver for shared storage
- cert-manager for TLS

### Scaling

```yaml
# HPA automatically scales based on:
# - CPU/Memory utilization
# - HTTP request rate
# - Queue depth (custom metric)
```

## License

MIT License - see LICENSE file for details.