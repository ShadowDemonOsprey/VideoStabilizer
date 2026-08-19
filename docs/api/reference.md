# Video Stabilizer API Reference

**Base URL:** `https://api.videostabilizer.ai/api/v1`

**Authentication:** Bearer token (JWT)

## Authentication

All API endpoints require authentication via JWT token in the Authorization header:

```
Authorization: Bearer <your-jwt-token>
```

## Rate Limits

- **Free tier:** 100 requests/minute
- **Starter:** 1,000 requests/minute
- **Professional:** 10,000 requests/minute
- **Enterprise:** Custom limits

Rate limit headers:
- `X-RateLimit-Limit`: Maximum requests allowed
- `X-RateLimit-Remaining`: Requests remaining in window
- `X-RateLimit-Reset`: Unix timestamp when limit resets

## Endpoints

### Jobs

#### Create Stabilization Job

```http
POST /jobs
Content-Type: application/json
Authorization: Bearer <token>

{
  "input_url": "s3://bucket/video.mp4",
  "algorithm": "hybrid",
  "strength": 0.8,
  "output_format": "mp4",
  "output_codec": "h264",
  "output_resolution": "1080p",
  "rolling_shutter_correction": true,
  "crop_factor": 0.1,
  "callback_url": "https://your-app.com/webhook",
  "priority": 0
}
```

**Response:** `202 Accepted`

```json
{
  "job_id": "550e8400-e29b-41d4-a716-446655440000",
  "status": "queued",
  "message": "Job queued for processing",
  "created_at": "2024-01-15T10:30:00Z",
  "estimated_duration_seconds": 60
}
```

#### Get Job Status

```http
GET /jobs/{job_id}
Authorization: Bearer <token>
```

**Response:** `200 OK`

```json
{
  "job_id": "550e8400-e29b-41d4-a716-446655440000",
  "status": "completed",
  "output_url": "https://cdn.videostabilizer.ai/output/550e8400-e29b-41d4-a716-446655440000.mp4",
  "output_path": "/data/videos/550e8400-e29b-41d4-a716-446655440000.mp4",
  "processing_time_seconds": 45.2,
  "input_metadata": {
    "width": 1920,
    "height": 1080,
    "fps": 30.0,
    "duration_seconds": 10.0,
    "total_frames": 300,
    "codec": "h264",
    "bitrate": 5000000,
    "format": "mp4",
    "file_size_bytes": 6250000
  },
  "output_metadata": {
    "width": 1920,
    "height": 1080,
    "fps": 30.0,
    "duration_seconds": 10.0,
    "total_frames": 300,
    "codec": "h264",
    "bitrate": 4800000,
    "format": "mp4",
    "file_size_bytes": 6000000
  },
  "algorithm_used": "hybrid",
  "metrics": {
    "motion_smoothness": 0.12,
    "distortion_score": 0.05,
    "crop_ratio": 0.85,
    "psnr": 38.5,
    "ssim": 0.98,
    "processing_fps": 25.0
  },
  "created_at": "2024-01-15T10:30:00Z",
  "completed_at": "2024-01-15T10:30:45Z"
}
```

#### Get Job Progress (Polling)

```http
GET /jobs/{job_id}/progress
Authorization: Bearer <token>
```

**Response:** `200 OK`

```json
{
  "job_id": "550e8400-e29b-41d4-a716-446655440000",
  "status": "processing",
  "progress_percent": 65.5,
  "current_stage": "stabilizing",
  "frames_processed": 196,
  "total_frames": 300,
  "elapsed_seconds": 30.2,
  "estimated_remaining_seconds": 16.1
}
```

#### Stream Job Progress (WebSocket)

```http
GET /jobs/{job_id}/stream
Upgrade: websocket
Authorization: Bearer <token>
```

**Messages:**

```json
{
  "job_id": "550e8400-e29b-41d4-a716-446655440000",
  "status": "processing",
  "progress_percent": 65.5,
  "current_stage": "stabilizing",
  "frames_processed": 196,
  "total_frames": 300,
  "elapsed_seconds": 30.2
}
```

#### Cancel Job

```http
DELETE /jobs/{job_id}
Authorization: Bearer <token>
```

**Response:** `200 OK`

```json
{
  "message": "Job cancelled",
  "job_id": "550e8400-e29b-41d4-a716-446655440000"
}
```

#### List Jobs

```http
GET /jobs?status=completed&limit=50&offset=0
Authorization: Bearer <token>
```

**Response:** `200 OK`

```json
{
  "jobs": [...],
  "total": 150,
  "limit": 50,
  "offset": 0
}
```

### Models

#### List Available Algorithms

```http
GET /models
Authorization: Bearer <token>
```

**Response:** `200 OK`

```json
{
  "algorithms": [
    {
      "type": "traditional",
      "name": "Traditional CV",
      "description": "Feature-based stabilization using ORB/SIFT"
    },
    {
      "type": "hybrid",
      "name": "Hybrid",
      "description": "Traditional global + Deep Learning local refinement"
    },
    {
      "type": "raft",
      "name": "RAFT Optical Flow",
      "description": "Deep optical flow for motion estimation"
    },
    {
      "type": "stable_net",
      "name": "StableNet",
      "description": "End-to-end learned stabilization"
    }
  ]
}
```

### Health & Monitoring

#### Health Check

```http
GET /health
```

**Response:** `200 OK`

```json
{
  "status": "healthy",
  "version": "0.1.0",
  "uptime_seconds": 86400,
  "checks": {
    "database": true,
    "redis": true,
    "storage": true,
    "gpu": true
  },
  "gpu_available": true,
  "gpu_count": 4,
  "gpu_memory_free_mb": [8192, 8192, 8192, 8192],
  "cpu_percent": 25.5,
  "memory_percent": 45.2,
  "disk_percent": 30.1,
  "active_jobs": 3,
  "queued_jobs": 7
}
```

#### Prometheus Metrics

```http
GET /metrics
```

Returns Prometheus-formatted metrics.

## Error Responses

All errors follow this format:

```json
{
  "detail": "Error description",
  "error_code": "ERROR_CODE",
  "status_code": 400
}
```

Common error codes:
- `VALIDATION_ERROR` - Request validation failed
- `NOT_FOUND` - Resource not found
- `QUOTA_EXCEEDED` - Rate limit or quota exceeded
- `UNAUTHORIZED` - Invalid or missing authentication
- `INTERNAL_ERROR` - Server error

## Webhooks

Configure webhook endpoints to receive real-time job events.

### Event Types

- `job.created` - Job submitted
- `job.queued` - Job added to queue
- `job.started` - Processing started
- `job.progress` - Progress update
- `job.completed` - Job finished successfully
- `job.failed` - Job failed
- `job.cancelled` - Job cancelled

### Webhook Payload

```json
{
  "id": "evt_1234567890",
  "type": "job.completed",
  "timestamp": "2024-01-15T10:30:45Z",
  "tenant_id": "tenant_abc123",
  "payload": {
    "job_id": "550e8400-e29b-41d4-a716-446655440000",
    "status": "completed",
    "output_url": "https://cdn...",
    "processing_time_seconds": 45.2
  }
}
```

### Signature Verification

Verify webhook authenticity using the `X-Webhook-Signature` header:

```python
import hmac
import hashlib

def verify_signature(payload: bytes, signature: str, secret: str) -> bool:
    expected = hmac.new(
        secret.encode(),
        payload,
        hashlib.sha256
    ).hexdigest()
    return hmac.compare_digest(f"sha256={expected}", signature)
```

## SDKs

- **Python:** `pip install videostabilizer-sdk`
- **JavaScript/TypeScript:** `npm install @videostabilizer/sdk`
- **Go:** `go get github.com/videostabilizer/sdk-go`

## Support

- **Documentation:** https://docs.videostabilizer.ai
- **Status Page:** https://status.videostabilizer.ai
- **Support:** support@videostabilizer.ai
- **Community:** https://discord.gg/videostabilizer