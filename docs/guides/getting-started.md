# Getting Started Guide

This guide will help you integrate Video Stabilizer into your application.

## Prerequisites

- API key from [Video Stabilizer Dashboard](https://dashboard.videostabilizer.ai)
- Video file accessible via HTTP/HTTPS/S3/GCS
- Basic knowledge of REST APIs

## Quick Start (5 minutes)

### 1. Get Your API Key

1. Sign up at [dashboard.videostabilizer.ai](https://dashboard.videostabilizer.ai)
2. Navigate to **API Keys**
3. Create a new key with appropriate permissions

### 2. Install SDK

**Python:**
```bash
pip install videostabilizer-sdk
```

**JavaScript/TypeScript:**
```bash
npm install @videostabilizer/sdk
```

### 3. Stabilize Your First Video

**Python:**
```python
import asyncio
from videostabilizer_sdk import VideoStabilizerClient, StabilizationRequest, AlgorithmType

async def main():
    async with VideoStabilizerClient(
        base_url="https://api.videostabilizer.ai",
        api_key="your-api-key"
    ) as client:
        
        request = StabilizationRequest(
            input_url="https://your-storage.com/shaky-video.mp4",
            algorithm=AlgorithmType.HYBRID,
            strength=0.8,
        )
        
        # Submit and wait for completion
        result = await client.stabilize_and_wait(request)
        
        print(f"Stabilized video: {result.output_url}")
        print(f"Processing time: {result.processing_time_seconds}s")
        print(f"Quality metrics: {result.metrics}")

asyncio.run(main())
```

**JavaScript:**
```javascript
import { VideoStabilizerClient, AlgorithmType } from '@videostabilizer/sdk';

const client = new VideoStabilizerClient({
  baseUrl: 'https://api.videostabilizer.ai',
  apiKey: 'your-api-key'
});

async function stabilize() {
  const result = await client.stabilizeAndWait({
    input_url: 'https://your-storage.com/shaky-video.mp4',
    algorithm: AlgorithmType.HYBRID,
    strength: 0.8,
  });
  
  console.log('Stabilized video:', result.output_url);
  console.log('Processing time:', result.processing_time_seconds);
}

stabilize().catch(console.error);
```

### 4. Handle Results

The stabilized video will be available at the `output_url`. You can:
- Download it directly
- Stream it to users
- Store it in your own storage

## Choosing the Right Algorithm

| Algorithm | Speed | Quality | GPU Required | Best For |
|-----------|-------|---------|--------------|----------|
| `traditional` | ⚡⚡⚡ Fast | Good | No | Quick processing, CPU-only |
| `hybrid` | ⚡⚡ Fast | Excellent | Optional | **Recommended** - balanced |
| `raft` | ⚡ Medium | Excellent | Yes | High-quality optical flow |
| `stable_net` | ⚡ Medium | Excellent | Yes | Learned end-to-end |
| `difrint` | Slow | Best | Yes | Maximum quality, offline |

## Configuration Options

### Stabilization Strength (0.0 - 1.0)

- **0.0-0.3**: Minimal stabilization, preserves original motion
- **0.4-0.6**: Moderate stabilization, good for walking shots
- **0.7-0.9**: Strong stabilization, best for handheld
- **1.0**: Maximum stabilization, may crop heavily

### Rolling Shutter Correction

Enable for smartphone videos to fix "jello effect":

```python
request = StabilizationRequest(
    input_url="...",
    rolling_shutter_correction=True,  # Default: true
)
```

### Output Settings

```python
request = StabilizationRequest(
    input_url="...",
    output_format="mp4",      # mp4, webm, mov, mkv
    output_codec="h264",      # h264, h265, av1, vp9
    output_resolution="1080p", # original, 720p, 1080p, 4k, or "1920x1080"
)
```

## Webhook Integration

Receive real-time notifications:

```python
# When creating job
request = StabilizationRequest(
    input_url="...",
    callback_url="https://your-app.com/webhook/video-stabilizer",
)

# Your webhook endpoint
@app.post("/webhook/video-stabilizer")
async def webhook(request: Request):
    event = await request.json()
    
    if event["type"] == "job.completed":
        job_id = event["payload"]["job_id"]
        output_url = event["payload"]["output_url"]
        # Handle completion
    
    return {"status": "ok"}
```

## Error Handling

```python
from videostabilizer_sdk import (
    VideoStabilizerError,
    AuthenticationError,
    QuotaExceededError,
    JobNotFoundError,
)

try:
    result = await client.stabilize_and_wait(request)
except AuthenticationError:
    print("Invalid API key")
except QuotaExceededError as e:
    print(f"Quota exceeded: {e.resource} - {e.used}/{e.limit}")
except JobNotFoundError:
    print("Job not found")
except VideoStabilizerError as e:
    print(f"API error: {e}")
```

## Best Practices

### 1. Use Appropriate Strength
Start with `0.8` and adjust based on results.

### 2. Enable Rolling Shutter Correction
Always enable for mobile phone videos.

### 3. Monitor Progress
Use WebSocket for real-time updates in UI.

### 4. Handle Large Files
For files > 2GB, use multipart upload to S3 first.

### 5. Cache Results
Store stabilized videos in your CDN for repeat access.

## Pricing Estimation

| Video Length | Resolution | Algorithm | Est. Cost |
|--------------|------------|-----------|-----------|
| 30 seconds | 1080p | Hybrid | $0.02 |
| 1 minute | 1080p | Hybrid | $0.04 |
| 5 minutes | 4K | Hybrid | $0.20 |
| 10 minutes | 1080p | DIFRINT | $0.15 |

## Next Steps

- [Algorithm Comparison Guide](../guides/algorithm-comparison.md)
- [Webhook Setup Guide](../guides/webhooks.md)
- [Batch Processing Guide](../guides/batch-processing.md)
- [SDK Reference](../sdks/python.md)