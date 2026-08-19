# Deployment Guide

This guide covers deploying Video Stabilizer in production environments.

## Architecture Overview

```
┌─────────────────────────────────────────────────────────────────┐
│                        Load Balancer                             │
│                     (Cloudflare / ALB)                          │
└────────────────────────────┬────────────────────────────────────┘
                             │
        ┌────────────────────┼────────────────────┐
        ▼                    ▼                    ▼
┌───────────────┐    ┌───────────────┐    ┌───────────────┐
│  API Pods     │    │  API Pods     │    │  API Pods     │
│  (x3+)        │    │  (x3+)        │    │  (x3+)        │
└───────┬───────┘    └───────┬───────┘    └───────┬───────┘
        │                    │                    │
        └────────────────────┼────────────────────┘
                             │
        ┌────────────────────┼────────────────────┐
        ▼                    ▼                    ▼
┌───────────────┐    ┌───────────────┐    ┌───────────────┐
│  Redis        │    │  PostgreSQL   │    │  MinIO/S3     │
│  (Cluster)    │    │  (Primary+Repl)│  │  (Storage)    │
└───────────────┘    └───────────────┘    └───────────────┘
                             │
        ┌────────────────────┼────────────────────┐
        ▼                    ▼                    ▼
┌───────────────┐    ┌───────────────┐    ┌───────────────┐
│  Worker CPU   │    │  Worker GPU   │    │  Worker GPU   │
│  (x5+)        │    │  (x3+)        │    │  (x3+)        │
└───────────────┘    └───────────────┘    └───────────────┘
```

## Kubernetes Deployment (Recommended)

### Prerequisites

- Kubernetes 1.28+
- NVIDIA GPU Operator installed
- CSI driver for persistent volumes
- cert-manager for TLS
- Ingress controller (nginx/traefik)

### Quick Deploy with Kustomize

```bash
# Clone repository
git clone https://github.com/ShadowDemonOsprey/VideoStabilizer.git
cd VideoStabilizer/k8s/base

# Customize for your environment
cat > kustomization.yaml <<EOF
apiVersion: kustomize.config.k8s.io/v1beta1
kind: Kustomization

namespace: videostabilizer

resources:
  - namespace.yaml
  - configmap.yaml
  - secrets.yaml
  - rbac.yaml
  - pvc.yaml
  - deployment-api.yaml
  - deployment-worker-cpu.yaml
  - deployment-worker-gpu.yaml
  - service.yaml
  - hpa.yaml

commonLabels:
  app.kubernetes.io/name: videostabilizer
  app.kubernetes.io/version: "0.1.0"

images:
  - name: videostabilizer/api
    newTag: v0.1.0
  - name: videostabilizer/worker-cpu
    newTag: v0.1.0
  - name: videostabilizer/worker-gpu
    newTag: v0.1.0

# Override secrets
secretGenerator:
  - name: videostabilizer-secrets
    literals:
      - SECRET_KEY=your-32-char-secret-key
      - DATABASE_URL=postgresql+asyncpg://user:pass@host:5432/db
      - REDIS_URL=redis://redis:6379/0
EOF

# Deploy
kustomize build . | kubectl apply -f -
```

### GPU Node Setup

Ensure your GPU nodes have proper labels and taints:

```yaml
# Node labels
kubectl label nodes <gpu-node> accelerator=nvidia-gpu

# Node taints (prevent non-GPU workloads)
kubectl taint nodes <gpu-node> nvidia.com/gpu=:NoSchedule
```

### Storage Configuration

Configure your storage class for video files:

```yaml
# nfs-client storage class (example)
apiVersion: storage.k8s.io/v1
kind: StorageClass
metadata:
  name: nfs-client
provisioner: nfs-client
parameters:
  archiveOnDelete: "false"
```

## Docker Compose (Development/Small Scale)

### Production Docker Compose

```bash
cd docker
cp .env.example .env
# Edit .env with your configuration

docker-compose -f docker-compose.yml up -d
```

### Required Environment Variables

```env
# Application
ENVIRONMENT=production
SECRET_KEY=your-super-secret-key-at-least-32-characters
DEBUG=false

# Database
DATABASE_URL=postgresql+asyncpg://postgres:password@postgres:5432/videostabilizer

# Redis
REDIS_URL=redis://redis:6379/0
CELERY_BROKER_URL=redis://redis:6379/1
CELERY_RESULT_BACKEND=redis://redis:6379/2

# Storage (choose one)
STORAGE_TYPE=s3
STORAGE_S3_BUCKET=your-bucket
STORAGE_S3_REGION=us-east-1
STORAGE_S3_ACCESS_KEY=your-key
STORAGE_S3_SECRET_KEY=your-secret

# GPU
GPU_ENABLED=true
GPU_DEVICE_IDS=0,1,2,3
TENSORRT_ENABLED=true
TENSORRT_PRECISION=fp16

# Monitoring
LOG_LEVEL=INFO
LOG_FORMAT=json
METRICS_ENABLED=true

# CDN (optional)
CLOUDFLARE_API_KEY=your-key
CLOUDFLARE_ZONE_ID=your-zone
CLOUDFLARE_DOMAIN=cdn.yourdomain.com
```

## Cloud Provider Specific

### AWS EKS

```bash
# Create EKS cluster with GPU support
eksctl create cluster \
  --name videostabilizer \
  --version 1.28 \
  --region us-east-1 \
  --nodegroup-name gpu-workers \
  --node-type g5.2xlarge \
  --nodes 3 \
  --nodes-min 1 \
  --nodes-max 10 \
  --gpu

# Install NVIDIA GPU Operator
kubectl apply -f https://raw.githubusercontent.com/NVIDIA/gpu-operator/v24.6.0/deployments/gpu-operator/values.yaml
```

### GCP GKE

```bash
# Create GKE cluster with GPU
gcloud container clusters create videostabilizer \
  --region us-central1 \
  --machine-type a2-highgpu-1g \
  --accelerator type=nvidia-a100,count=1 \
  --num-nodes 3 \
  --enable-autoscaling --min-nodes 1 --max-nodes 10 \
  --workload-pool=my-project.svc.id.goog

# Install GPU driver
kubectl apply -f https://raw.githubusercontent.com/GoogleCloudPlatform/container-engine-accelerators/master/nvidia-driver-installer/cos/daemonset-preloaded.yaml
```

### Azure AKS

```bash
# Create AKS cluster with GPU
az aks create \
  --resource-group videostabilizer-rg \
  --name videostabilizer \
  --node-vm-size Standard_NC6s_v3 \
  --node-count 3 \
  --enable-cluster-autoscaler \
  --min-count 1 \
  --max-count 10 \
  --gpu-instance-profile "NvidiaGPU"

# Install NVIDIA device plugin
kubectl apply -f https://raw.githubusercontent.com/NVIDIA/k8s-device-plugin/v0.14.0/nvidia-device-plugin.yml
```

## Monitoring Setup

### Prometheus + Grafana

```bash
# Deploy monitoring stack
kubectl apply -f k8s/monitoring/

# Or use Helm
helm repo add prometheus-community https://prometheus-community.github.io/helm-charts
helm install prometheus prometheus-community/kube-prometheus-stack \
  --namespace monitoring \
  --create-namespace

helm install grafana grafana/grafana \
  --namespace monitoring \
  --set adminPassword=your-password
```

### Key Dashboards to Import

1. **Video Stabilizer Overview** (provided in `monitoring/grafana/dashboards/`)
2. **Kubernetes Cluster Monitoring**
3. **GPU Utilization** (requires DCGM exporter)
4. **Redis & PostgreSQL Metrics**

### Alerting Rules

```yaml
# prometheus/rules/videostabilizer.yml
groups:
  - name: videostabilizer
    rules:
      - alert: HighJobQueueDepth
        expr: videostabilizer_queued_jobs > 100
        for: 5m
        labels:
          severity: warning
        annotations:
          summary: "High job queue depth"
          
      - alert: GPUUtilizationLow
        expr: avg(DCGM_FI_DEV_GPU_UTIL) < 20
        for: 15m
        labels:
          severity: info
        annotations:
          summary: "GPU underutilized, consider scaling down"
          
      - alert: JobFailureRateHigh
        expr: rate(videostabilizer_jobs_failed_total[5m]) > 0.05
        for: 5m
        labels:
          severity: critical
        annotations:
          summary: "High job failure rate"
```

## Scaling Configuration

### Horizontal Pod Autoscaler (HPA)

The API and workers auto-scale based on:

```yaml
# API HPA
metrics:
  - cpu: 70%
  - memory: 80%
  - custom: http_requests_per_second > 100

# Worker CPU HPA
metrics:
  - cpu: 60%
  - custom: queue_depth > 10

# Worker GPU HPA (via KEDA)
metrics:
  - custom: queue_depth > 5
  - gpu_utilization > 80%
```

### Cluster Autoscaler

Configure cluster autoscaler for GPU nodes:

```yaml
# cluster-autoscaler config
apiVersion: v1
kind: ConfigMap
metadata:
  name: cluster-autoscaler-status
data:
  scale-down-unneeded-time: "10m"
  scale-down-utilization-threshold: "0.5"
  gpu-utilization-threshold: "0.7"
```

## Security Hardening

### Network Policies

```yaml
apiVersion: networking.k8s.io/v1
kind: NetworkPolicy
metadata:
  name: api-network-policy
spec:
  podSelector:
    matchLabels:
      app: videostabilizer-api
  policyTypes:
    - Ingress
    - Egress
  ingress:
    - from:
        - namespaceSelector:
            matchLabels:
              name: ingress-nginx
      ports:
        - protocol: TCP
          port: 8000
  egress:
    - to:
        - podSelector:
            matchLabels:
              app: redis
      ports:
        - protocol: TCP
          port: 6379
    - to:
        - podSelector:
            matchLabels:
              app: postgres
      ports:
        - protocol: TCP
          port: 5432
```

### Secrets Management

Use external secrets operator:

```yaml
apiVersion: external-secrets.io/v1beta1
kind: ExternalSecret
metadata:
  name: videostabilizer-secrets
spec:
  refreshInterval: 1h
  secretStoreRef:
    name: aws-secretsmanager
    kind: ClusterSecretStore
  target:
    name: videostabilizer-secrets
  data:
    - secretKey: SECRET_KEY
      remoteRef:
        key: videostabilizer/production
        property: secret_key
    - secretKey: DATABASE_URL
      remoteRef:
        key: videostabilizer/production
        property: database_url
```

## Backup & Disaster Recovery

### Database Backup

```bash
# Automated backup cronjob
apiVersion: batch/v1
kind: CronJob
metadata:
  name: postgres-backup
spec:
  schedule: "0 2 * * *"  # Daily at 2 AM
  jobTemplate:
    spec:
      template:
        spec:
          containers:
            - name: backup
              image: postgres:16
              command:
                - pg_dump
                - -h
                - postgres
                - -U
                - postgres
                - -d
                - videostabilizer
                - -Fc
                - -f
                - /backup/backup-$(date +%Y%m%d).dump
              env:
                - name: PGPASSWORD
                  valueFrom:
                    secretKeyRef:
                      name: postgres-credentials
                      key: password
              volumeMounts:
                - name: backup-storage
                  mountPath: /backup
          restartPolicy: OnFailure
```

### Video Storage Backup

Enable versioning on S3/GCS bucket:

```bash
# S3
aws s3api put-bucket-versioning \
  --bucket your-bucket \
  --versioning-configuration Status=Enabled

# Cross-region replication
aws s3api put-bucket-replication \
  --bucket your-bucket \
  --replication-configuration file://replication.json
```

## CI/CD Pipeline

### GitHub Actions Example

```yaml
# .github/workflows/deploy.yml
name: Deploy to Production

on:
  push:
    tags:
      - 'v*'

jobs:
  build:
    runs-on: ubuntu-latest
    steps:
      - uses: actions/checkout@v4
      
      - name: Build Docker images
        run: |
          docker build -t videostabilizer/api:${{ github.ref_name }} -f docker/Dockerfile .
          docker build -t videostabilizer/worker-cpu:${{ github.ref_name }} -f docker/Dockerfile.worker-cpu .
          docker build -t videostabilizer/worker-gpu:${{ github.ref_name }} -f docker/Dockerfile.worker-gpu .
      
      - name: Push to registry
        run: |
          echo ${{ secrets.DOCKER_PASSWORD }} | docker login -u ${{ secrets.DOCKER_USERNAME }} --password-stdin
          docker push videostabilizer/api:${{ github.ref_name }}
          docker push videostabilizer/worker-cpu:${{ github.ref_name }}
          docker push videostabilizer/worker-gpu:${{ github.ref_name }}

  deploy:
    needs: build
    runs-on: ubuntu-latest
    steps:
      - uses: actions/checkout@v4
      
      - name: Configure kubectl
        uses: azure/k8s-set-context@v1
        with:
          kubeconfig: ${{ secrets.KUBECONFIG }}
      
      - name: Update image tags
        run: |
          cd k8s/base
          kustomize edit set image videostabilizer/api=videostabilizer/api:${{ github.ref_name }}
          kustomize edit set image videostabilizer/worker-cpu=videostabilizer/worker-cpu:${{ github.ref_name }}
          kustomize edit set image videostabilizer/worker-gpu=videostabilizer/worker-gpu:${{ github.ref_name }}
      
      - name: Deploy
        run: kustomize build . | kubectl apply -f -
```

## Performance Tuning

### GPU Optimization

1. **Enable TensorRT**: 3-5x speedup with FP16
2. **Batch Processing**: Process multiple frames together
3. **Model Compilation**: Use `torch.compile()` for PyTorch 2.0+
4. **CUDA Graphs**: Capture kernel launches for repeated inferences

### Database Optimization

```sql
-- Add indexes for common queries
CREATE INDEX idx_jobs_tenant_status ON jobs(tenant_id, status);
CREATE INDEX idx_jobs_created_at ON jobs(created_at DESC);
CREATE INDEX idx_jobs_algorithm ON jobs(algorithm);

-- Partition large tables
CREATE TABLE jobs_2024 PARTITION OF jobs
FOR VALUES FROM ('2024-01-01') TO ('2025-01-01');
```

### Redis Optimization

```redis
# Connection pooling
maxclients 10000
timeout 300
tcp-keepalive 60

# Memory policy
maxmemory 4gb
maxmemory-policy allkeys-lru
```

## Troubleshooting

### Common Issues

| Issue | Solution |
|-------|----------|
| Jobs stuck in QUEUED | Check worker pods are running, check Redis connection |
| GPU OOM errors | Reduce batch size, enable gradient checkpointing |
| High latency | Check network policies, enable CDN |
| Spot interruptions | Increase on-demand capacity, reduce spot percentage |

### Debug Commands

```bash
# Check pod logs
kubectl logs -l app=videostabilizer-api -n videostabilizer --tail=100

# Check GPU usage
kubectl exec -it <gpu-pod> -n videostabilizer -- nvidia-smi

# Check queue depth
kubectl exec -it <redis-pod> -n videostabilizer -- redis-cli LLEN celery:queue:default

# Port forward for debugging
kubectl port-forward -n videostabilizer svc/videostabilizer-api 8000:80
```

## Support

For deployment issues:
- Check [GitHub Issues](https://github.com/ShadowDemonOsprey/VideoStabilizer/issues)
- Join [Discord Community](https://discord.gg/videostabilizer)
- Email: support@videostabilizer.ai