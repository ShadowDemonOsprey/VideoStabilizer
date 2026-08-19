/**
 * Video Stabilizer TypeScript/JavaScript SDK
 */

export type AlgorithmType = 
  | 'traditional' 
  | 'difrint' 
  | 'stable_net' 
  | 'raft' 
  | 'hybrid';

export type VideoFormat = 'mp4' | 'webm' | 'mov' | 'mkv';

export type VideoCodec = 'h264' | 'h265' | 'av1' | 'vp9';

export type JobStatus = 
  | 'pending' 
  | 'queued' 
  | 'processing' 
  | 'completed' 
  | 'failed' 
  | 'cancelled';

export interface StabilizationRequest {
  input_url: string;
  algorithm?: AlgorithmType;
  strength?: number;
  output_format?: VideoFormat;
  output_codec?: VideoCodec;
  output_resolution?: string;
  rolling_shutter_correction?: boolean;
  crop_factor?: number;
  callback_url?: string;
  priority?: number;
}

export interface StabilizationResponse {
  job_id: string;
  status: JobStatus;
  message: string;
  created_at: string;
  estimated_duration_seconds?: number;
}

export interface VideoMetadata {
  width: number;
  height: number;
  fps: number;
  duration_seconds: number;
  total_frames: number;
  codec: string;
  bitrate: number;
  format: string;
  file_size_bytes: number;
  has_audio?: boolean;
  audio_codec?: string;
  audio_bitrate?: number;
  rotation?: number;
}

export interface StabilizationMetrics {
  motion_smoothness: number;
  distortion_score: number;
  crop_ratio: number;
  psnr?: number;
  ssim?: number;
  processing_fps: number;
  gpu_memory_used_mb?: number;
  cpu_percent?: number;
}

export interface JobProgress {
  job_id: string;
  status: JobStatus;
  progress_percent: number;
  current_stage: string;
  frames_processed: number;
  total_frames: number;
  elapsed_seconds: number;
  estimated_remaining_seconds?: number;
  error_message?: string;
}

export interface JobResult {
  job_id: string;
  status: JobStatus;
  output_url?: string;
  processing_time_seconds: number;
  input_metadata?: VideoMetadata;
  output_metadata?: VideoMetadata;
  algorithm_used: AlgorithmType;
  metrics?: StabilizationMetrics;
  created_at: string;
  completed_at?: string;
  error_message?: string;
}

export interface AlgorithmInfo {
  type: AlgorithmType;
  name: string;
  description: string;
}

export interface HealthCheck {
  status: 'healthy' | 'degraded' | 'unhealthy';
  version: string;
  uptime_seconds: number;
  checks: Record<string, boolean>;
  gpu_available: boolean;
  gpu_count: number;
  gpu_memory_free_mb: number[];
  cpu_percent: number;
  memory_percent: number;
  disk_percent: number;
  active_jobs: number;
  queued_jobs: number;
}

export class VideoStabilizerError extends Error {
  constructor(
    message: string,
    public statusCode?: number,
    public details?: any
  ) {
    super(message);
    this.name = 'VideoStabilizerError';
  }
}

export class AuthenticationError extends VideoStabilizerError {
  constructor(message = 'Authentication failed') {
    super(message, 401);
    this.name = 'AuthenticationError';
  }
}

export class QuotaExceededError extends VideoStabilizerError {
  constructor(
    public resource: string,
    public limit: number,
    public used: number
  ) {
    super(`Quota exceeded for ${resource}: ${used}/${limit}`, 402);
    this.name = 'QuotaExceededError';
  }
}

export class JobNotFoundError extends VideoStabilizerError {
  constructor(jobId: string) {
    super(`Job not found: ${jobId}`, 404);
    this.name = 'JobNotFoundError';
  }
}

export class ValidationError extends VideoStabilizerError {
  constructor(message: string, public errors?: any[]) {
    super(message, 422);
    this.name = 'ValidationError';
  }
}

interface RequestOptions {
  method: string;
  path: string;
  data?: any;
  params?: Record<string, any>;
}

export class VideoStabilizerClient {
  private baseUrl: string;
  private apiKey?: string;
  private timeout: number;
  private maxRetries: number;
  private client: any; // axios instance

  constructor(options: {
    baseUrl?: string;
    apiKey?: string;
    timeout?: number;
    maxRetries?: number;
  } = {}) {
    this.baseUrl = (options.baseUrl || 'http://localhost:8000').replace(/\/$/, '');
    this.apiKey = options.apiKey;
    this.timeout = options.timeout || 300000;
    this.maxRetries = options.maxRetries || 3;
    this.initClient();
  }

  private initClient() {
    // Dynamic import for axios
    const axios = require('axios');
    this.client = axios.create({
      baseURL: this.baseUrl,
      timeout: this.timeout,
      headers: this.getHeaders(),
    });

    // Response interceptor for error handling
    this.client.interceptors.response.use(
      (response: any) => response,
      async (error: any) => {
        if (error.response) {
          const { status, data } = error.response;
          
          switch (status) {
            case 401:
              throw new AuthenticationError();
            case 402:
              throw new QuotaExceededError('api_calls', 0, 0);
            case 404:
              throw new JobNotFoundError(data.job_id || 'unknown');
            case 422:
              throw new ValidationError(data.detail || 'Validation error', data.errors);
            default:
              throw new VideoStabilizerError(
                data.message || error.message,
                status,
                data
              );
          }
        }
        throw new VideoStabilizerError(error.message);
      }
    );
  }

  private getHeaders(): Record<string, string> {
    const headers: Record<string, string> = {
      'Content-Type': 'application/json',
    };
    if (this.apiKey) {
      headers['Authorization'] = `Bearer ${this.apiKey}`;
    }
    return headers;
  }

  private async request<T>(options: RequestOptions): Promise<T> {
    let lastError: Error | null = null;
    
    for (let attempt = 0; attempt <= this.maxRetries; attempt++) {
      try {
        const response = await this.client.request({
          method: options.method,
          url: options.path,
          data: options.data,
          params: options.params,
        });
        return response.data;
      } catch (error) {
        lastError = error as Error;
        
        // Don't retry on client errors (4xx)
        if (error instanceof VideoStabilizerError && error.statusCode && error.statusCode < 500) {
          throw error;
        }
        
        if (attempt < this.maxRetries) {
          await this.sleep(Math.pow(2, attempt) * 1000);
        }
      }
    }
    
    throw lastError || new VideoStabilizerError('Max retries exceeded');
  }

  private sleep(ms: number): Promise<void> {
    return new Promise(resolve => setTimeout(resolve, ms));
  }

  // Job Management

  async createJob(request: StabilizationRequest): Promise<StabilizationResponse> {
    const data = await this.request<StabilizationResponse>({
      method: 'POST',
      path: '/api/v1/jobs',
      data: request,
    });
    return {
      ...data,
      created_at: new Date(data.created_at).toISOString(),
    };
  }

  async getJob(jobId: string): Promise<JobResult> {
    const data = await this.request<JobResult>({
      method: 'GET',
      path: `/api/v1/jobs/${jobId}`,
    });
    return this.parseJobResult(data);
  }

  async getJobProgress(jobId: string): Promise<JobProgress> {
    const data = await this.request<JobProgress>({
      method: 'GET',
      path: `/api/v1/jobs/${jobId}/progress`,
    });
    return data;
  }

  async cancelJob(jobId: string): Promise<boolean> {
    await this.request({
      method: 'DELETE',
      path: `/api/v1/jobs/${jobId}`,
    });
    return true;
  }

  async listJobs(options: {
    status?: JobStatus;
    limit?: number;
    offset?: number;
  } = {}): Promise<JobResult[]> {
    const data = await this.request<JobResult[]>({
      method: 'GET',
      path: '/api/v1/jobs',
      params: options,
    });
    return data.map(job => this.parseJobResult(job));
  }

  // WebSocket Progress Streaming

  async streamProgress(
    jobId: string,
    onProgress: (progress: JobProgress) => void | Promise<void>
  ): Promise<void> {
    const wsUrl = this.baseUrl.replace(/^http/, 'ws') + `/api/v1/jobs/${jobId}/stream`;
    const WebSocket = require('ws');
    
    return new Promise((resolve, reject) => {
      const ws = new WebSocket(wsUrl);
      
      ws.on('message', async (message: string) => {
        try {
          const data = JSON.parse(message);
          const progress: JobProgress = data;
          await onProgress(progress);
          
          if (['completed', 'failed', 'cancelled'].includes(progress.status)) {
            ws.close();
            resolve();
          }
        } catch (error) {
          console.error('Error parsing progress:', error);
        }
      });
      
      ws.on('error', (error: Error) => {
        reject(new VideoStabilizerError(`WebSocket error: ${error.message}`));
      });
      
      ws.on('close', () => {
        resolve();
      });
    });
  }

  async waitForCompletion(
    jobId: string,
    options: {
      pollInterval?: number;
      timeout?: number;
      onProgress?: (progress: JobProgress) => void;
    } = {}
  ): Promise<JobResult> {
    const { pollInterval = 2000, timeout, onProgress } = options;
    const startTime = Date.now();
    
    while (true) {
      const job = await this.getJob(jobId);
      
      if (onProgress && job.status === 'processing') {
        const progress = await this.getJobProgress(jobId);
        onProgress(progress);
      }
      
      if (['completed', 'failed', 'cancelled'].includes(job.status)) {
        return job;
      }
      
      if (timeout && Date.now() - startTime > timeout) {
        throw new Error(`Job ${jobId} did not complete within ${timeout}ms`);
      }
      
      await this.sleep(pollInterval);
    }
  }

  // Convenience Methods

  async stabilizeAndWait(
    request: StabilizationRequest,
    options: {
      pollInterval?: number;
      timeout?: number;
      onProgress?: (progress: JobProgress) => void;
    } = {}
  ): Promise<JobResult> {
    const response = await this.createJob(request);
    return this.waitForCompletion(response.job_id, options);
  }

  async stabilizeFile(
    file: File | Blob,
    options: Partial<StabilizationRequest> = {}
  ): Promise<JobResult> {
    // For browser: create object URL
    // For Node.js: upload to storage first
    const url = URL.createObjectURL(file);
    try {
      const request: StabilizationRequest = {
        input_url: url,
        algorithm: 'hybrid',
        strength: 0.8,
        output_format: 'mp4',
        ...options,
      };
      return this.stabilizeAndWait(request);
    } finally {
      URL.revokeObjectURL(url);
    }
  }

  // Models & System

  async listAlgorithms(): Promise<AlgorithmInfo[]> {
    const data = await this.request<{ algorithms: AlgorithmInfo[] }>({
      method: 'GET',
      path: '/api/v1/models',
    });
    return data.algorithms;
  }

  async healthCheck(): Promise<HealthCheck> {
    return this.request<HealthCheck>({
      method: 'GET',
      path: '/api/v1/health',
    });
  }

  private parseJobResult(data: any): JobResult {
    return {
      ...data,
      created_at: new Date(data.created_at * 1000).toISOString(),
      completed_at: data.completed_at ? new Date(data.completed_at * 1000).toISOString() : undefined,
      input_metadata: data.input_metadata ? {
        ...data.input_metadata,
      } : undefined,
      output_metadata: data.output_metadata ? {
        ...data.output_metadata,
      } : undefined,
    };
  }
}

// React Hook (optional export)
export function useVideoStabilizer(
  baseUrl?: string,
  apiKey?: string
): VideoStabilizerClient {
  // This would be implemented with React hooks
  // For now, return a new client instance
  return new VideoStabilizerClient({ baseUrl, apiKey });
}

export default VideoStabilizerClient;