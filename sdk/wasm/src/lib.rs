//! Video Stabilizer WASM Module
//! 
//! Provides client-side video stabilization for web applications.

use wasm_bindgen::prelude::*;
use js_sys::{Array, Uint8Array, Promise, Object, Reflect};
use web_sys::{console, HtmlCanvasElement, CanvasRenderingContext2d, VideoFrame};
use std::collections::VecDeque;

// Panic hook for better error messages
#[wasm_bindgen(start)]
pub fn init_panic_hook() {
    console_error_panic_hook::set_once();
}

#[wasm_bindgen]
extern "C" {
    #[wasm_bindgen(js_namespace = console)]
    fn log(s: &str);
    
    #[wasm_bindgen(js_namespace = console)]
    fn error(s: &str);
}

macro_rules! console_log {
    ($($t:tt)*) => (log(&format_args!($($t)*).to_string()))
}

macro_rules! console_error {
    ($($t:tt)*) => (error(&format_args!($($t)*).to_string()))
}

/// Stabilization algorithm types
#[wasm_bindgen]
#[derive(Clone, Copy)]
pub enum AlgorithmType {
    Traditional = 0,
    OpticalFlow = 1,
    Hybrid = 2,
}

/// Configuration for stabilization
#[wasm_bindgen]
pub struct StabilizationConfig {
    algorithm: AlgorithmType,
    strength: f32,
    smoothing_window: usize,
    crop_factor: f32,
    enable_rolling_shutter_correction: bool,
}

#[wasm_bindgen]
impl StabilizationConfig {
    #[wasm_bindgen(constructor)]
    pub fn new() -> StabilizationConfig {
        StabilizationConfig {
            algorithm: AlgorithmType::Hybrid,
            strength: 0.8,
            smoothing_window: 15,
            crop_factor: 0.1,
            enable_rolling_shutter_correction: true,
        }
    }
    
    #[wasm_bindgen(setter)]
    pub fn set_algorithm(&mut self, algorithm: AlgorithmType) {
        self.algorithm = algorithm;
    }
    
    #[wasm_bindgen(setter)]
    pub fn set_strength(&mut self, strength: f32) {
        self.strength = strength.clamp(0.0, 1.0);
    }
    
    #[wasm_bindgen(setter)]
    pub fn set_smoothing_window(&mut self, window: usize) {
        self.smoothing_window = window.max(1);
    }
    
    #[wasm_bindgen(setter)]
    pub fn set_crop_factor(&mut self, factor: f32) {
        self.crop_factor = factor.clamp(0.0, 0.5);
    }
    
    #[wasm_bindgen(setter)]
    pub fn set_enable_rolling_shutter_correction(&mut self, enabled: bool) {
        self.enable_rolling_shutter_correction = enabled;
    }
}

impl Default for StabilizationConfig {
    fn default() -> Self {
        Self::new()
    }
}

/// Frame data for processing
#[wasm_bindgen]
pub struct FrameData {
    width: u32,
    height: u32,
    data: Vec<u8>, // RGBA
    timestamp: f64,
}

#[wasm_bindgen]
impl FrameData {
    #[wasm_bindgen(constructor)]
    pub fn new(width: u32, height: u32, data: Vec<u8>, timestamp: f64) -> FrameData {
        FrameData {
            width,
            height,
            data,
            timestamp,
        }
    }
    
    #[wasm_bindgen(getter)]
    pub fn width(&self) -> u32 {
        self.width
    }
    
    #[wasm_bindgen(getter)]
    pub fn height(&self) -> u32 {
        self.height
    }
    
    #[wasm_bindgen(getter)]
    pub fn data(&self) -> Vec<u8> {
        self.data.clone()
    }
    
    #[wasm_bindgen(getter)]
    pub fn timestamp(&self) -> f64 {
        self.timestamp
    }
}

/// Stabilization result for a frame
#[wasm_bindgen]
pub struct StabilizedFrame {
    frame: FrameData,
    transform: Transform2D,
    metrics: FrameMetrics,
}

#[wasm_bindgen]
impl StabilizedFrame {
    #[wasm_bindgen(getter)]
    pub fn frame(&self) -> FrameData {
        self.frame.clone()
    }
    
    #[wasm_bindgen(getter)]
    pub fn transform(&self) -> Transform2D {
        self.transform
    }
    
    #[wasm_bindgen(getter)]
    pub fn metrics(&self) -> FrameMetrics {
        self.metrics
    }
}

/// 2D Affine transform
#[wasm_bindgen]
#[derive(Clone, Copy)]
pub struct Transform2D {
    a: f32, b: f32, c: f32,
    d: f32, e: f32, f: f32,
}

#[wasm_bindgen]
impl Transform2D {
    #[wasm_bindgen(constructor)]
    pub fn new(a: f32, b: f32, c: f32, d: f32, e: f32, f: f32) -> Transform2D {
        Transform2D { a, b, c, d, e, f }
    }
    
    #[wasm_bindgen(getter)]
    pub fn a(&self) -> f32 { self.a }
    #[wasm_bindgen(getter)]
    pub fn b(&self) -> f32 { self.b }
    #[wasm_bindgen(getter)]
    pub fn c(&self) -> f32 { self.c }
    #[wasm_bindgen(getter)]
    pub fn d(&self) -> f32 { self.d }
    #[wasm_bindgen(getter)]
    pub fn e(&self) -> f32 { self.e }
    #[wasm_bindgen(getter)]
    pub fn f(&self) -> f32 { self.f }
    
    #[wasm_bindgen(js_name = "toMatrix")]
    pub fn to_matrix(&self) -> Array {
        let arr = Array::new();
        arr.push(&JsValue::from(self.a));
        arr.push(&JsValue::from(self.b));
        arr.push(&JsValue::from(self.c));
        arr.push(&JsValue::from(self.d));
        arr.push(&JsValue::from(self.e));
        arr.push(&JsValue::from(self.f));
        arr
    }
}

/// Per-frame quality metrics
#[wasm_bindgen]
#[derive(Clone, Copy)]
pub struct FrameMetrics {
    motion_magnitude: f32,
    smoothness: f32,
    crop_ratio: f32,
    processing_time_ms: f32,
}

#[wasm_bindgen]
impl FrameMetrics {
    #[wasm_bindgen(getter)]
    pub fn motion_magnitude(&self) -> f32 { self.motion_magnitude }
    #[wasm_bindgen(getter)]
    pub fn smoothness(&self) -> f32 { self.smoothness }
    #[wasm_bindgen(getter)]
    pub fn crop_ratio(&self) -> f32 { self.crop_ratio }
    #[wasm_bindgen(getter)]
    pub fn processing_time_ms(&self) -> f32 { self.processing_time_ms }
}

/// Main stabilizer class for real-time processing
#[wasm_bindgen]
pub struct RealtimeStabilizer {
    config: StabilizationConfig,
    frame_buffer: VecDeque<FrameData>,
    transform_history: VecDeque<Transform2D>,
    frame_count: usize,
    last_timestamp: f64,
}

#[wasm_bindgen]
impl RealtimeStabilizer {
    #[wasm_bindgen(constructor)]
    pub fn new(config: Option<StabilizationConfig>) -> RealtimeStabilizer {
        RealtimeStabilizer {
            config: config.unwrap_or_default(),
            frame_buffer: VecDeque::with_capacity(30),
            transform_history: VecDeque::with_capacity(30),
            frame_count: 0,
            last_timestamp: 0.0,
        }
    }
    
    /// Process a single frame and return stabilized result
    pub fn process_frame(&mut self, frame: FrameData) -> Result<StabilizedFrame, JsValue> {
        let start_time = web_sys::window()
            .unwrap()
            .performance()
            .unwrap()
            .now();
        
        // Add to buffer
        self.frame_buffer.push_back(frame.clone());
        if self.frame_buffer.len() > 30 {
            self.frame_buffer.pop_front();
        }
        
        // Need at least 2 frames for stabilization
        if self.frame_buffer.len() < 2 {
            // Return original frame with identity transform
            let identity = Transform2D::new(1.0, 0.0, 0.0, 0.0, 1.0, 0.0);
            let metrics = FrameMetrics {
                motion_magnitude: 0.0,
                smoothness: 1.0,
                crop_ratio: 1.0,
                processing_time_ms: 0.0,
            };
            return Ok(StabilizedFrame {
                frame,
                transform: identity,
                metrics,
            });
        }
        
        // Estimate motion between last two frames
        let prev = &self.frame_buffer[self.frame_buffer.len() - 2];
        let curr = &self.frame_buffer[self.frame_buffer.len() - 1];
        
        let transform = self.estimate_motion(prev, curr)?;
        self.transform_history.push_back(transform);
        if self.transform_history.len() > 30 {
            self.transform_history.pop_front();
        }
        
        // Smooth trajectory
        let smoothed = self.smooth_trajectory()?;
        
        // Apply stabilization to current frame
        let stabilized = self.apply_transform(curr, &smoothed)?;
        
        // Calculate metrics
        let processing_time = web_sys::window()
            .unwrap()
            .performance()
            .unwrap()
            .now() - start_time;
        
        let motion_mag = (transform.c * transform.c + transform.f * transform.f).sqrt();
        let smoothness = self.calculate_smoothness();
        let crop_ratio = self.calculate_crop_ratio(&smoothed);
        
        let metrics = FrameMetrics {
            motion_magnitude: motion_mag,
            smoothness,
            crop_ratio,
            processing_time_ms: processing_time as f32,
        };
        
        self.frame_count += 1;
        self.last_timestamp = frame.timestamp;
        
        Ok(StabilizedFrame {
            frame: stabilized,
            transform: smoothed,
            metrics,
        })
    }
    
    /// Estimate motion between two frames using phase correlation
    fn estimate_motion(&self, prev: &FrameData, curr: &FrameData) -> Result<Transform2D, JsValue> {
        // Convert to grayscale for phase correlation
        let prev_gray = self.rgba_to_gray(&prev.data, prev.width, prev.height);
        let curr_gray = self.rgba_to_gray(&curr.data, curr.width, curr.height);
        
        // Downsample for speed
        let (prev_small, scale) = self.downsample(&prev_gray, prev.width, prev.height, 256);
        let (curr_small, _) = self.downsample(&curr_gray, curr.width, curr.height, 256);
        
        // Phase correlation (simplified)
        let shift = self.phase_correlate(&prev_small, &curr_small);
        
        // Scale back
        let dx = shift.0 * scale;
        let dy = shift.1 * scale;
        
        // Create transform (translation only for now)
        Ok(Transform2D::new(1.0, 0.0, dx, 0.0, 1.0, dy))
    }
    
    fn rgba_to_gray(&self, data: &[u8], width: u32, height: u32) -> Vec<f32> {
        let mut gray = Vec::with_capacity((width * height) as usize);
        for i in (0..data.len()).step_by(4) {
            let r = data[i] as f32;
            let g = data[i + 1] as f32;
            let b = data[i + 2] as f32;
            gray.push(0.299 * r + 0.587 * g + 0.114 * b);
        }
        gray
    }
    
    fn downsample(&self, data: &[f32], width: u32, height: u32, max_dim: u32) -> (Vec<f32>, f32) {
        let scale = (max_dim as f32 / width.max(height) as f32).min(1.0);
        let new_w = (width as f32 * scale) as usize;
        let new_h = (height as f32 * scale) as usize;
        
        if scale >= 1.0 {
            return (data.to_vec(), 1.0);
        }
        
        let mut result = vec![0.0; new_w * new_h];
        let x_ratio = width as f32 / new_w as f32;
        let y_ratio = height as f32 / new_h as f32;
        
        for y in 0..new_h {
            for x in 0..new_w {
                let src_x = (x as f32 * x_ratio) as usize;
                let src_y = (y as f32 * y_ratio) as usize;
                let src_idx = src_y * width as usize + src_x;
                let dst_idx = y * new_w + x;
                if src_idx < data.len() && dst_idx < result.len() {
                    result[dst_idx] = data[src_idx];
                }
            }
        }
        
        (result, 1.0 / scale)
    }
    
    fn phase_correlate(&self, a: &[f32], b: &[f32]) -> (f32, f32) {
        // Simplified phase correlation - in practice use FFT
        // This is a placeholder implementation
        let mut max_corr = 0.0;
        let mut best_dx = 0;
        let mut best_dy = 0;
        
        let size = (a.len() as f32).sqrt() as usize;
        let search_range = 10;
        
        for dy in -search_range..=search_range {
            for dx in -search_range..=search_range {
                let mut corr = 0.0;
                let mut count = 0;
                
                for y in 0..size {
                    for x in 0..size {
                        let idx1 = y * size + x;
                        let idx2 = ((y as isize + dy) as usize) * size + ((x as isize + dx) as usize);
                        
                        if idx1 < a.len() && idx2 < b.len() {
                            corr += a[idx1] * b[idx2];
                            count += 1;
                        }
                    }
                }
                
                if count > 0 {
                    corr /= count as f32;
                    if corr > max_corr {
                        max_corr = corr;
                        best_dx = dx;
                        best_dy = dy;
                    }
                }
            }
        }
        
        (best_dx as f32, best_dy as f32)
    }
    
    fn smooth_trajectory(&self) -> Result<Transform2D, JsValue> {
        if self.transform_history.is_empty() {
            return Ok(Transform2D::new(1.0, 0.0, 0.0, 0.0, 1.0, 0.0));
        }
        
        let window = self.config.smoothing_window.min(self.transform_history.len());
        let strength = self.config.strength;
        
        // Exponential smoothing
        let mut smoothed = *self.transform_history.front().unwrap();
        
        for transform in self.transform_history.iter().skip(1) {
            smoothed.a = strength * smoothed.a + (1.0 - strength) * transform.a;
            smoothed.b = strength * smoothed.b + (1.0 - strength) * transform.b;
            smoothed.c = strength * smoothed.c + (1.0 - strength) * transform.c;
            smoothed.d = strength * smoothed.d + (1.0 - strength) * transform.d;
            smoothed.e = strength * smoothed.e + (1.0 - strength) * transform.e;
            smoothed.f = strength * smoothed.f + (1.0 - strength) * transform.f;
        }
        
        Ok(smoothed)
    }
    
    fn apply_transform(&self, frame: &FrameData, transform: &Transform2D) -> Result<FrameData, JsValue> {
        // Apply affine transform to image data
        // This is a simplified implementation - real version would use proper interpolation
        let mut output = vec![0u8; frame.data.len()];
        
        let w = frame.width as f32;
        let h = frame.height as f32;
        let crop = self.config.crop_factor;
        
        // Calculate output bounds
        let crop_w = (w * (1.0 - 2.0 * crop)) as u32;
        let crop_h = (h * (1.0 - 2.0 * crop)) as u32;
        let crop_x = (w * crop) as u32;
        let crop_y = (h * crop) as u32;
        
        // For simplicity, just copy with transform applied
        // Real implementation would do proper inverse mapping
        if crop_w > 0 && crop_h > 0 {
            for y in 0..crop_h {
                for x in 0..crop_w {
                    let src_x = (x + crop_x) as f32 - transform.c;
                    let src_y = (y + crop_y) as f32 - transform.f;
                    
                    if src_x >= 0.0 && src_x < w - 1.0 && src_y >= 0.0 && src_y < h - 1.0 {
                        // Bilinear interpolation
                        let x0 = src_x.floor() as u32;
                        let y0 = src_y.floor() as u32;
                        let x1 = x0 + 1;
                        let y1 = y0 + 1;
                        let fx = src_x - x0 as f32;
                        let fy = src_y - y0 as f32;
                        
                        let idx = (y * crop_w + x) as usize * 4;
                        let stride = w as usize * 4;
                        
                        for c in 0..4 {
                            let v00 = frame.data[(y0 as usize * stride + x0 as usize * 4 + c)] as f32;
                            let v01 = frame.data[(y0 as usize * stride + x1 as usize * 4 + c)] as f32;
                            let v10 = frame.data[(y1 as usize * stride + x0 as usize * 4 + c)] as f32;
                            let v11 = frame.data[(y1 as usize * stride + x1 as usize * 4 + c)] as f32;
                            
                            let v0 = v00 * (1.0 - fx) + v01 * fx;
                            let v1 = v10 * (1.0 - fx) + v11 * fx;
                            let v = v0 * (1.0 - fy) + v1 * fy;
                            
                            output[idx + c] = v.clamp(0.0, 255.0) as u8;
                        }
                    }
                }
            }
        }
        
        Ok(FrameData::new(crop_w, crop_h, output, frame.timestamp))
    }
    
    fn calculate_smoothness(&self) -> f32 {
        if self.transform_history.len() < 3 {
            return 1.0;
        }
        
        let mut variances = Vec::new();
        for i in 1..self.transform_history.len() {
            let prev = &self.transform_history[i - 1];
            let curr = &self.transform_history[i];
            let dx = curr.c - prev.c;
            let dy = curr.f - prev.f;
            variances.push((dx * dx + dy * dy).sqrt());
        }
        
        let mean = variances.iter().sum::<f32>() / variances.len() as f32;
        let variance = variances.iter().map(|v| (v - mean).powi(2)).sum::<f32>() / variances.len() as f32;
        
        1.0 / (1.0 + variance)
    }
    
    fn calculate_crop_ratio(&self, transform: &Transform2D) -> f32 {
        // Simplified crop ratio calculation
        let crop = self.config.crop_factor;
        (1.0 - 2.0 * crop).max(0.1)
    }
    
    /// Get current statistics
    pub fn get_stats(&self) -> Object {
        let obj = Object::new();
        Reflect::set(&obj, &"frameCount".into(), &self.frame_count.into()).unwrap();
        Reflect::set(&obj, &"bufferSize".into(), &self.frame_buffer.len().into()).unwrap();
        Reflect::set(&obj, &"configStrength".into(), &self.config.strength.into()).unwrap();
        obj
    }
    
    /// Reset the stabilizer state
    pub fn reset(&mut self) {
        self.frame_buffer.clear();
        self.transform_history.clear();
        self.frame_count = 0;
        self.last_timestamp = 0.0;
    }
}

/// Batch processor for video files
#[wasm_bindgen]
pub struct BatchProcessor {
    stabilizer: RealtimeStabilizer,
}

#[wasm_bindgen]
impl BatchProcessor {
    #[wasm_bindgen(constructor)]
    pub fn new(config: Option<StabilizationConfig>) -> BatchProcessor {
        BatchProcessor {
            stabilizer: RealtimeStabilizer::new(config),
        }
    }
    
    /// Process video from canvas frames
    pub async fn process_video_element(
        &mut self,
        video: &web_sys::HtmlVideoElement,
        canvas: &HtmlCanvasElement,
        on_frame: &js_sys::Function,
    ) -> Result<(), JsValue> {
        let ctx = canvas
            .get_context("2d")
            .unwrap()
            .unwrap()
            .dyn_into::<CanvasRenderingContext2d>()
            .unwrap();
        
        canvas.set_width(video.video_width());
        canvas.set_height(video.video_height());
        
        let frame_data = FrameData::new(
            video.video_width(),
            video.video_height(),
            vec![0; (video.video_width() * video.video_height() * 4) as usize],
            0.0,
        );
        
        // This would be implemented with requestAnimationFrame
        // For now, return a placeholder
        Ok(())
    }
}

/// Utility functions
#[wasm_bindgen]
pub fn version() -> String {
    env!("CARGO_PKG_VERSION").to_string()
}

#[wasm_bindgen]
pub fn supported_algorithms() -> Array {
    let arr = Array::new();
    arr.push(&JsValue::from("traditional"));
    arr.push(&JsValue::from("optical_flow"));
    arr.push(&JsValue::from("hybrid"));
    arr
}