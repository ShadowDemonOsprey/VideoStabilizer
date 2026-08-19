from __future__ import annotations

import asyncio
import subprocess
import json
from pathlib import Path
from typing import Optional
from dataclasses import dataclass

import cv2
import numpy as np

from videostabilizer.core.types import VideoMetadata
from videostabilizer.utils.logging import get_logger

logger = get_logger(__name__)


@dataclass
class VideoReader:
    """Async video frame reader using OpenCV"""
    path: Path
    cap: Optional[cv2.VideoCapture] = None
    metadata: Optional[VideoMetadata] = None
    _frame_count: int = 0
    _current_frame: int = 0

    def __post_init__(self):
        self.cap = cv2.VideoCapture(str(self.path))
        if not self.cap.isOpened():
            raise ValueError(f"Cannot open video: {self.path}")
        self._load_metadata()

    def _load_metadata(self) -> None:
        assert self.cap is not None
        width = int(self.cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        height = int(self.cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
        fps = self.cap.get(cv2.CAP_PROP_FPS)
        frame_count = int(self.cap.get(cv2.CAP_PROP_FRAME_COUNT))
        codec_int = int(self.cap.get(cv2.CAP_PROP_FOURCC))
        codec = "".join([chr((codec_int >> 8 * i) & 0xFF) for i in range(4)])
        
        # Get file size and bitrate
        file_size = self.path.stat().st_size
        duration = frame_count / fps if fps > 0 else 0
        bitrate = int(file_size * 8 / duration) if duration > 0 else 0

        self.metadata = VideoMetadata(
            width=width,
            height=height,
            fps=fps,
            duration_seconds=duration,
            total_frames=frame_count,
            codec=codec,
            bitrate=bitrate,
            format=self.path.suffix.lstrip("."),
            file_size_bytes=file_size,
        )
        self._frame_count = frame_count

    def read_frame(self) -> Optional[np.ndarray]:
        """Read next frame"""
        assert self.cap is not None
        ret, frame = self.cap.read()
        if ret:
            self._current_frame += 1
            return frame
        return None

    def read_frame_at(self, index: int) -> Optional[np.ndarray]:
        """Read frame at specific index"""
        assert self.cap is not None
        self.cap.set(cv2.CAP_PROP_POS_FRAMES, index)
        ret, frame = self.cap.read()
        if ret:
            return frame
        return None

    def seek(self, frame_index: int) -> bool:
        """Seek to specific frame"""
        assert self.cap is not None
        return self.cap.set(cv2.CAP_PROP_POS_FRAMES, frame_index)

    @property
    def current_frame(self) -> int:
        return self._current_frame

    @property
    def total_frames(self) -> int:
        return self._frame_count

    def close(self) -> None:
        if self.cap is not None:
            self.cap.release()
            self.cap = None

    def __enter__(self):
        return self

    def __exit__(self, *args):
        self.close()


@dataclass
class VideoWriter:
    """Video writer using OpenCV"""
    path: Path
    width: int
    height: int
    fps: float
    codec: str = "mp4v"
    writer: Optional[cv2.VideoWriter] = None

    def __post_init__(self):
        fourcc = cv2.VideoWriter_fourcc(*self.codec)
        self.writer = cv2.VideoWriter(
            str(self.path), fourcc, self.fps, (self.width, self.height)
        )
        if not self.writer.isOpened():
            raise ValueError(f"Cannot create video writer: {self.path}")

    def write_frame(self, frame: np.ndarray) -> None:
        assert self.writer is not None
        if frame.shape[:2] != (self.height, self.width):
            frame = cv2.resize(frame, (self.width, self.height))
        self.writer.write(frame)

    def close(self) -> None:
        if self.writer is not None:
            self.writer.release()
            self.writer = None

    def __enter__(self):
        return self

    def __exit__(self, *args):
        self.close()


async def probe_video(path: Path) -> VideoMetadata:
    """Get video metadata using ffprobe"""
    cmd = [
        "ffprobe", "-v", "quiet",
        "-print_format", "json",
        "-show_format", "-show_streams",
        str(path)
    ]
    proc = await asyncio.create_subprocess_exec(
        *cmd,
        stdout=asyncio.subprocess.PIPE,
        stderr=asyncio.subprocess.PIPE,
    )
    stdout, stderr = await proc.communicate()
    
    if proc.returncode != 0:
        raise RuntimeError(f"ffprobe failed: {stderr.decode()}")

    data = json.loads(stdout.decode())
    
    video_stream = next(
        (s for s in data["streams"] if s["codec_type"] == "video"), 
        None
    )
    audio_stream = next(
        (s for s in data["streams"] if s["codec_type"] == "audio"), 
        None
    )
    
    if not video_stream:
        raise ValueError("No video stream found")

    fmt = data["format"]
    width = video_stream["width"]
    height = video_stream["height"]
    fps_str = video_stream.get("r_frame_rate", "30/1")
    num, den = map(int, fps_str.split("/"))
    fps = num / den
    duration = float(fmt.get("duration", 0))
    total_frames = int(duration * fps) if duration > 0 else 0
    bitrate = int(fmt.get("bit_rate", 0))
    file_size = int(fmt.get("size", 0))
    codec = video_stream.get("codec_name", "unknown")
    format_name = fmt.get("format_name", "unknown")

    rotation = 0
    if "tags" in video_stream and "rotate" in video_stream["tags"]:
        rotation = int(video_stream["tags"]["rotate"])

    return VideoMetadata(
        width=width,
        height=height,
        fps=fps,
        duration_seconds=duration,
        total_frames=total_frames,
        codec=codec,
        bitrate=bitrate,
        format=format_name,
        file_size_bytes=file_size,
        has_audio=audio_stream is not None,
        audio_codec=audio_stream.get("codec_name") if audio_stream else None,
        audio_bitrate=int(audio_stream.get("bit_rate", 0)) if audio_stream else None,
        rotation=rotation,
    )


async def transcode_video(
    input_path: Path,
    output_path: Path,
    codec: str = "libx264",
    preset: str = "medium",
    crf: int = 23,
    width: Optional[int] = None,
    height: Optional[int] = None,
    fps: Optional[float] = None,
    hwaccel: Optional[str] = None,
) -> None:
    """Transcode video using FFmpeg with hardware acceleration"""
    cmd = ["ffmpeg", "-y", "-v", "error"]
    
    if hwaccel == "nvidia":
        cmd.extend(["-hwaccel", "cuda", "-hwaccel_output_format", "cuda"])
    elif hwaccel == "vaapi":
        cmd.extend(["-hwaccel", "vaapi"])

    cmd.extend(["-i", str(input_path)])

    vf_filters = []
    if width and height:
        vf_filters.append(f"scale={width}:{height}:flags=lanczos")
    if fps:
        vf_filters.append(f"fps={fps}")

    if vf_filters:
        cmd.extend(["-vf", ",".join(vf_filters)])

    if hwaccel == "nvidia":
        cmd.extend(["-c:v", "h264_nvenc", "-preset", preset, "-cq", str(crf)])
    elif hwaccel == "vaapi":
        cmd.extend(["-c:v", "h264_vaapi", "-qp", str(crf)])
    else:
        cmd.extend(["-c:v", codec, "-preset", preset, "-crf", str(crf)])

    cmd.extend(["-c:a", "aac", "-b:a", "128k", str(output_path)])

    logger.debug("Running FFmpeg command", cmd=" ".join(cmd))
    
    proc = await asyncio.create_subprocess_exec(
        *cmd,
        stdout=asyncio.subprocess.PIPE,
        stderr=asyncio.subprocess.PIPE,
    )
    stdout, stderr = await proc.communicate()

    if proc.returncode != 0:
        raise RuntimeError(f"FFmpeg failed: {stderr.decode()}")


def estimate_processing_time(
    total_frames: int,
    fps: float,
    algorithm: str,
    gpu_enabled: bool = True,
) -> int:
    """Estimate processing time in seconds"""
    base_fps = {
        "traditional": 30 if not gpu_enabled else 60,
        "difrint": 15 if gpu_enabled else 3,
        "stable_net": 10 if gpu_enabled else 2,
        "raft": 8 if gpu_enabled else 1,
        "hybrid": 20 if gpu_enabled else 5,
    }
    proc_fps = base_fps.get(algorithm, 10)
    return int(total_frames / proc_fps * 1.5)  # 1.5x safety factor