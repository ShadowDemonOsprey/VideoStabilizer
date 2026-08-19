#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Video Stabilizer - DaVinci Resolve Plugin

Provides AI-powered video stabilization within DaVinci Resolve.
"""

import json
import os
import sys
import tempfile
import threading
import time
from pathlib import Path
from typing import Dict, List, Optional, Any

# DaVinci Resolve scripting
try:
    import DaVinciResolveScript as dvr
except ImportError:
    # Mock for development
    class MockResolve:
        def GetProjectManager(self): return None
    dvr = type('dvr', (), {'scriptapp': lambda x: MockResolve()})()

import requests
from urllib.parse import urljoin


class VideoStabilizerPlugin:
    """Main plugin class for DaVinci Resolve integration."""
    
    def __init__(self):
        self.resolve = dvr.scriptapp("Resolve")
        self.project_manager = self.resolve.GetProjectManager()
        self.project = None
        self.timeline = None
        self.media_pool = None
        
        # Settings
        self.settings = self.load_settings()
        self.api_endpoint = self.settings.get("api_endpoint", "https://api.videostabilizer.ai")
        self.api_key = self.settings.get("api_key", "")
        
        # UI state
        self.ui_manager = None
        self.is_processing = False
        self.current_jobs = {}
    
    def load_settings(self) -> Dict:
        """Load plugin settings from Resolve preferences."""
        try:
            prefs = self.project_manager.GetPrefs()
            settings_str = prefs.get("VideoStabilizer", "{}")
            return json.loads(settings_str)
        except:
            return {}
    
    def save_settings(self):
        """Save plugin settings to Resolve preferences."""
        try:
            prefs = self.project_manager.GetPrefs()
            prefs["VideoStabilizer"] = json.dumps(self.settings)
            self.project_manager.SetPrefs(prefs)
        except Exception as e:
            print(f"Failed to save settings: {e}")
    
    def get_current_project(self):
        """Get current project and timeline."""
        self.project = self.project_manager.GetCurrentProject()
        if self.project:
            self.timeline = self.project.GetCurrentTimeline()
            self.media_pool = self.project.GetMediaPool()
        return self.project is not None
    
    def get_selected_clips(self) -> List[Dict]:
        """Get selected clips from current timeline."""
        if not self.get_current_project() or not self.timeline:
            return []
        
        clips = []
        track_count = self.timeline.GetTrackCount("video")
        
        for track_index in range(1, track_count + 1):
            items = self.timeline.GetItemListInTrack("video", track_index)
            for item in items:
                if item.GetSelected():
                    clip_info = {
                        "name": item.GetName(),
                        "start": item.GetStart(),
                        "end": item.GetEnd(),
                        "track": track_index,
                        "media_pool_item": item.GetMediaPoolItem(),
                        "file_path": self.get_media_path(item.GetMediaPoolItem()),
                    }
                    clips.append(clip_info)
        
        return clips
    
    def get_media_path(self, media_pool_item) -> Optional[str]:
        """Get file path for media pool item."""
        try:
            clip_property = media_pool_item.GetClipProperty()
            return clip_property.get("File Path", "")
        except:
            return None
    
    def stabilize_clips(self, clips: List[Dict], options: Dict) -> Dict:
        """Submit clips for stabilization."""
        results = {}
        
        for clip in clips:
            if not clip["file_path"] or not os.path.exists(clip["file_path"]):
                results[clip["name"]] = {"error": "Media file not found"}
                continue
            
            try:
                job_id = self.submit_stabilization_job(clip["file_path"], options)
                self.current_jobs[job_id] = {
                    "clip": clip,
                    "options": options,
                    "status": "submitted",
                }
                results[clip["name"]] = {"job_id": job_id, "status": "submitted"}
            except Exception as e:
                results[clip["name"]] = {"error": str(e)}
        
        # Start monitoring
        if self.current_jobs:
            self.start_job_monitor()
        
        return results
    
    def submit_stabilization_job(self, file_path: str, options: Dict) -> str:
        """Submit a single stabilization job to API."""
        url = urljoin(self.api_endpoint, "/api/v1/jobs")
        
        with open(file_path, "rb") as f:
            files = {"file": (os.path.basename(file_path), f, "video/mp4")}
            data = {
                "algorithm": options.get("algorithm", "hybrid"),
                "strength": str(options.get("strength", 0.8)),
                "output_format": options.get("output_format", "mov"),
                "output_codec": options.get("output_codec", "prores"),
                "rolling_shutter_correction": str(options.get("rolling_shutter", True)).lower(),
                "crop_factor": str(options.get("crop_factor", 0.1)),
            }
            
            headers = {"Authorization": f"Bearer {self.api_key}"} if self.api_key else {}
            
            response = requests.post(url, files=files, data=data, headers=headers, timeout=60)
            response.raise_for_status()
            
            return response.json()["job_id"]
    
    def check_job_status(self, job_id: str) -> Dict:
        """Check job status from API."""
        url = urljoin(self.api_endpoint, f"/api/v1/jobs/{job_id}")
        headers = {"Authorization": f"Bearer {self.api_key}"} if self.api_key else {}
        
        response = requests.get(url, headers=headers, timeout=30)
        response.raise_for_status()
        
        return response.json()
    
    def start_job_monitor(self):
        """Start background thread to monitor jobs."""
        def monitor():
            while self.current_jobs and self.is_processing:
                for job_id, job_info in list(self.current_jobs.items()):
                    try:
                        status = self.check_job_status(job_id)
                        job_info["status"] = status["status"]
                        job_info["progress"] = status.get("progress_percent", 0)
                        
                        if status["status"] == "completed":
                            self.handle_job_completed(job_id, status)
                        elif status["status"] == "failed":
                            self.handle_job_failed(job_id, status)
                    except Exception as e:
                        print(f"Error checking job {job_id}: {e}")
                
                time.sleep(2)
        
        self.is_processing = True
        thread = threading.Thread(target=monitor, daemon=True)
        thread.start()
    
    def handle_job_completed(self, job_id: str, status: Dict):
        """Handle completed stabilization job."""
        job_info = self.current_jobs.pop(job_id, None)
        if not job_info:
            return
        
        clip = job_info["clip"]
        output_url = status.get("output_url")
        
        if output_url:
            # Download and import stabilized clip
            self.import_stabilized_clip(clip, output_url)
        
        # Update UI
        self.update_ui_progress(clip["name"], 100, "Completed")
    
    def handle_job_failed(self, job_id: str, status: Dict):
        """Handle failed stabilization job."""
        job_info = self.current_jobs.pop(job_id, None)
        if not job_info:
            return
        
        clip = job_info["clip"]
        error = status.get("error_message", "Unknown error")
        
        self.update_ui_progress(clip["name"], 0, f"Failed: {error}")
    
    def import_stabilized_clip(self, clip: Dict, url: str):
        """Download and import stabilized clip to media pool."""
        try:
            # Download to temp file
            response = requests.get(url, stream=True, timeout=120)
            response.raise_for_status()
            
            suffix = Path(url).suffix or ".mov"
            with tempfile.NamedTemporaryFile(suffix=suffix, delete=False) as tmp:
                for chunk in response.iter_content(chunk_size=8192):
                    tmp.write(chunk)
                temp_path = tmp.name
            
            # Import to media pool
            self.media_pool.ImportMedia([temp_path])
            
            # Find imported clip
            root_folder = self.media_pool.GetRootFolder()
            clips = root_folder.GetClipList()
            for imported_clip in clips:
                if imported_clip.GetClipProperty("File Path") == temp_path:
                    # Replace in timeline
                    self.replace_clip_in_timeline(clip, imported_clip)
                    break
            
            # Cleanup temp file
            os.unlink(temp_path)
            
        except Exception as e:
            print(f"Failed to import stabilized clip: {e}")
    
    def replace_clip_in_timeline(self, original_clip: Dict, new_clip: Any):
        """Replace clip in timeline with stabilized version."""
        try:
            # Get timeline item
            items = self.timeline.GetItemListInTrack("video", original_clip["track"])
            for item in items:
                if item.GetMediaPoolItem() == original_clip["media_pool_item"]:
                    # Replace media
                    item.ReplaceMedia(new_clip)
                    break
        except Exception as e:
            print(f"Failed to replace clip in timeline: {e}")
    
    def update_ui_progress(self, clip_name: str, progress: float, status: str):
        """Update UI with progress."""
        if self.ui_manager:
            self.ui_manager.update_progress(clip_name, progress, status)
    
    def cancel_all_jobs(self):
        """Cancel all running jobs."""
        self.is_processing = False
        
        for job_id in list(self.current_jobs.keys()):
            try:
                url = urljoin(self.api_endpoint, f"/api/v1/jobs/{job_id}")
                headers = {"Authorization": f"Bearer {self.api_key}"} if self.api_key else {}
                requests.delete(url, headers=headers, timeout=10)
            except:
                pass
        
        self.current_jobs.clear()
        if self.ui_manager:
            self.ui_manager.on_cancel_all()


class PluginUI:
    """UI manager for the plugin panel."""
    
    def __init__(self, plugin: VideoStabilizerPlugin):
        self.plugin = plugin
        self.window = None
        self.widgets = {}
    
    def create_ui(self):
        """Create the plugin UI panel."""
        # This would use DaVinci Resolve's UI framework
        # For now, we'll create a basic structure
        pass
    
    def update_progress(self, clip_name: str, progress: float, status: str):
        """Update progress display."""
        pass
    
    def on_cancel_all(self):
        """Handle cancel all action."""
        pass


def GetPlugin():
    """Entry point for DaVinci Resolve plugin system."""
    return VideoStabilizerPlugin()


# Menu action handlers
def stabilize_selected():
    """Menu action: Stabilize selected clips."""
    plugin = GetPlugin()
    if not plugin.get_current_project():
        print("No project open")
        return
    
    clips = plugin.get_selected_clips()
    if not clips:
        print("No clips selected")
        return
    
    options = {
        "algorithm": plugin.settings.get("default_algorithm", "hybrid"),
        "strength": plugin.settings.get("default_strength", 0.8),
        "output_format": "mov",
        "output_codec": plugin.settings.get("output_codec", "prores"),
        "rolling_shutter": True,
    }
    
    results = plugin.stabilize_clips(clips, options)
    print(f"Submitted {len(results)} clips for stabilization")


def stabilize_timeline():
    """Menu action: Stabilize entire timeline."""
    plugin = GetPlugin()
    if not plugin.get_current_project():
        return
    
    # Get all clips in timeline
    all_clips = []
    track_count = plugin.timeline.GetTrackCount("video")
    
    for track_index in range(1, track_count + 1):
        items = plugin.timeline.GetItemListInTrack("video", track_index)
        for item in items:
            clip_info = {
                "name": item.GetName(),
                "start": item.GetStart(),
                "end": item.GetEnd(),
                "track": track_index,
                "media_pool_item": item.GetMediaPoolItem(),
                "file_path": plugin.get_media_path(item.GetMediaPoolItem()),
            }
            all_clips.append(clip_info)
    
    if not all_clips:
        print("No clips in timeline")
        return
    
    options = {
        "algorithm": plugin.settings.get("default_algorithm", "hybrid"),
        "strength": plugin.settings.get("default_strength", 0.8),
        "output_format": "mov",
        "output_codec": plugin.settings.get("output_codec", "prores"),
        "rolling_shutter": True,
    }
    
    results = plugin.stabilize_clips(all_clips, options)
    print(f"Submitted {len(results)} clips for stabilization")


def show_panel():
    """Menu action: Show plugin panel."""
    plugin = GetPlugin()
    if not plugin.ui_manager:
        plugin.ui_manager = PluginUI(plugin)
    plugin.ui_manager.create_ui()


# Register menu items
def RegisterMenus():
    """Register plugin menu items."""
    return [
        {
            "name": "Video Stabilizer",
            "items": [
                {"name": "Stabilize Selected Clips", "action": "stabilize_selected"},
                {"name": "Stabilize Timeline", "action": "stabilize_timeline"},
                {"separator": True},
                {"name": "Open Panel", "action": "show_panel"},
                {"name": "Settings", "action": "show_settings"},
            ]
        }
    ]


if __name__ == "__main__":
    # For testing outside Resolve
    print("Video Stabilizer DaVinci Resolve Plugin")
    print("This plugin must be run within DaVinci Resolve")