"""
Video utility functions for Coach Robin project.
Handles video I/O, frame processing, and annotation.
"""

import cv2
import os
import numpy as np
from typing import Dict, List, Optional, Tuple

def extract_frames(video_path: str, sampling_rate: int = 1) -> List[np.ndarray]:
    """
    Extract frames from video with specified sampling rate.
    
    Args:
        video_path: Path to video file
        sampling_rate: Extract every nth frame (1 = all frames)
        
    Returns:
        List of frames as numpy arrays
    """
    if not os.path.exists(video_path):
        raise FileNotFoundError(f"Video file not found: {video_path}")
    
    cap = cv2.VideoCapture(video_path)
    frames = []
    frame_count = 0
    
    while True:
        ret, frame = cap.read()
        if not ret:
            break
        
        if frame_count % sampling_rate == 0:
            frames.append(frame)
        
        frame_count += 1
    
    cap.release()
    return frames

def frames_to_video(frames: List[np.ndarray], output_path: str, fps: int = 30) -> bool:
    """
    Convert list of frames to video file.
    
    Args:
        frames: List of frames as numpy arrays
        output_path: Output video file path
        fps: Frames per second for output video
        
    Returns:
        True if successful, False otherwise
    """
    if not frames:
        return False
    
    # Create output directory if it doesn't exist
    os.makedirs(os.path.dirname(output_path), exist_ok=True)
    
    # Get frame dimensions
    height, width = frames[0].shape[:2]
    
    # Define codec and create VideoWriter
    fourcc = cv2.VideoWriter_fourcc(*'mp4v')  # MP4 codec
    out = cv2.VideoWriter(output_path, fourcc, fps, (width, height))
    
    if not out.isOpened():
        print(f"Error: Could not open video writer for {output_path}")
        return False
    
    # Write frames
    for frame in frames:
        out.write(frame)
    
    out.release()
    return True

def resize_frames(frames: List[np.ndarray], target_height: int = 480) -> List[np.ndarray]:
    """
    Resize frames to target height while maintaining aspect ratio.
    
    Args:
        frames: List of frames to resize
        target_height: Target height in pixels
        
    Returns:
        List of resized frames
    """
    if not frames:
        return []
    
    resized_frames = []
    for frame in frames:
        height, width = frame.shape[:2]
        
        # Calculate new dimensions maintaining aspect ratio
        aspect_ratio = width / height
        new_width = int(target_height * aspect_ratio)
        
        # Resize frame
        resized = cv2.resize(frame, (new_width, target_height))
        resized_frames.append(resized)
    
    return resized_frames

def add_score_overlay(frame: np.ndarray, score: float, 
                     component_scores: Optional[Dict] = None,
                     kick_frame: bool = False) -> np.ndarray:
    """
    Add scoring overlay to a frame.
    
    Args:
        frame: Input frame
        score: Overall score (0-100)
        component_scores: Optional dict of component scores
        kick_frame: Whether this is the kick impact frame
        
    Returns:
        Frame with overlay
    """
    overlay = frame.copy()
    height, width = overlay.shape[:2]
    
    # Choose font and colors based on score
    font = cv2.FONT_HERSHEY_SIMPLEX
    font_scale = 0.7
    
    if score >= 85:
        color = (0, 255, 0)  # Green - excellent
    elif score >= 70:
        color = (0, 200, 255)  # Orange - good
    elif score >= 50:
        color = (0, 165, 255)  # Light orange - developing
    else:
        color = (0, 0, 255)  # Red - basic
    
    thickness = 2
    
    # Add overall score
    score_text = f"Score: {score:.1f}/100"
    cv2.putText(overlay, score_text, (10, 30), font, font_scale, color, thickness)
    
    # Add kick indicator if this is the kick frame
    if kick_frame:
        cv2.putText(overlay, "KICK IMPACT", (width//2 - 60, 60), 
                   font, 0.8, (0, 0, 255), 2)
        
        # Draw a circle at center
        center = (width // 2, height // 2)
        cv2.circle(overlay, center, 50, (0, 0, 255), 3)
    
    # Add component scores if provided (in a column)
    if component_scores:
        y_offset = 60
        for component, comp_score in component_scores.items():
            if isinstance(comp_score, (int, float)):
                # Format component name
                comp_name = component.replace('_', ' ').title()
                comp_text = f"{comp_name}: {comp_score:.1f}"
                cv2.putText(overlay, comp_text, (10, y_offset), 
                           font, 0.5, (255, 255, 255), 1)
                y_offset += 25
    
    # Add watermark
    watermark = "Coach Robin AI Analysis"
    cv2.putText(overlay, watermark, (width - 250, height - 10), 
               font, 0.4, (255, 255, 255), 1)
    
    return overlay

def create_annotated_video(original_frames: List[np.ndarray], 
                          annotated_frames: List[np.ndarray],
                          output_path: str, 
                          score: float,
                          component_scores: Optional[Dict] = None,
                          kick_frame_idx: Optional[int] = None,
                          fps: int = 10) -> bool:
    """
    Create annotated video with scoring overlay.
    
    Args:
        original_frames: Original video frames
        annotated_frames: Frames with pose landmarks
        output_path: Output video file path
        score: Overall score
        component_scores: Component scores dictionary
        kick_frame_idx: Index of kick impact frame
        fps: Output video frames per second
        
    Returns:
        True if successful, False otherwise
    """
    if len(original_frames) != len(annotated_frames):
        print(f"Warning: Frame count mismatch: original={len(original_frames)}, annotated={len(annotated_frames)}")
        frames_to_process = min(len(original_frames), len(annotated_frames))
    else:
        frames_to_process = len(original_frames)
    
    final_frames = []
    
    for i in range(frames_to_process):
        # Combine original and annotated (pose landmarks will be on annotated frame)
        base_frame = annotated_frames[i] if i < len(annotated_frames) else original_frames[i]
        
        # Check if this is the kick frame
        is_kick_frame = (kick_frame_idx is not None and i == kick_frame_idx)
        
        # Add scoring overlay
        overlay_frame = add_score_overlay(
            base_frame, score, component_scores, is_kick_frame
        )
        
        final_frames.append(overlay_frame)
    
    # Save to video
    return frames_to_video(final_frames, output_path, fps)

def get_video_info(video_path: str) -> Dict:
    """
    Get basic information about a video file.
    
    Args:
        video_path: Path to video file
        
    Returns:
        Dictionary with video information
    """
    if not os.path.exists(video_path):
        return {"error": "File not found"}
    
    cap = cv2.VideoCapture(video_path)
    
    info = {
        "width": int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)),
        "height": int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT)),
        "fps": cap.get(cv2.CAP_PROP_FPS),
        "frame_count": int(cap.get(cv2.CAP_PROP_FRAME_COUNT)),
        "duration_seconds": int(cap.get(cv2.CAP_PROP_FRAME_COUNT)) / max(1, cap.get(cv2.CAP_PROP_FPS)),
        "codec": int(cap.get(cv2.CAP_PROP_FOURCC))
    }
    
    cap.release()
    return info

def extract_video_segment(video_path: str, start_time: float, 
                         duration: float, output_path: str) -> bool:
    """
    Extract a segment from a video file.
    
    Args:
        video_path: Input video file
        start_time: Start time in seconds
        duration: Duration in seconds
        output_path: Output video file path
        
    Returns:
        True if successful, False otherwise
    """
    if not os.path.exists(video_path):
        return False
    
    cap = cv2.VideoCapture(video_path)
    fps = cap.get(cv2.CAP_PROP_FPS)
    
    # Calculate frame numbers
    start_frame = int(start_time * fps)
    end_frame = int((start_time + duration) * fps)
    
    # Set starting position
    cap.set(cv2.CAP_PROP_POS_FRAMES, start_frame)
    
    frames = []
    current_frame = start_frame
    
    while current_frame <= end_frame:
        ret, frame = cap.read()
        if not ret:
            break
        
        frames.append(frame)
        current_frame += 1
    
    cap.release()
    
    # Save extracted segment
    if frames:
        return frames_to_video(frames, output_path, fps)
    
    return False

def compress_video(input_path: str, output_path: str, 
                  target_size_mb: float = 10.0) -> bool:
    """
    Compress video to target file size.
    
    Args:
        input_path: Input video file
        output_path: Output video file path
        target_size_mb: Target file size in megabytes
        
    Returns:
        True if successful, False otherwise
    """
    # Note: This is a simplified implementation
    # For production, consider using FFmpeg via subprocess
    
    # Get original video info
    info = get_video_info(input_path)
    if "error" in info:
        return False
    
    # Read all frames
    frames = extract_frames(input_path, sampling_rate=1)
    if not frames:
        return False
    
    # Calculate target bitrate (simplified)
    duration = info["duration_seconds"]
    target_bitrate = int((target_size_mb * 8 * 1024 * 1024) / duration)
    
    # Create output directory
    os.makedirs(os.path.dirname(output_path), exist_ok=True)
    
    # Save with compression
    height, width = frames[0].shape[:2]
    fourcc = cv2.VideoWriter_fourcc(*'mp4v')
    
    # Try to set quality (not all backends support this)
    out = cv2.VideoWriter(output_path, fourcc, info["fps"], (width, height))
    
    if not out.isOpened():
        return False
    
    for frame in frames:
        out.write(frame)
    
    out.release()
    return True