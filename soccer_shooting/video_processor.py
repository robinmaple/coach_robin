import cv2
import numpy as np
import os

def extract_frames(video_path, sampling_rate=3):
    """
    Extract frames from video with given sampling rate
    Returns: List of frames (numpy arrays)
    """
    cap = cv2.VideoCapture(video_path)
    frames = []
    frame_count = 0
    
    while cap.isOpened():
        ret, frame = cap.read()
        if not ret:
            break
            
        if frame_count % sampling_rate == 0:
            frames.append(frame)
            
        frame_count += 1
    
    cap.release()
    return frames

def save_processed_video(frames, output_path, fps=30):
    """
    Save processed frames as video
    """
    if not frames:
        return False
    
    height, width = frames[0].shape[:2]
    fourcc = cv2.VideoWriter_fourcc(*'mp4v')
    out = cv2.VideoWriter(output_path, fourcc, fps, (width, height))
    
    for frame in frames:
        out.write(frame)
    
    out.release()
    return True