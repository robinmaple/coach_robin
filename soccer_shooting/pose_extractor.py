import mediapipe as mp
import cv2
import numpy as np

class PoseExtractor:
    def __init__(self, min_detection_confidence=0.5):
        # Correct MediaPipe import structure
        self.mp_pose = mp.solutions.pose
        self.pose = self.mp_pose.Pose(
            static_image_mode=False,
            model_complexity=1,
            smooth_landmarks=True,
            enable_segmentation=False,
            smooth_segmentation=True,
            min_detection_confidence=min_detection_confidence,
            min_tracking_confidence=0.5
        )
        self.mp_drawing = mp.solutions.drawing_utils
        
    def extract_pose(self, frames):
        """
        Extract pose keypoints from frames
        Returns: List of dictionaries with keypoints per frame
        """
        keypoints_list = []
        annotated_frames = []
        
        for i, frame in enumerate(frames):
            # Make a copy of the frame for annotation
            annotated_frame = frame.copy()
            
            # Convert BGR to RGB
            rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            
            # Process the frame
            results = self.pose.process(rgb_frame)
            
            if results.pose_landmarks:
                # Extract keypoints
                keypoints = {}
                for idx, landmark in enumerate(results.pose_landmarks.landmark):
                    # Get landmark name
                    landmark_name = self.mp_pose.PoseLandmark(idx).name
                    keypoints[landmark_name] = [
                        landmark.x,  # Normalized x
                        landmark.y,  # Normalized y
                        landmark.z   # Normalized z (depth)
                    ]
                
                keypoints_list.append({
                    "frame": i,
                    "keypoints": keypoints,
                    "confidence": 1.0  # Default confidence
                })
                
                # Draw landmarks on frame for visualization
                self.mp_drawing.draw_landmarks(
                    annotated_frame,
                    results.pose_landmarks,
                    self.mp_pose.POSE_CONNECTIONS,
                    self.mp_drawing.DrawingSpec(color=(0, 255, 0), thickness=2, circle_radius=2),
                    self.mp_drawing.DrawingSpec(color=(255, 0, 0), thickness=2, circle_radius=2)
                )
            else:
                keypoints_list.append({
                    "frame": i,
                    "keypoints": None,
                    "confidence": 0.0
                })
            
            annotated_frames.append(annotated_frame)
        
        return keypoints_list, annotated_frames
    
    def close(self):
        self.pose.close()