import math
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
                
                # Calculate additional metrics for this frame
                frame_metrics = self.calculate_frame_metrics(keypoints)
                
                keypoints_list.append({
                    "frame": i,
                    "keypoints": keypoints,
                    "metrics": frame_metrics,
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
                    "metrics": None,
                    "confidence": 0.0
                })
            
            annotated_frames.append(annotated_frame)
        
        return keypoints_list, annotated_frames

    def calculate_frame_metrics(self, keypoints):
        """
        Calculate joint angles and other metrics for a single frame
        """
        if not keypoints:
            return {}
        
        metrics = {}
        
        # Extract keypoints as numpy arrays
        left_hip = np.array(keypoints["LEFT_HIP"][:2])
        right_hip = np.array(keypoints["RIGHT_HIP"][:2])
        left_knee = np.array(keypoints["LEFT_KNEE"][:2])
        right_knee = np.array(keypoints["RIGHT_KNEE"][:2])
        left_ankle = np.array(keypoints["LEFT_ANKLE"][:2])
        right_ankle = np.array(keypoints["RIGHT_ANKLE"][:2])
        left_shoulder = np.array(keypoints["LEFT_SHOULDER"][:2])
        right_shoulder = np.array(keypoints["RIGHT_SHOULDER"][:2])
        
        # 1. Knee angles
        metrics["left_knee_angle"] = self.calculate_joint_angle(left_hip, left_knee, left_ankle)
        metrics["right_knee_angle"] = self.calculate_joint_angle(right_hip, right_knee, right_ankle)
        
        # 2. Hip angles (trunk-leg angle)
        metrics["left_hip_angle"] = self.calculate_joint_angle(
            left_shoulder, left_hip, left_knee
        )
        metrics["right_hip_angle"] = self.calculate_joint_angle(
            right_shoulder, right_hip, right_knee
        )
        
        # 3. Body lean (angle between vertical and spine)
        spine_vector = np.array(keypoints["LEFT_HIP"][:2]) - np.array(keypoints["LEFT_SHOULDER"][:2])
        vertical_vector = np.array([0, 1])
        if np.linalg.norm(spine_vector) > 0:
            cos_lean = np.dot(spine_vector, vertical_vector) / (np.linalg.norm(spine_vector) * np.linalg.norm(vertical_vector))
            metrics["body_lean_angle"] = math.degrees(math.acos(np.clip(cos_lean, -1, 1)))
        else:
            metrics["body_lean_angle"] = None
        
        # 4. Balance (distance between ankles relative to hips)
        hip_width = np.linalg.norm(left_hip - right_hip)
        ankle_width = np.linalg.norm(left_ankle - right_ankle)
        metrics["balance_ratio"] = ankle_width / hip_width if hip_width > 0 else None
        
        # 5. Plant foot identification (which foot is lower)
        if left_ankle[1] > right_ankle[1]:  # Higher y = lower in image
            metrics["plant_foot"] = "LEFT"
            metrics["kicking_foot"] = "RIGHT"
            metrics["plant_ankle_height"] = left_ankle[1]
            metrics["kicking_ankle_height"] = right_ankle[1]
        else:
            metrics["plant_foot"] = "RIGHT"
            metrics["kicking_foot"] = "LEFT"
            metrics["plant_ankle_height"] = right_ankle[1]
            metrics["kicking_ankle_height"] = left_ankle[1]
        
        # 6. Arm positions (normalized distance from body)
        left_arm_extension = np.linalg.norm(left_shoulder - keypoints["LEFT_WRIST"][:2])
        right_arm_extension = np.linalg.norm(right_shoulder - keypoints["RIGHT_WRIST"][:2])
        shoulder_width = np.linalg.norm(left_shoulder - right_shoulder)
        
        if shoulder_width > 0:
            metrics["left_arm_extension_ratio"] = left_arm_extension / shoulder_width
            metrics["right_arm_extension_ratio"] = right_arm_extension / shoulder_width
        else:
            metrics["left_arm_extension_ratio"] = None
            metrics["right_arm_extension_ratio"] = None
        
        return metrics

    def calculate_joint_angle(self, point_a, point_b, point_c):
        """
        Calculate angle ABC (with B as the vertex)
        Returns angle in degrees
        """
        ba = point_a - point_b
        bc = point_c - point_b
        
        norm_ba = np.linalg.norm(ba)
        norm_bc = np.linalg.norm(bc)
        
        if norm_ba > 0 and norm_bc > 0:
            cosine_angle = np.dot(ba, bc) / (norm_ba * norm_bc)
            cosine_angle = np.clip(cosine_angle, -1, 1)
            return math.degrees(math.acos(cosine_angle))
        return None

    def get_keypoints_at_frame(self, keypoints_list, frame_idx):
        """
        Get keypoints and metrics for a specific frame
        """
        if 0 <= frame_idx < len(keypoints_list):
            return keypoints_list[frame_idx]
        return None

    def extract_motion_phases(self, keypoints_list, kick_frame_idx):
        """
        Segment the motion into phases based on kick frame
        Returns dict with frame ranges for each phase
        """
        total_frames = len(keypoints_list)
        
        if total_frames < 10:
            return {"error": "Insufficient frames for phase analysis"}
        
        # Define phase boundaries (empirical, can be tuned)
        preparation_start = max(0, kick_frame_idx - 8)
        execution_start = max(0, kick_frame_idx - 3)
        follow_through_end = min(total_frames - 1, kick_frame_idx + 5)
        
        phases = {
            "preparation": {
                "start_frame": preparation_start,
                "end_frame": execution_start - 1,
                "description": "Wind-up and plant foot placement"
            },
            "execution": {
                "start_frame": execution_start,
                "end_frame": kick_frame_idx + 1,
                "description": "Kicking leg swing and ball impact"
            },
            "follow_through": {
                "start_frame": kick_frame_idx + 2,
                "end_frame": follow_through_end,
                "description": "Post-impact motion and recovery"
            }
        }
        
        # Calculate phase-specific metrics
        for phase_name, phase_info in phases.items():
            phase_frames = keypoints_list[phase_info["start_frame"]:phase_info["end_frame"]+1]
            valid_frames = [f for f in phase_frames if f["keypoints"]]
            
            if valid_frames:
                # Calculate average plant foot angle during phase
                plant_angles = []
                for frame in valid_frames:
                    if frame["metrics"] and "plant_foot" in frame["metrics"]:
                        plant_foot = frame["metrics"]["plant_foot"]
                        if plant_foot == "LEFT":
                            angle = frame["metrics"]["left_knee_angle"]
                        else:
                            angle = frame["metrics"]["right_knee_angle"]
                        if angle:
                            plant_angles.append(angle)
                
                phase_info["avg_plant_knee_angle"] = np.mean(plant_angles) if plant_angles else None
                phase_info["valid_frames"] = len(valid_frames)
                phase_info["total_frames"] = len(phase_frames)
        
        return phases

    def calculate_velocity_trajectory(self, keypoints_list, joint_name="LEFT_ANKLE"):
        """
        Calculate velocity trajectory for a specific joint
        Returns list of velocities between consecutive frames
        """
        velocities = []
        
        for i in range(1, len(keypoints_list)):
            if (keypoints_list[i]["keypoints"] and 
                keypoints_list[i-1]["keypoints"] and
                joint_name in keypoints_list[i]["keypoints"] and
                joint_name in keypoints_list[i-1]["keypoints"]):
                
                current_pos = np.array(keypoints_list[i]["keypoints"][joint_name][:2])
                prev_pos = np.array(keypoints_list[i-1]["keypoints"][joint_name][:2])
                
                velocity = np.linalg.norm(current_pos - prev_pos)
                velocities.append({
                    "frame": i,
                    "velocity": float(velocity),
                    "from_frame": i-1,
                    "to_frame": i
                })
        
        return velocities

    def close(self):
        self.pose.close()
