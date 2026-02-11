import numpy as np
import math

def detect_kick_moment(keypoints_list):
    """
    Enhanced kick moment detection with kinematic data extraction
    Returns: dict with kick frame index, velocities, and plant foot analysis
    """
    if len(keypoints_list) < 3:
        return {
            "kick_frame_idx": 0,
            "peak_velocity": 0,
            "plant_foot_angle": None,
            "is_valid_kick": False,
            "error": "Insufficient frames"
        }
    
    # Calculate foot velocities
    velocities = []
    valid_frames = []
    
    for i in range(1, len(keypoints_list)):
        if keypoints_list[i]["keypoints"] and keypoints_list[i-1]["keypoints"]:
            # Get ankle positions
            left_ankle_current = np.array(keypoints_list[i]["keypoints"]["LEFT_ANKLE"][:2])
            left_ankle_previous = np.array(keypoints_list[i-1]["keypoints"]["LEFT_ANKLE"][:2])
            right_ankle_current = np.array(keypoints_list[i]["keypoints"]["RIGHT_ANKLE"][:2])
            right_ankle_previous = np.array(keypoints_list[i-1]["keypoints"]["RIGHT_ANKLE"][:2])
            
            # Calculate velocities
            left_velocity = np.linalg.norm(left_ankle_current - left_ankle_previous)
            right_velocity = np.linalg.norm(right_ankle_current - right_ankle_previous)
            
            # Use max velocity between two feet
            max_velocity = max(left_velocity, right_velocity)
            velocities.append(max_velocity)
            valid_frames.append(i)
    
    if not velocities:
        return {
            "kick_frame_idx": 0,
            "peak_velocity": 0,
            "plant_foot_angle": None,
            "is_valid_kick": False,
            "error": "No valid keypoints for velocity calculation"
        }
    
    # Find frame with peak velocity (likely kick moment)
    peak_velocity_idx = np.argmax(velocities)
    kick_frame_idx = valid_frames[peak_velocity_idx]
    peak_velocity = velocities[peak_velocity_idx]
    
    # Extract kinematic data at kick moment
    kinematic_data = extract_kick_kinematics(keypoints_list, kick_frame_idx)
    
    # Validate if this is actually a kick motion
    is_valid_kick = validate_kick_detection(
        keypoints_list, kick_frame_idx, peak_velocity, kinematic_data
    )
    
    return {
        "kick_frame_idx": kick_frame_idx,
        "peak_velocity": float(peak_velocity),
        "plant_foot_angle": kinematic_data.get("plant_foot_angle"),
        "plant_foot_side": kinematic_data.get("plant_foot_side"),
        "kicking_foot_side": kinematic_data.get("kicking_foot_side"),
        "hip_width": kinematic_data.get("hip_width"),
        "plant_foot_position": kinematic_data.get("plant_foot_position"),
        "is_valid_kick": is_valid_kick,
        "velocity_profile": velocities[:10] if len(velocities) >= 10 else velocities  # First 10 velocities for analysis
    }

def extract_kick_kinematics(keypoints_list, kick_frame_idx):
    """
    Extract kinematic data at the kick moment
    Returns: dict with plant foot angle, hip width, and other metrics
    """
    if (kick_frame_idx >= len(keypoints_list) or 
        not keypoints_list[kick_frame_idx]["keypoints"]):
        return {}
    
    keypoints = keypoints_list[kick_frame_idx]["keypoints"]
    
    # Get positions (normalized coordinates)
    left_ankle = np.array(keypoints["LEFT_ANKLE"][:2])
    right_ankle = np.array(keypoints["RIGHT_ANKLE"][:2])
    left_hip = np.array(keypoints["LEFT_HIP"][:2])
    right_hip = np.array(keypoints["RIGHT_HIP"][:2])
    left_knee = np.array(keypoints["LEFT_KNEE"][:2])
    right_knee = np.array(keypoints["RIGHT_KNEE"][:2])
    
    # Determine which foot is lower (likely plant foot)
    if left_ankle[1] > right_ankle[1]:  # y coordinate: higher value = lower in image
        plant_foot = "LEFT"
        kicking_foot = "RIGHT"
        plant_ankle = left_ankle
        kicking_ankle = right_ankle
        plant_hip = left_hip
        kicking_hip = right_hip
        plant_knee = left_knee
    else:
        plant_foot = "RIGHT"
        kicking_foot = "LEFT"
        plant_ankle = right_ankle
        kicking_ankle = left_ankle
        plant_hip = right_hip
        kicking_hip = left_hip
        plant_knee = right_knee
    
    # Calculate plant foot angle (ankle-hip line vs vertical)
    # Vector from hip to ankle
    hip_to_ankle = plant_ankle - plant_hip
    
    # Vertical vector (downward)
    vertical_vector = np.array([0, 1])
    
    # Calculate angle in degrees
    if np.linalg.norm(hip_to_ankle) > 0:
        cos_angle = np.dot(hip_to_ankle, vertical_vector) / (np.linalg.norm(hip_to_ankle) * np.linalg.norm(vertical_vector))
        plant_foot_angle = math.degrees(math.acos(np.clip(cos_angle, -1, 1)))
    else:
        plant_foot_angle = None
    
    # Calculate hip width (distance between hips)
    hip_width = np.linalg.norm(left_hip - right_hip)
    
    # Calculate knee extension for kicking leg
    kicking_leg_angle = None
    if plant_foot == "LEFT":
        # Right leg is kicking: hip-knee-ankle angle
        hip_to_knee = right_knee - right_hip
        knee_to_ankle = right_ankle - right_knee
        if (np.linalg.norm(hip_to_knee) > 0 and np.linalg.norm(knee_to_ankle) > 0):
            cos_knee_angle = np.dot(hip_to_knee, knee_to_ankle) / (
                np.linalg.norm(hip_to_knee) * np.linalg.norm(knee_to_ankle)
            )
            kicking_leg_angle = math.degrees(math.acos(np.clip(cos_knee_angle, -1, 1)))
    else:
        # Left leg is kicking
        hip_to_knee = left_knee - left_hip
        knee_to_ankle = left_ankle - left_knee
        if (np.linalg.norm(hip_to_knee) > 0 and np.linalg.norm(knee_to_ankle) > 0):
            cos_knee_angle = np.dot(hip_to_knee, knee_to_ankle) / (
                np.linalg.norm(hip_to_knee) * np.linalg.norm(knee_to_ankle)
            )
            kicking_leg_angle = math.degrees(math.acos(np.clip(cos_knee_angle, -1, 1)))
    
    return {
        "plant_foot_angle": plant_foot_angle,
        "plant_foot_side": plant_foot,
        "kicking_foot_side": kicking_foot,
        "hip_width": float(hip_width),
        "plant_foot_position": plant_ankle.tolist(),
        "kicking_leg_angle": kicking_leg_angle,
        "plant_hip_position": plant_hip.tolist(),
        "kicking_ankle_position": kicking_ankle.tolist()
    }

def validate_kick_detection(keypoints_list, kick_frame_idx, peak_velocity, kinematic_data, 
                           min_velocity_threshold=0.01, max_angle_threshold=45):
    """
    Validate if detected kick is actually a shooting motion
    Returns: True if valid kick, False otherwise
    """
    # Check peak velocity threshold
    if peak_velocity < min_velocity_threshold:
        return False
    
    # Check if we have enough frames before and after kick
    if kick_frame_idx < 2 or kick_frame_idx >= len(keypoints_list) - 2:
        return False
    
    # Check if plant foot angle is reasonable for shooting
    plant_foot_angle = kinematic_data.get("plant_foot_angle")
    if plant_foot_angle is not None and plant_foot_angle > max_angle_threshold:
        # Plant foot should be relatively vertical (< 45 degrees)
        return False
    
    # Check if kicking ankle is higher than plant ankle at kick moment
    if kick_frame_idx < len(keypoints_list) and keypoints_list[kick_frame_idx]["keypoints"]:
        kp = keypoints_list[kick_frame_idx]["keypoints"]
        left_ankle_y = kp["LEFT_ANKLE"][1]
        right_ankle_y = kp["RIGHT_ANKLE"][1]
        
        # For a kick, one ankle should be significantly higher (kicking foot)
        ankle_diff = abs(left_ankle_y - right_ankle_y)
        if ankle_diff < 0.02:  # Too close together
            return False
    
    return True