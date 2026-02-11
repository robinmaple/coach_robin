import numpy as np
import yaml
import os

def load_config():
    """Load configuration from YAML file"""
    config_path = os.path.join(os.path.dirname(__file__), '..', 'config.yaml')
    with open(config_path, 'r') as f:
        return yaml.safe_load(f)

def get_age_group(age):
    """Determine age group from age"""
    if age <= 10:
        return "u10"
    elif age <= 14:
        return "u14"
    else:
        return "u18"

def distance(p1, p2):
    """Calculate Euclidean distance between two points"""
    return np.sqrt((p1[0] - p2[0])**2 + (p1[1] - p2[1])**2)

def analyze_plant_foot(keypoints_list, kick_frame_idx, age):
    """
    Analyze plant foot stability at kick moment
    Returns: Score 0-100
    """
    config = load_config()
    age_group = get_age_group(age)
    
    # Get keypoints at kick moment
    if kick_frame_idx >= len(keypoints_list) or not keypoints_list[kick_frame_idx]["keypoints"]:
        return 50.0  # Default score if detection failed
    
    kp = keypoints_list[kick_frame_idx]["keypoints"]
    
    # Get hip positions
    left_hip = np.array(kp["LEFT_HIP"][:2])
    right_hip = np.array(kp["RIGHT_HIP"][:2])
    
    # Calculate hip width
    hip_width = distance(left_hip, right_hip)
    if hip_width < 0.01:  # Avoid division by zero
        hip_width = 0.01
    
    # Get ankle positions
    left_ankle = np.array(kp["LEFT_ANKLE"][:2])
    right_ankle = np.array(kp["RIGHT_ANKLE"][:2])
    
    # Determine which foot is lower (likely plant foot)
    if left_ankle[1] > right_ankle[1]:  # Y increases downward
        plant_foot = left_ankle
        support_hip = left_hip
    else:
        plant_foot = right_ankle
        support_hip = right_hip
    
    # Calculate plant distance ratio
    plant_distance = distance(plant_foot, support_hip)
    ratio = plant_distance / hip_width
    
    # Get optimal values from config
    optimal_ratio = config["age_groups"][age_group]["optimal_plant_ratio"]
    tolerance = config["age_groups"][age_group]["plant_tolerance"]
    
    # Calculate score (0-100)
    deviation = abs(ratio - optimal_ratio)
    if deviation > tolerance:
        score = 0
    else:
        score = 100 * (1 - deviation / tolerance)
    
    return round(score, 1), ratio, optimal_ratio