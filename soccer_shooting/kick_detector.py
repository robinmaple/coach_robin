import numpy as np

def detect_kick_moment(keypoints_list):
    """
    Detect kick moment based on foot velocity
    Returns: Index of kick frame in keypoints_list
    """
    if len(keypoints_list) < 3:
        return 0
    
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
        return 0
    
    # Find frame with peak velocity (likely kick moment)
    kick_frame_idx = valid_frames[np.argmax(velocities)]
    return kick_frame_idx