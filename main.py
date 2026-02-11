import os
import sys
import yaml
from datetime import datetime

# Add project root to Python path
sys.path.append(os.path.dirname(os.path.abspath(__file__)))

# Import our modules
from soccer_shooting.video_processor import extract_frames
from soccer_shooting.pose_extractor import PoseExtractor
from soccer_shooting.kick_detector import detect_kick_moment
from soccer_shooting.plant_foot_analyzer import analyze_plant_foot
from soccer_shooting.feedback_generator import generate_feedback
from utils.storage import save_analysis

def load_config():
    """Load configuration file"""
    config_path = os.path.join(os.path.dirname(__file__), 'config.yaml')
    with open(config_path, 'r') as f:
        return yaml.safe_load(f)

def analyze_shooting(video_path, player_id, age):
    """
    Main pipeline: video → pose → kick detection → analysis → feedback
    """
    print(f"Starting analysis for player {player_id}, age {age}")
    
    # Load configuration
    config = load_config()
    sampling_rate = config.get("processing", {}).get("sampling_rate", 3)
    
    # Step 1: Extract frames
    print("Step 1: Extracting frames...")
    frames = extract_frames(video_path, sampling_rate)
    if not frames:
        return {"success": False, "error": "No frames extracted from video"}
    
    print(f"Extracted {len(frames)} frames")
    
    # Step 2: Extract pose keypoints
    print("Step 2: Extracting pose keypoints...")
    pose_extractor = PoseExtractor(
        min_detection_confidence=config.get("processing", {}).get("min_confidence", 0.5)
    )
    keypoints_list, annotated_frames = pose_extractor.extract_pose(frames)
    pose_extractor.close()
    
    # Check if we got any keypoints
    valid_keypoints = [k for k in keypoints_list if k["keypoints"]]
    if not valid_keypoints:
        return {"success": False, "error": "No pose detected in video"}
    
    print(f"Successfully extracted poses for {len(valid_keypoints)} frames")
    
    # Step 3: Detect kick moment
    print("Step 3: Detecting kick moment...")
    kick_frame_idx = detect_kick_moment(keypoints_list)
    print(f"Detected kick at frame {kick_frame_idx}")
    
    # Step 4: Analyze plant foot
    print("Step 4: Analyzing plant foot stability...")
    score, ratio, optimal_ratio = analyze_plant_foot(keypoints_list, kick_frame_idx, age)
    print(f"Plant foot score: {score}/100 (ratio: {ratio:.2f}, optimal: {optimal_ratio})")
    
    # Step 5: Generate feedback
    print("Step 5: Generating feedback...")
    
    # Load historical data for this player
    historical_scores = []
    data_file = os.path.join('data', 'player_data', f"{player_id}.json")
    if os.path.exists(data_file):
        import json
        with open(data_file, 'r') as f:
            player_data = json.load(f)
            historical_scores = [s["score"] for s in player_data.get("sessions", [])]
    
    feedback = generate_feedback(score, age, historical_scores)
    
    # Step 6: Prepare technical data
    technical_data = {
        "kick_frame": kick_frame_idx,
        "plant_distance_ratio": float(ratio),
        "optimal_ratio": float(optimal_ratio),
        "age_group": "u10" if age <= 10 else "u14" if age <= 14 else "u18",
        "frames_analyzed": len(keypoints_list),
        "valid_pose_frames": len(valid_keypoints)
    }
    
    # Add keypoint snapshot from kick moment
    if kick_frame_idx < len(keypoints_list) and keypoints_list[kick_frame_idx]["keypoints"]:
        kp = keypoints_list[kick_frame_idx]["keypoints"]
        technical_data["keypoints_snapshot"] = {
            "plant_ankle": kp["LEFT_ANKLE"][:2] if kp["LEFT_ANKLE"][1] > kp["RIGHT_ANKLE"][1] else kp["RIGHT_ANKLE"][:2],
            "support_hip": kp["LEFT_HIP"][:2] if kp["LEFT_ANKLE"][1] > kp["RIGHT_ANKLE"][1] else kp["RIGHT_HIP"][:2]
        }
    
    # Step 7: Save results
    print("Step 6: Saving results...")
    result = save_analysis(player_id, score, feedback, technical_data, video_path)
    
    # Create response
    response = {
        "success": True,
        "player_id": player_id,
        "session_id": result["session_id"],
        "score": score,
        "feedback": feedback,
        "technical_data": technical_data,
        "timestamp": datetime.now().isoformat()
    }
    
    print("Analysis complete!")
    return response

if __name__ == "__main__":
    # Example usage
    video_path = "data/raw_videos/sample_kick.mp4"
    player_id = "test_player_001"
    age = 12
    
    # Ensure video exists
    if not os.path.exists(video_path):
        print(f"Warning: Video file not found at {video_path}")
        print("Please place a sample video in data/raw_videos/")
        
        # Create sample JSON for testing
        sample_result = {
            "success": True,
            "player_id": player_id,
            "session_id": datetime.now().strftime("%Y%m%d_%H%M%S"),
            "score": 78.5,
            "feedback": {
                "primary_focus": "Plant Foot Placement",
                "suggestions": [
                    "Your plant foot is close to ideal",
                    "Aim for 6-8 inches from the ball for better balance"
                ],
                "progress": "First measurement - track improvements over time!"
            },
            "technical_data": {
                "kick_frame": 42,
                "plant_distance_ratio": 1.28,
                "optimal_ratio": 1.3,
                "age_group": "u14",
                "frames_analyzed": 100,
                "valid_pose_frames": 95
            },
            "timestamp": datetime.now().isoformat()
        }
        
        import json
        print("\nSample output structure:")
        print(json.dumps(sample_result, indent=2))
    else:
        result = analyze_shooting(video_path, player_id, age)
        import json
        print("\nAnalysis Results:")
        print(json.dumps(result, indent=2))