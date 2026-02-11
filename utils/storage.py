import json
import os
from datetime import datetime

def save_analysis(player_id, score, feedback, technical_data, video_path=None):
    """
    Save analysis results to JSON file
    """
    # Create data directory if it doesn't exist
    data_dir = os.path.join(os.path.dirname(__file__), '..', 'data', 'player_data')
    os.makedirs(data_dir, exist_ok=True)
    
    # Load existing data or create new
    player_file = os.path.join(data_dir, f"{player_id}.json")
    if os.path.exists(player_file):
        with open(player_file, 'r') as f:
            player_data = json.load(f)
    else:
        player_data = {
            "player_id": player_id,
            "sessions": []
        }
    
    # Create new session entry
    session_data = {
        "session_id": datetime.now().strftime("%Y%m%d_%H%M%S"),
        "timestamp": datetime.now().isoformat(),
        "skill": "shooting",
        "metric": "plant_foot_stability",
        "score": score,
        "feedback": feedback,
        "technical_data": technical_data
    }
    
    if video_path:
        session_data["video_path"] = video_path
    
    # Add to sessions
    player_data["sessions"].append(session_data)
    
    # Calculate progress metrics
    if len(player_data["sessions"]) > 1:
        scores = [s["score"] for s in player_data["sessions"]]
        player_data["average_score"] = sum(scores) / len(scores)
        player_data["best_score"] = max(scores)
        player_data["trend"] = "improving" if scores[-1] > scores[0] else "stable"
    
    # Save back to file
    with open(player_file, 'w') as f:
        json.dump(player_data, f, indent=2)
    
    return session_data