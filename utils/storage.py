import json
import os
import csv
from datetime import datetime
from typing import Dict, List, Optional, Any
import statistics

def save_analysis(player_id: str, score: float, feedback: Dict, 
                  technical_data: Dict, video_path: Optional[str] = None,
                  session_metadata: Optional[Dict] = None) -> Dict:
    """
    Save analysis results to JSON file with enhanced data structure.
    
    Args:
        player_id: Unique player identifier
        score: Overall shooting score (0-100)
        feedback: Feedback dictionary from feedback generator
        technical_data: Technical metrics and component scores
        video_path: Optional path to original video
        session_metadata: Optional additional session metadata
        
    Returns:
        Dict with session info and file path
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
            "created": datetime.now().isoformat(),
            "sessions": [],
            "metadata": {
                "first_session": None,
                "last_session": None,
                "total_sessions": 0,
                "skill": "soccer_shooting",
                "data_version": "2.0"
            }
        }
    
    # Create new session entry with enhanced structure
    session_id = datetime.now().strftime("%Y%m%d_%H%M%S")
    
    session_data = {
        "session_id": session_id,
        "timestamp": datetime.now().isoformat(),
        "skill": "shooting",
        "analysis_version": "1.0",
        
        # Scoring data
        "score": {
            "overall": float(score),
            "components": technical_data.get("scoring_components", {}),
            "technical_metrics": technical_data.get("technical_metrics", {}),
            "weights_used": technical_data.get("scoring_weights", {}),
            "age_group": technical_data.get("age_group", "unknown")
        },
        
        # Technical data
        "technical_analysis": {
            "kick_frame": technical_data.get("kick_frame"),
            "plant_foot_angle": technical_data.get("plant_foot_angle"),
            "plant_foot_side": technical_data.get("plant_foot_side"),
            "kicking_foot_side": technical_data.get("kicking_foot_side"),
            "peak_velocity": technical_data.get("peak_velocity"),
            "motion_phases": technical_data.get("motion_phases", {}),
            "pose_quality": technical_data.get("pose_quality"),
            "processing_info": technical_data.get("processing_info", {})
        },
        
        # Feedback
        "feedback": feedback,
        
        # Metadata
        "metadata": {
            "video_processed": video_path is not None,
            "analysis_duration": technical_data.get("processing_time"),
            "pose_frames_analyzed": technical_data.get("frames_analyzed"),
            "valid_pose_frames": technical_data.get("valid_pose_frames")
        }
    }
    
    # Add video path if provided
    if video_path:
        session_data["video_info"] = {
            "path": video_path,
            "filename": os.path.basename(video_path),
            "processed_date": datetime.now().isoformat()
        }
    
    # Add session metadata if provided
    if session_metadata:
        session_data["session_metadata"] = session_metadata
    
    # Add to sessions
    player_data["sessions"].append(session_data)
    
    # Update player metadata
    player_data["metadata"]["last_session"] = datetime.now().isoformat()
    if player_data["metadata"]["first_session"] is None:
        player_data["metadata"]["first_session"] = datetime.now().isoformat()
    player_data["metadata"]["total_sessions"] = len(player_data["sessions"])
    
    # Calculate progress metrics
    player_data["progress_metrics"] = calculate_progress_metrics(player_data["sessions"])
    
    # Save back to file
    with open(player_file, 'w') as f:
        json.dump(player_data, f, indent=2, default=str)
    
    return {
        "session_id": session_id,
        "player_id": player_id,
        "file_path": player_file,
        "score": score,
        "timestamp": datetime.now().isoformat(),
        "session_count": len(player_data["sessions"])
    }

def load_player_history(player_id: str, limit: Optional[int] = None) -> Dict:
    """
    Load player's historical data with optional limit on sessions.
    
    Args:
        player_id: Player identifier
        limit: Maximum number of recent sessions to return
        
    Returns:
        Dict with player data and filtered sessions
    """
    data_dir = os.path.join(os.path.dirname(__file__), '..', 'data', 'player_data')
    player_file = os.path.join(data_dir, f"{player_id}.json")
    
    if not os.path.exists(player_file):
        return {
            "player_id": player_id,
            "exists": False,
            "sessions": [],
            "progress_metrics": {}
        }
    
    with open(player_file, 'r') as f:
        player_data = json.load(f)
    
    # Filter sessions if limit is specified
    sessions = player_data.get("sessions", [])
    if limit and limit > 0:
        sessions = sessions[-limit:]  # Get most recent sessions
    
    return {
        "player_id": player_id,
        "exists": True,
        "sessions": sessions,
        "progress_metrics": player_data.get("progress_metrics", {}),
        "metadata": player_data.get("metadata", {}),
        "total_sessions": len(player_data.get("sessions", []))
    }

def calculate_progress_metrics(sessions: List[Dict]) -> Dict:
    """
    Calculate progress metrics from session history.
    
    Args:
        sessions: List of session dictionaries
        
    Returns:
        Progress metrics dictionary
    """
    if not sessions:
        return {
            "average_score": 0,
            "best_score": 0,
            "trend": "insufficient_data",
            "consistency": 0,
            "improvement_rate": 0
        }
    
    # Extract scores
    scores = []
    for session in sessions:
        score_data = session.get("score", {})
        if isinstance(score_data, dict):
            score = score_data.get("overall", 0)
        else:
            # Backward compatibility
            score = float(score_data) if score_data else 0
        scores.append(score)
    
    # Calculate basic metrics
    avg_score = statistics.mean(scores) if scores else 0
    best_score = max(scores) if scores else 0
    
    # Calculate consistency (lower std dev = more consistent)
    if len(scores) > 1:
        consistency = max(0, 100 - (statistics.stdev(scores) * 10))
    else:
        consistency = 0
    
    # Calculate trend
    if len(scores) >= 3:
        recent_avg = statistics.mean(scores[-3:])
        older_avg = statistics.mean(scores[:-3]) if len(scores) > 3 else scores[0]
        
        if recent_avg > older_avg + 5:
            trend = "improving"
            improvement_rate = (recent_avg - older_avg) / max(1, len(scores) - 3)
        elif recent_avg < older_avg - 5:
            trend = "declining"
            improvement_rate = (recent_avg - older_avg) / max(1, len(scores) - 3)
        else:
            trend = "stable"
            improvement_rate = 0
    elif len(scores) == 2:
        trend = "improving" if scores[1] > scores[0] else "stable" if scores[1] == scores[0] else "declining"
        improvement_rate = scores[1] - scores[0]
    else:
        trend = "insufficient_data"
        improvement_rate = 0
    
    # Calculate component trends if available
    component_trends = {}
    if len(sessions) >= 2:
        latest_session = sessions[-1]
        oldest_session = sessions[0]
        
        latest_components = latest_session.get("score", {}).get("components", {})
        oldest_components = oldest_session.get("score", {}).get("components", {})
        
        for component in latest_components:
            if component in oldest_components:
                latest_score = latest_components[component]
                oldest_score = oldest_components[component]
                if isinstance(latest_score, (int, float)) and isinstance(oldest_score, (int, float)):
                    change = latest_score - oldest_score
                    if change > 5:
                        component_trends[component] = "improving"
                    elif change < -5:
                        component_trends[component] = "declining"
                    else:
                        component_trends[component] = "stable"
    
    return {
        "average_score": round(avg_score, 1),
        "best_score": round(best_score, 1),
        "trend": trend,
        "consistency": round(consistency, 1),
        "improvement_rate": round(improvement_rate, 2),
        "total_sessions": len(sessions),
        "score_range": {
            "min": round(min(scores), 1) if scores else 0,
            "max": round(max(scores), 1) if scores else 0
        },
        "component_trends": component_trends,
        "last_updated": datetime.now().isoformat()
    }

def export_results(player_id: str, format: str = "json", 
                   include_video_info: bool = False) -> str:
    """
    Export player results in specified format.
    
    Args:
        player_id: Player identifier
        format: Export format ("json", "csv", "summary")
        include_video_info: Whether to include video file paths
        
    Returns:
        Path to exported file
    """
    data_dir = os.path.join(os.path.dirname(__file__), '..', 'data', 'player_data')
    export_dir = os.path.join(os.path.dirname(__file__), '..', 'data', 'exports')
    os.makedirs(export_dir, exist_ok=True)
    
    player_file = os.path.join(data_dir, f"{player_id}.json")
    
    if not os.path.exists(player_file):
        raise FileNotFoundError(f"No data found for player {player_id}")
    
    with open(player_file, 'r') as f:
        player_data = json.load(f)
    
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    
    if format.lower() == "json":
        export_file = os.path.join(export_dir, f"{player_id}_export_{timestamp}.json")
        
        # Filter out video paths if not requested
        if not include_video_info:
            filtered_data = player_data.copy()
            for session in filtered_data.get("sessions", []):
                session.pop("video_info", None)
            export_data = filtered_data
        else:
            export_data = player_data
        
        with open(export_file, 'w') as f:
            json.dump(export_data, f, indent=2, default=str)
    
    elif format.lower() == "csv":
        export_file = os.path.join(export_dir, f"{player_id}_export_{timestamp}.csv")
        
        sessions = player_data.get("sessions", [])
        
        if not sessions:
            raise ValueError(f"No sessions found for player {player_id}")
        
        # Define CSV fields
        fieldnames = [
            "session_id", "timestamp", "overall_score",
            "plant_foot_angle_score", "plant_foot_stability_score",
            "knee_extension_score", "body_lean_score",
            "arm_coordination_score", "follow_through_score",
            "plant_foot_angle", "peak_velocity", "pose_quality"
        ]
        
        rows = []
        for session in sessions:
            row = {
                "session_id": session.get("session_id", ""),
                "timestamp": session.get("timestamp", ""),
                "overall_score": session.get("score", {}).get("overall", 0)
            }
            
            # Add component scores
            components = session.get("score", {}).get("components", {})
            for component in ["plant_foot_angle", "plant_foot_stability", 
                            "knee_extension", "body_lean", 
                            "arm_coordination", "follow_through"]:
                row[f"{component}_score"] = components.get(component, 0)
            
            # Add technical metrics
            tech_data = session.get("technical_analysis", {})
            row["plant_foot_angle"] = tech_data.get("plant_foot_angle", "")
            row["peak_velocity"] = tech_data.get("peak_velocity", "")
            row["pose_quality"] = tech_data.get("pose_quality", "")
            
            rows.append(row)
        
        with open(export_file, 'w', newline='') as f:
            writer = csv.DictWriter(f, fieldnames=fieldnames)
            writer.writeheader()
            writer.writerows(rows)
    
    elif format.lower() == "summary":
        export_file = os.path.join(export_dir, f"{player_id}_summary_{timestamp}.txt")
        
        sessions = player_data.get("sessions", [])
        progress = player_data.get("progress_metrics", {})
        
        with open(export_file, 'w') as f:
            f.write(f"Player: {player_id}\n")
            f.write(f"Generated: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}\n")
            f.write("=" * 50 + "\n\n")
            
            f.write("PROGRESS SUMMARY\n")
            f.write("-" * 30 + "\n")
            f.write(f"Total Sessions: {progress.get('total_sessions', 0)}\n")
            f.write(f"Average Score: {progress.get('average_score', 0):.1f}\n")
            f.write(f"Best Score: {progress.get('best_score', 0):.1f}\n")
            f.write(f"Trend: {progress.get('trend', 'unknown')}\n")
            f.write(f"Consistency: {progress.get('consistency', 0):.1f}%\n")
            f.write(f"Improvement Rate: {progress.get('improvement_rate', 0):.2f} per session\n\n")
            
            f.write("RECENT SESSIONS\n")
            f.write("-" * 30 + "\n")
            
            for session in sessions[-5:]:  # Last 5 sessions
                f.write(f"\nSession: {session.get('session_id', '')}\n")
                f.write(f"Date: {session.get('timestamp', '')[:10]}\n")
                f.write(f"Score: {session.get('score', {}).get('overall', 0):.1f}\n")
                
                feedback = session.get("feedback", {})
                if isinstance(feedback, dict):
                    primary = feedback.get("primary_focus", "")
                    if primary:
                        f.write(f"Focus: {primary}\n")
    
    else:
        raise ValueError(f"Unsupported export format: {format}")
    
    return export_file

def get_player_list() -> List[str]:
    """
    Get list of all players with data.
    
    Returns:
        List of player IDs
    """
    data_dir = os.path.join(os.path.dirname(__file__), '..', 'data', 'player_data')
    
    if not os.path.exists(data_dir):
        return []
    
    players = []
    for filename in os.listdir(data_dir):
        if filename.endswith('.json'):
            player_id = filename[:-5]  # Remove .json extension
            players.append(player_id)
    
    return sorted(players)

def cleanup_old_sessions(player_id: str, max_sessions: int = 100) -> int:
    """
    Remove old sessions to keep data manageable.
    
    Args:
        player_id: Player identifier
        max_sessions: Maximum number of sessions to keep
        
    Returns:
        Number of sessions removed
    """
    data_dir = os.path.join(os.path.dirname(__file__), '..', 'data', 'player_data')
    player_file = os.path.join(data_dir, f"{player_id}.json")
    
    if not os.path.exists(player_file):
        return 0
    
    with open(player_file, 'r') as f:
        player_data = json.load(f)
    
    sessions = player_data.get("sessions", [])
    
    if len(sessions) <= max_sessions:
        return 0
    
    # Keep only the most recent sessions
    sessions_to_keep = sessions[-max_sessions:]
    sessions_removed = len(sessions) - len(sessions_to_keep)
    
    player_data["sessions"] = sessions_to_keep
    player_data["metadata"]["total_sessions"] = len(sessions_to_keep)
    
    # Recalculate progress metrics
    player_data["progress_metrics"] = calculate_progress_metrics(sessions_to_keep)
    
    with open(player_file, 'w') as f:
        json.dump(player_data, f, indent=2, default=str)
    
    return sessions_removed