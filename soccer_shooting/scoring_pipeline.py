import os
import time
from typing import Dict, List, Optional, Tuple
import numpy as np

# Import project modules
from soccer_shooting.video_processor import extract_frames
from soccer_shooting.pose_extractor import PoseExtractor
from soccer_shooting.kick_detector import detect_kick_moment
from soccer_shooting.scoring import ShootingScorer
from soccer_shooting.feedback_generator import generate_feedback
from soccer_shooting.plant_foot_analyzer import analyze_plant_foot
from utils.storage import save_analysis

# Import video utilities safely
try:
    from utils.video_utils import create_annotated_video
except ImportError:
    # Fallback if video_utils doesn't exist
    def create_annotated_video(*args, **kwargs):
        print("Warning: create_annotated_video not available")
        return False

class ShootingScoringPipeline:
    """
    End-to-end pipeline for analyzing soccer shooting technique from video.
    Processes: Video → Pose → Kick Detection → Scoring → Feedback → Storage
    FIXED: Type errors and robust handling of edge cases.
    """
    
    def __init__(self, config: Optional[Dict] = None):
        """
        Initialize pipeline with configuration.
        
        Args:
            config: Pipeline configuration including processing parameters
        """
        self.config = config or {}
        
        # Processing parameters with defaults
        self.sampling_rate = self.config.get("processing", {}).get("sampling_rate", 3)
        self.min_confidence = self.config.get("processing", {}).get("min_confidence", 0.5)
        self.max_video_duration = self.config.get("processing", {}).get("max_duration", 10)  # seconds
        
        # Initialize components
        self.scorer = ShootingScorer(self.config.get("scoring", {}))
        
    def process_video(self, video_path: str, player_id: str, age: int, 
                     save_annotated_video: bool = False) -> Dict:
        """
        Complete pipeline for processing a shooting video.
        
        Args:
            video_path: Path to input video file
            player_id: Unique player identifier
            age: Player age for age-specific analysis
            save_annotated_video: Whether to save annotated video output
            
        Returns:
            Dict with complete analysis results
        """
        start_time = time.time()
        results = {
            "success": False,
            "player_id": player_id,
            "age": age,
            "timestamp": time.strftime("%Y-%m-%d %H:%M:%S"),
            "processing_steps": {},
            "errors": []
        }
        
        try:
            # Step 1: Video Processing
            step_start = time.time()
            results["processing_steps"]["video_processing"] = {"status": "started"}
            
            frames = extract_frames(video_path, self.sampling_rate)
            if not frames:
                results["errors"].append("No frames extracted from video")
                return results
            
            video_info = {
                "total_frames": len(frames),
                "sampling_rate": self.sampling_rate,
                "original_path": video_path
            }
            results["video_info"] = video_info
            results["processing_steps"]["video_processing"]["status"] = "completed"
            results["processing_steps"]["video_processing"]["duration"] = time.time() - step_start
            
            # Step 2: Pose Extraction
            step_start = time.time()
            results["processing_steps"]["pose_extraction"] = {"status": "started"}
            
            pose_extractor = PoseExtractor(min_detection_confidence=self.min_confidence)
            keypoints_list, annotated_frames = pose_extractor.extract_pose(frames)
            pose_extractor.close()
            
            # Check pose detection quality
            valid_keypoints = [k for k in keypoints_list if k.get("keypoints")]
            if not valid_keypoints:
                results["errors"].append("No valid pose detected in video")
                return results
            
            pose_quality = len(valid_keypoints) / len(keypoints_list) if keypoints_list else 0
            if pose_quality < 0.5:
                results["warnings"] = [f"Low pose detection quality: {pose_quality:.1%}"]
            
            results["pose_info"] = {
                "total_frames_analyzed": len(keypoints_list),
                "valid_pose_frames": len(valid_keypoints),
                "pose_quality_ratio": float(pose_quality),
                "keypoints_available": bool(valid_keypoints)
            }
            results["processing_steps"]["pose_extraction"]["status"] = "completed"
            results["processing_steps"]["pose_extraction"]["duration"] = time.time() - step_start
            
            # Step 3: Kick Detection
            step_start = time.time()
            results["processing_steps"]["kick_detection"] = {"status": "started"}
            
            kick_data = detect_kick_moment(keypoints_list)
            
            if not kick_data.get("is_valid_kick", False):
                results["errors"].append(f"Invalid kick detection: {kick_data.get('error', 'Unknown error')}")
                # Use fallback kick frame
                kick_frame_idx = kick_data.get("kick_frame_idx", len(keypoints_list) // 2)
            else:
                kick_frame_idx = kick_data.get("kick_frame_idx", 0)
            
            results["kick_info"] = {
                "kick_frame": int(kick_frame_idx),
                "is_valid_kick": bool(kick_data.get("is_valid_kick", False)),
                "peak_velocity": float(kick_data.get("peak_velocity", 0)),
                "plant_foot_angle": float(kick_data.get("plant_foot_angle", 0)) if kick_data.get("plant_foot_angle") is not None else None,
                "plant_foot_side": str(kick_data.get("plant_foot_side", "UNKNOWN")),
                "kicking_foot_side": str(kick_data.get("kicking_foot_side", "UNKNOWN"))
            }
            results["processing_steps"]["kick_detection"]["status"] = "completed"
            results["processing_steps"]["kick_detection"]["duration"] = time.time() - step_start
            
            # Step 4: Motion Phase Analysis
            step_start = time.time()
            results["processing_steps"]["motion_analysis"] = {"status": "started"}
            
            motion_phases = pose_extractor.extract_motion_phases(keypoints_list, kick_frame_idx)
            results["motion_phases"] = motion_phases
            results["processing_steps"]["motion_analysis"]["status"] = "completed"
            results["processing_steps"]["motion_analysis"]["duration"] = time.time() - step_start
            
            # Step 5: Technical Scoring
            step_start = time.time()
            results["processing_steps"]["technical_scoring"] = {"status": "started"}
            
            scoring_result = self.scorer.calculate_shooting_score(
                kick_data, keypoints_list, motion_phases, age
            )
            
            if not scoring_result.get("is_valid", False):
                results["errors"].append(f"Scoring failed: {scoring_result.get('error', 'Unknown error')}")
                # Generate fallback score
                fallback_score, ratio, optimal_ratio = analyze_plant_foot(
                    keypoints_list, kick_frame_idx, age
                )
                scoring_result = {
                    "overall_score": float(fallback_score),
                    "component_scores": {"plant_foot_stability": float(fallback_score)},
                    "technical_metrics": {"plant_foot_stability": float(fallback_score)},
                    "is_valid": True,
                    "score_explanation": "Fallback score based on plant foot analysis only"
                }
            
            results["scoring_results"] = scoring_result
            results["processing_steps"]["technical_scoring"]["status"] = "completed"
            results["processing_steps"]["technical_scoring"]["duration"] = time.time() - step_start
            
            # Step 6: Feedback Generation
            step_start = time.time()
            results["processing_steps"]["feedback_generation"] = {"status": "started"}
            
            # Get historical data for this player
            historical_scores = self._get_historical_scores(player_id)
            
            feedback = generate_feedback(
                scoring_result["overall_score"],
                age,
                historical_scores,
                component_scores=scoring_result.get("component_scores", {})
            )
            
            results["feedback"] = feedback
            results["processing_steps"]["feedback_generation"]["status"] = "completed"
            results["processing_steps"]["feedback_generation"]["duration"] = time.time() - step_start
            
            # Step 7: Create Annotated Video (Optional)
            if save_annotated_video:
                step_start = time.time()
                results["processing_steps"]["video_annotation"] = {"status": "started"}
                
                annotated_video_path = self._create_annotated_video_output(
                    video_path, annotated_frames, player_id, results
                )
                
                if annotated_video_path:
                    results["annotated_video_path"] = str(annotated_video_path)
                
                results["processing_steps"]["video_annotation"]["status"] = "completed"
                results["processing_steps"]["video_annotation"]["duration"] = time.time() - step_start
            
            # Step 8: Save Results
            step_start = time.time()
            results["processing_steps"]["result_saving"] = {"status": "started"}
            
            # Prepare technical data with type safety
            technical_data = {
                "kick_frame": int(kick_frame_idx),
                "plant_foot_angle": float(kick_data.get("plant_foot_angle", 0)) if kick_data.get("plant_foot_angle") is not None else None,
                "plant_foot_side": str(kick_data.get("plant_foot_side", "UNKNOWN")),
                "kicking_foot_side": str(kick_data.get("kicking_foot_side", "UNKNOWN")),
                "peak_velocity": float(kick_data.get("peak_velocity", 0)),
                "motion_phases": motion_phases if isinstance(motion_phases, dict) else {},
                "pose_quality": float(pose_quality),
                "age_group": str(self.scorer.get_age_group(age)),
                "scoring_components": scoring_result.get("component_scores", {}),
                "technical_metrics": scoring_result.get("technical_metrics", {}),
                "processing_time": 0.0  # Will be updated below
            }
            
            # Save to storage
            storage_result = save_analysis(
                player_id,
                float(scoring_result["overall_score"]),
                feedback,
                technical_data,
                video_path
            )
            
            results["session_id"] = str(storage_result.get("session_id", ""))
            results["storage_path"] = str(storage_result.get("file_path", ""))
            results["processing_steps"]["result_saving"]["status"] = "completed"
            results["processing_steps"]["result_saving"]["duration"] = time.time() - step_start
            
            # Calculate total processing time
            total_time = time.time() - start_time
            results["total_processing_time"] = float(total_time)
            results["processing_efficiency"] = {
                "frames_per_second": float(len(frames) / total_time) if total_time > 0 else 0.0,
                "real_time_factor": float(total_time / (len(frames) / 30)) if len(frames) > 0 else 0.0
            }
            
            # Final success status
            results["success"] = True
            results["score"] = float(scoring_result["overall_score"])
            
            # Add performance summary
            results["performance_summary"] = self._generate_performance_summary(results)
            
        except Exception as e:
            error_msg = f"Pipeline error: {str(e)}"
            results["errors"].append(error_msg)
            import traceback
            results["error_traceback"] = traceback.format_exc()
        
        return results
    
    def _get_historical_scores(self, player_id: str) -> List[float]:
        """Retrieve historical scores for a player."""
        try:
            import json
            import os
            
            data_dir = os.path.join('data', 'player_data')
            player_file = os.path.join(data_dir, f"{player_id}.json")
            
            if os.path.exists(player_file):
                with open(player_file, 'r') as f:
                    player_data = json.load(f)
                
                scores = []
                for session in player_data.get("sessions", []):
                    score = session.get("score", 0)
                    if isinstance(score, dict):
                        score = score.get("overall", 0)
                    scores.append(float(score))
                return scores
        except Exception:
            pass  # Silent fail - historical data is optional
        
        return []
    
    def _create_annotated_video_output(self, original_video_path: str, 
                                     annotated_frames: List, player_id: str,
                                     results: Dict) -> Optional[str]:
        """Create annotated video with scoring overlay."""
        try:
            # Create output directory
            output_dir = os.path.join('data', 'annotated_videos', player_id)
            os.makedirs(output_dir, exist_ok=True)
            
            # Generate output filename
            timestamp = time.strftime("%Y%m%d_%H%M%S")
            output_filename = f"shooting_analysis_{timestamp}.mp4"
            output_path = os.path.join(output_dir, output_filename)
            
            # Get score and component scores
            score = float(results.get("score", 0))
            component_scores = results.get("scoring_results", {}).get("component_scores", {})
            kick_frame_idx = results.get("kick_info", {}).get("kick_frame", -1)
            
            # Create annotated video
            success = create_annotated_video(
                annotated_frames,  # Use annotated frames directly
                annotated_frames,  # Same for both params in our simple implementation
                output_path,
                score,
                component_scores=component_scores,
                kick_frame_idx=kick_frame_idx,
                fps=10
            )
            
            if success:
                return output_path
            
        except Exception as e:
            print(f"Warning: Could not create annotated video: {e}")
        
        return None
    
    def _generate_performance_summary(self, results: Dict) -> Dict:
        """Generate performance summary for the analysis."""
        steps = results.get("processing_steps", {})
        
        summary = {
            "total_time": float(results.get("total_processing_time", 0)),
            "step_times": {},
            "pose_quality": float(results.get("pose_info", {}).get("pose_quality_ratio", 0)),
            "kick_validity": bool(results.get("kick_info", {}).get("is_valid_kick", False)),
            "score_reliability": "high" if results.get("success", False) else "low"
        }
        
        # Extract step durations with type checking
        for step_name, step_info in steps.items():
            if isinstance(step_info, dict) and "duration" in step_info:
                duration = step_info["duration"]
                if isinstance(duration, (int, float)):
                    summary["step_times"][step_name] = float(duration)
        
        # Determine reliability
        pose_quality = summary["pose_quality"]
        kick_validity = summary["kick_validity"]
        
        if pose_quality > 0.8 and kick_validity:
            summary["score_reliability"] = "very_high"
        elif pose_quality > 0.6 and kick_validity:
            summary["score_reliability"] = "high"
        elif pose_quality > 0.4:
            summary["score_reliability"] = "medium"
        else:
            summary["score_reliability"] = "low"
        
        return summary
    
    def quick_analyze(self, video_path: str, player_id: str, age: int) -> Dict:
        """
        Quick analysis with minimal processing - faster but less detailed.
        
        Returns:
            Dict with basic score and feedback only
        """
        # Use higher sampling rate for speed
        original_sampling_rate = self.sampling_rate
        self.sampling_rate = 5  # Process every 5th frame
        
        try:
            # Run minimal pipeline
            frames = extract_frames(video_path, self.sampling_rate)
            if not frames:
                return {"success": False, "error": "No frames extracted"}
            
            pose_extractor = PoseExtractor(min_detection_confidence=0.4)
            keypoints_list, _ = pose_extractor.extract_pose(frames)
            pose_extractor.close()
            
            # Simple kick detection
            kick_data = detect_kick_moment(keypoints_list)
            if not kick_data.get("is_valid_kick", False):
                return {"success": False, "error": "No valid kick detected"}
            
            # Simple scoring based on plant foot only
            score, ratio, optimal_ratio = analyze_plant_foot(
                keypoints_list, kick_data["kick_frame_idx"], age
            )
            
            # Basic feedback
            historical_scores = self._get_historical_scores(player_id)
            feedback = generate_feedback(float(score), age, historical_scores)
            
            return {
                "success": True,
                "score": float(score),
                "feedback": feedback,
                "quick_analysis": True
            }
            
        finally:
            # Restore original sampling rate
            self.sampling_rate = original_sampling_rate
    
    def batch_process(self, video_paths: List[str], player_ids: List[str], 
                     ages: List[int]) -> Dict:
        """
        Process multiple videos in sequence.
        
        Returns:
            Dict with batch results and summary
        """
        if len(video_paths) != len(player_ids) or len(video_paths) != len(ages):
            raise ValueError("All input lists must have the same length")
        
        results = []
        for video_path, player_id, age in zip(video_paths, player_ids, ages):
            try:
                result = self.process_video(video_path, player_id, age)
                results.append(result)
            except Exception as e:
                results.append({
                    "success": False,
                    "player_id": player_id,
                    "error": str(e),
                    "video_path": video_path
                })
        
        # Generate batch summary with type-safe calculations
        successful = [r for r in results if r.get("success", False)]
        scores = []
        for r in successful:
            score = r.get("score", 0)
            if isinstance(score, (int, float)):
                scores.append(float(score))
        
        # Calculate processing times safely
        total_time = 0.0
        for r in results:
            time_val = r.get("total_processing_time", 0)
            if isinstance(time_val, (int, float)):
                total_time += float(time_val)
        
        batch_summary = {
            "total_videos": len(video_paths),
            "successful_analyses": len(successful),
            "success_rate": len(successful) / len(video_paths) if video_paths else 0.0,
            "average_score": sum(scores) / len(scores) if scores else 0.0,
            "min_score": min(scores) if scores else 0.0,
            "max_score": max(scores) if scores else 0.0,
            "total_processing_time": total_time
        }
        
        return {
            "individual_results": results,
            "batch_summary": batch_summary
        }