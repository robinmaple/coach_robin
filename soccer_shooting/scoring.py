import numpy as np
import math
import statistics
from typing import Dict, List, Optional, Tuple

class ShootingScorer:
    """
    Rule-based scoring system for soccer shooting technique.
    Produces a 0-100 score based on key technical metrics.
    FIXED: Negative scores, boundary issues, and missing data handling.
    """
    
    def __init__(self, config: Optional[Dict] = None):
        """
        Initialize scorer with configuration.
        
        Args:
            config: Scoring configuration dictionary with weights and thresholds
        """
        # Default scoring weights (sum to 1.0)
        self.default_weights = {
            "plant_foot_angle": 0.25,      # Plant foot verticality at impact
            "plant_foot_stability": 0.20,   # Plant foot placement consistency
            "knee_extension": 0.20,        # Kicking leg extension at impact
            "body_lean": 0.15,             # Forward body lean
            "arm_coordination": 0.10,      # Arm position for balance
            "follow_through": 0.10         # Post-impact motion
        }
        
        # Load configuration or use defaults
        self.config = config or {}
        self.weights = self.config.get("scoring_weights", self.default_weights)
        
        # Validate weights sum to ~1.0
        weight_sum = sum(self.weights.values())
        if abs(weight_sum - 1.0) > 0.01:
            # Normalize weights
            self.weights = {k: v/weight_sum for k, v in self.weights.items()}
        
        # Technical thresholds (optimal ranges)
        self.thresholds = {
            "plant_foot_angle": {
                "optimal_min": 10,    # degrees from vertical (ideal: 10-20)
                "optimal_max": 20,
                "min": 0,
                "max": 45
            },
            "plant_foot_stability": {
                "optimal": 1.3,       # Distance ratio (plant foot to ball)
                "tolerance": 0.2
            },
            "knee_extension": {
                "optimal_min": 150,   # degrees (straight = 180)
                "optimal_max": 170,
                "min": 90,
                "max": 180
            },
            "body_lean": {
                "optimal_min": 15,    # degrees from vertical
                "optimal_max": 30,
                "min": 0,
                "max": 60
            },
            "arm_extension": {
                "optimal": 0.8,       # ratio to shoulder width
                "tolerance": 0.3
            },
            "follow_through": {
                "optimal_min": 0.5,   # velocity ratio (post/pre impact)
                "optimal_max": 0.8
            }
        }
        
        # Update thresholds from config if provided
        if "thresholds" in self.config:
            for key, value in self.config["thresholds"].items():
                if key in self.thresholds:
                    self.thresholds[key].update(value)
    
    def calculate_shooting_score(
        self, 
        kick_data: Dict,
        keypoints_list: List[Dict],
        motion_phases: Dict,
        age: int
    ) -> Dict:
        """
        Calculate comprehensive shooting score with component breakdown.
        
        Args:
            kick_data: Output from detect_kick_moment()
            keypoints_list: Full keypoints data
            motion_phases: Phase analysis from extract_motion_phases()
            age: Player age for age-specific adjustments
            
        Returns:
            Dict with overall score and component scores
        """
        # Validate inputs
        validation_result = self.validate_scoring_inputs(kick_data, keypoints_list, motion_phases)
        if not validation_result["valid"]:
            return {
                "overall_score": 0,
                "component_scores": {},
                "technical_metrics": {},
                "is_valid": False,
                "error": validation_result["error"]
            }
        
        # Adjust thresholds based on age
        age_adjusted_thresholds = self.adjust_thresholds_for_age(age)
        
        # Calculate individual metric scores
        component_scores = {}
        technical_metrics = {}
        
        # 1. Plant Foot Angle Score
        plant_foot_angle = kick_data.get("plant_foot_angle")
        if plant_foot_angle is not None:
            component_scores["plant_foot_angle"] = self.score_plant_foot_angle(
                plant_foot_angle, age_adjusted_thresholds
            )
            technical_metrics["plant_foot_angle"] = plant_foot_angle
        
        # 2. Plant Foot Stability Score
        plant_stability_score = self.score_plant_foot_stability(
            keypoints_list, kick_data["kick_frame_idx"], motion_phases
        )
        component_scores["plant_foot_stability"] = plant_stability_score
        technical_metrics["plant_foot_stability"] = plant_stability_score
        
        # 3. Knee Extension Score
        knee_extension_score = self.score_knee_extension(
            keypoints_list, kick_data, motion_phases
        )
        component_scores["knee_extension"] = knee_extension_score
        technical_metrics["knee_extension"] = knee_extension_score
        
        # 4. Body Lean Score
        body_lean_score = self.score_body_lean(
            keypoints_list, kick_data["kick_frame_idx"], motion_phases
        )
        component_scores["body_lean"] = body_lean_score
        technical_metrics["body_lean"] = body_lean_score
        
        # 5. Arm Coordination Score
        arm_coordination_score = self.score_arm_coordination(
            keypoints_list, kick_data["kick_frame_idx"]
        )
        component_scores["arm_coordination"] = arm_coordination_score
        technical_metrics["arm_coordination"] = arm_coordination_score
        
        # 6. Follow Through Score
        follow_through_score = self.score_follow_through(
            keypoints_list, kick_data, motion_phases
        )
        component_scores["follow_through"] = follow_through_score
        technical_metrics["follow_through"] = follow_through_score
        
        # Normalize all scores to ensure reasonable values
        component_scores = self.normalize_all_scores(component_scores)
        
        # Calculate weighted overall score
        overall_score = 0
        for component, score in component_scores.items():
            if component in self.weights:
                overall_score += score * self.weights[component]
        
        # Ensure score is within 0-100 range
        overall_score = max(0, min(100, overall_score))
        
        return {
            "overall_score": round(overall_score, 1),
            "component_scores": {k: round(v, 1) for k, v in component_scores.items()},
            "technical_metrics": technical_metrics,
            "weights_used": self.weights,
            "age_adjustments": self.get_age_group(age),
            "is_valid": True,
            "score_explanation": self.generate_score_explanation(
                overall_score, component_scores
            )
        }
    
    def score_plant_foot_angle(self, angle: float, thresholds: Dict) -> float:
        """
        Score plant foot angle (0-100).
        Optimal: 10-20 degrees from vertical.
        FIXED: Better bounds and handling of edge cases.
        """
        if angle is None:
            return 50.0
        
        optimal_min = thresholds["plant_foot_angle"]["optimal_min"]
        optimal_max = thresholds["plant_foot_angle"]["optimal_max"]
        min_val = thresholds["plant_foot_angle"]["min"]
        max_val = thresholds["plant_foot_angle"]["max"]
        
        # Clamp angle to valid range
        angle = max(min_val, min(max_val, angle))
        
        if angle < optimal_min:
            # Too vertical - linear scaling
            if optimal_min > min_val:
                score = 100 * ((angle - min_val) / (optimal_min - min_val))
            else:
                score = 50.0
            return max(10.0, min(90.0, score))  # Bound between 10-90
        
        elif angle > optimal_max:
            # Too angled - gradual penalty
            if max_val > optimal_max:
                penalty = (angle - optimal_max) / (max_val - optimal_max)
                score = 100 * (1 - min(1.0, penalty))  # Cap penalty at 100%
            else:
                score = 50.0
            return max(10.0, min(90.0, score))
        else:
            # Within optimal range - perfect score
            return 100.0
    
    def score_plant_foot_stability(self, keypoints_list: List[Dict], 
                                 kick_frame_idx: int, motion_phases: Dict) -> float:
        """
        Score plant foot stability based on consistency during preparation phase.
        """
        preparation = motion_phases.get("preparation", {})
        if "start_frame" not in preparation or "end_frame" not in preparation:
            return 50.0
            
        prep_frames = range(preparation.get("start_frame", 0), 
                          preparation.get("end_frame", 0) + 1)
        
        plant_foot_positions = []
        plant_foot_angles = []
        
        for frame_idx in prep_frames:
            if (frame_idx < len(keypoints_list) and 
                keypoints_list[frame_idx]["keypoints"] and
                keypoints_list[frame_idx]["metrics"]):
                
                metrics = keypoints_list[frame_idx]["metrics"]
                if "plant_foot" in metrics:
                    plant_foot = metrics["plant_foot"]
                    
                    # Get plant ankle position
                    if plant_foot == "LEFT":
                        pos = keypoints_list[frame_idx]["keypoints"]["LEFT_ANKLE"][:2]
                        angle = metrics.get("left_knee_angle")
                    else:
                        pos = keypoints_list[frame_idx]["keypoints"]["RIGHT_ANKLE"][:2]
                        angle = metrics.get("right_knee_angle")
                    
                    plant_foot_positions.append(pos)
                    if angle:
                        plant_foot_angles.append(angle)
        
        if len(plant_foot_positions) < 2:
            return 50.0  # Default mid-score if insufficient data
        
        # Calculate position variance
        positions_array = np.array(plant_foot_positions)
        position_std = np.std(positions_array, axis=0).mean()
        
        # Calculate angle variance
        if plant_foot_angles:
            angle_std = np.std(plant_foot_angles)
        else:
            angle_std = 0
        
        # Convert to score (lower variance = higher score)
        position_score = max(0, 100 * (1 - position_std * 5))  # Adjusted scale factor
        angle_score = max(0, 100 * (1 - angle_std / 15))  # Adjusted scale factor
        
        return max(0, min(100, (position_score + angle_score) / 2))
    
    def score_knee_extension(self, keypoints_list: List[Dict], 
                           kick_data: Dict, motion_phases: Dict) -> float:
        """
        Score kicking leg knee extension at impact.
        FIXED: Better handling of missing data.
        """
        kick_frame_idx = kick_data["kick_frame_idx"]
        kicking_foot = kick_data.get("kicking_foot_side", "RIGHT")
        
        if (kick_frame_idx < len(keypoints_list) and 
            keypoints_list[kick_frame_idx]["keypoints"] and
            keypoints_list[kick_frame_idx]["metrics"]):
            
            metrics = keypoints_list[kick_frame_idx]["metrics"]
            if kicking_foot == "RIGHT":
                knee_angle = metrics.get("right_knee_angle")
            else:
                knee_angle = metrics.get("left_knee_angle")
            
            if knee_angle is not None:
                # Closer to 180° (straight) is better
                optimal_min = self.thresholds["knee_extension"]["optimal_min"]
                optimal_max = self.thresholds["knee_extension"]["optimal_max"]
                
                if knee_angle >= optimal_min:
                    # Within or above optimal range
                    normalized = min(1.0, (knee_angle - optimal_min) / max(1, optimal_max - optimal_min))
                    return min(100, 100 * normalized)
                else:
                    # Below optimal range - linear penalty
                    if optimal_min > 0:
                        score = 100 * (knee_angle / optimal_min)
                    else:
                        score = 50.0
                    return max(0, min(100, score))
        
        # Fallback: Check execution phase for average knee extension
        execution = motion_phases.get("execution", {})
        if "start_frame" in execution and "end_frame" in execution:
            exec_frames = range(execution["start_frame"], min(execution["end_frame"] + 1, len(keypoints_list)))
            
            knee_angles = []
            for frame_idx in exec_frames:
                if (frame_idx < len(keypoints_list) and 
                    keypoints_list[frame_idx]["metrics"]):
                    
                    metrics = keypoints_list[frame_idx]["metrics"]
                    if kicking_foot == "RIGHT":
                        angle = metrics.get("right_knee_angle")
                    else:
                        angle = metrics.get("left_knee_angle")
                    
                    if angle is not None:
                        knee_angles.append(angle)
            
            if knee_angles:
                avg_knee = statistics.mean(knee_angles)
                optimal_min = self.thresholds["knee_extension"]["optimal_min"]
                
                if avg_knee >= optimal_min:
                    return min(100, 100 * (avg_knee / optimal_min))
                elif optimal_min > 0:
                    return max(0, 100 * (avg_knee / optimal_min))
        
        return 50.0  # Default if no data
    
    def score_body_lean(self, keypoints_list: List[Dict], 
                       kick_frame_idx: int, motion_phases: Dict) -> float:
        """
        Score forward body lean (balance and power generation).
        FIXED: Better handling of missing data and edge cases.
        """
        # Try to get body lean from kick frame first
        if (kick_frame_idx < len(keypoints_list) and 
            keypoints_list[kick_frame_idx]["metrics"]):
            
            metrics = keypoints_list[kick_frame_idx]["metrics"]
            body_lean = metrics.get("body_lean_angle")
            
            if body_lean is not None:
                optimal_min = self.thresholds["body_lean"]["optimal_min"]
                optimal_max = self.thresholds["body_lean"]["optimal_max"]
                
                if optimal_min <= body_lean <= optimal_max:
                    return 100.0
                elif body_lean < optimal_min:
                    # Too upright - linear scaling
                    if optimal_min > 0:
                        score = 100 * (body_lean / optimal_min)
                    else:
                        score = 50.0
                    return max(20.0, min(100, score))  # Minimum 20 for some lean
                else:
                    # Too leaned over - gradual penalty
                    max_val = self.thresholds["body_lean"]["max"]
                    if max_val > optimal_max:
                        penalty = (body_lean - optimal_max) / (max_val - optimal_max)
                        score = 100 * (1 - min(1.0, penalty))
                        return max(20.0, min(100, score))
        
        # Fallback: Check preparation phase for average lean
        preparation = motion_phases.get("preparation", {})
        if "start_frame" in preparation and "end_frame" in preparation:
            prep_frames = range(preparation["start_frame"], 
                              min(preparation["end_frame"] + 1, len(keypoints_list)))
            
            lean_angles = []
            for frame_idx in prep_frames:
                if (frame_idx < len(keypoints_list) and 
                    keypoints_list[frame_idx]["metrics"]):
                    lean = keypoints_list[frame_idx]["metrics"].get("body_lean_angle")
                    if lean is not None:
                        lean_angles.append(lean)
            
            if lean_angles:
                avg_lean = statistics.mean(lean_angles)
                optimal_min = self.thresholds["body_lean"]["optimal_min"]
                
                if avg_lean >= optimal_min:
                    return min(100, 100 * (avg_lean / optimal_min))
                elif optimal_min > 0:
                    score = 100 * (avg_lean / optimal_min)
                    return max(20.0, min(100, score))
        
        return 30.0  # Conservative default (not 0)
    
    def score_arm_coordination(self, keypoints_list: List[Dict], 
                             kick_frame_idx: int) -> float:
        """
        Score arm position for balance and power.
        FIXED: Prevent negative scores and handle missing data better.
        """
        if (kick_frame_idx < len(keypoints_list) and 
            keypoints_list[kick_frame_idx]["metrics"]):
            
            metrics = keypoints_list[kick_frame_idx]["metrics"]
            left_arm = metrics.get("left_arm_extension_ratio")
            right_arm = metrics.get("right_arm_extension_ratio")
            
            if left_arm is not None and right_arm is not None:
                # Check for symmetrical arm extension
                symmetry_score = 100 * max(0, 1 - abs(left_arm - right_arm))
                
                # Check if arms are reasonably extended
                optimal = self.thresholds["arm_extension"]["optimal"]
                tolerance = self.thresholds["arm_extension"]["tolerance"]
                
                # Calculate extension scores with bounds
                left_arm_score = 100 * max(0, 1 - abs(left_arm - optimal) / tolerance)
                right_arm_score = 100 * max(0, 1 - abs(right_arm - optimal) / tolerance)
                
                # Combine scores (weighted average)
                extension_score = (left_arm_score + right_arm_score) / 2
                
                # Final score: 60% extension, 40% symmetry
                final_score = (extension_score * 0.6 + symmetry_score * 0.4)
                return max(0, min(100, final_score))
            
            elif left_arm is not None or right_arm is not None:
                # Only one arm data available
                arm_value = left_arm if left_arm is not None else right_arm
                optimal = self.thresholds["arm_extension"]["optimal"]
                tolerance = self.thresholds["arm_extension"]["tolerance"]
                
                score = 100 * max(0, 1 - abs(arm_value - optimal) / tolerance)
                return max(0, min(100, score * 0.8))  # 80% of full score for single arm
        
        return 50.0  # Default if no data
    
    def score_follow_through(self, keypoints_list: List[Dict], 
                           kick_data: Dict, motion_phases: Dict) -> float:
        """
        Score post-impact follow through motion.
        FIXED: Better handling of missing data and edge cases.
        """
        follow_through = motion_phases.get("follow_through", {})
        if "start_frame" not in follow_through or "end_frame" not in follow_through:
            return 50.0
        
        ft_start = follow_through["start_frame"]
        ft_end = follow_through["end_frame"]
        
        if ft_end <= ft_start or ft_start < 0 or ft_end >= len(keypoints_list):
            return 50.0
        
        # Calculate kicking leg velocity in follow-through phase
        kicking_foot = kick_data.get("kicking_foot_side", "RIGHT")
        joint_name = f"{kicking_foot}_ANKLE"
        
        velocities = []
        for i in range(ft_start + 1, min(ft_end + 1, len(keypoints_list))):
            if (keypoints_list[i]["keypoints"] and 
                keypoints_list[i-1]["keypoints"] and
                joint_name in keypoints_list[i]["keypoints"] and
                joint_name in keypoints_list[i-1]["keypoints"]):
                
                current = np.array(keypoints_list[i]["keypoints"][joint_name][:2])
                previous = np.array(keypoints_list[i-1]["keypoints"][joint_name][:2])
                velocity = np.linalg.norm(current - previous)
                velocities.append(velocity)
        
        if not velocities:
            return 50.0
        
        avg_follow_through_velocity = np.mean(velocities)
        peak_velocity = kick_data.get("peak_velocity", 0.01)
        
        # Avoid division by zero
        if peak_velocity <= 0:
            return 50.0
        
        # Ratio of follow-through to peak velocity
        velocity_ratio = avg_follow_through_velocity / peak_velocity
        
        optimal_min = self.thresholds["follow_through"]["optimal_min"]
        optimal_max = self.thresholds["follow_through"]["optimal_max"]
        
        if optimal_min <= velocity_ratio <= optimal_max:
            return 100.0
        elif velocity_ratio < optimal_min:
            if optimal_min > 0:
                score = 100 * (velocity_ratio / optimal_min)
                return max(0, min(100, score))
            else:
                return 50.0
        else:
            if velocity_ratio > 0:
                score = 100 * (optimal_max / velocity_ratio)
                return max(0, min(100, score))
            else:
                return 50.0
    
    def normalize_all_scores(self, component_scores: Dict) -> Dict:
        """
        Normalize all component scores to ensure they're reasonable.
        Returns scores bounded between 0-100.
        """
        normalized = {}
        
        for component, score in component_scores.items():
            if score is None:
                normalized[component] = 50.0
            else:
                # Bound between 0-100
                bounded = max(0.0, min(100.0, float(score)))
                normalized[component] = bounded
        
        return normalized
    
    def normalize_metric(self, value: float, optimal: float, 
                        min_val: float, reverse: bool = False) -> float:
        """
        Normalize a metric value to 0-1 range relative to optimal value.
        """
        if reverse:
            # Lower values are better (closer to 0)
            if value <= optimal:
                return 1.0
            else:
                return max(0, 1 - (value - optimal) / max(1, min_val - optimal))
        else:
            # Higher values are better
            if value >= optimal:
                return 1.0
            else:
                if optimal > min_val:
                    return max(0, (value - min_val) / (optimal - min_val))
                else:
                    return 0.5
    
    def adjust_thresholds_for_age(self, age: int) -> Dict:
        """
        Adjust scoring thresholds based on player age.
        """
        thresholds = self.thresholds.copy()
        
        if age <= 10:
            # U10: More lenient thresholds
            thresholds["plant_foot_angle"]["optimal_max"] = 25
            thresholds["knee_extension"]["optimal_min"] = 140
            thresholds["body_lean"]["optimal_max"] = 25
        elif age <= 14:
            # U14: Standard thresholds
            pass  # Use defaults
        else:
            # U18+: Stricter thresholds
            thresholds["plant_foot_angle"]["optimal_max"] = 18
            thresholds["knee_extension"]["optimal_min"] = 160
            thresholds["body_lean"]["optimal_max"] = 35
        
        return thresholds
    
    def get_age_group(self, age: int) -> str:
        """Get age group category."""
        if age <= 10:
            return "U10"
        elif age <= 14:
            return "U14"
        else:
            return "U18"
    
    def validate_scoring_inputs(self, kick_data: Dict, 
                              keypoints_list: List[Dict], 
                              motion_phases: Dict) -> Dict:
        """Validate that inputs are sufficient for scoring."""
        errors = []
        
        if not kick_data.get("is_valid_kick", False):
            errors.append("Invalid kick detection")
        
        if not keypoints_list or len(keypoints_list) < 10:
            errors.append("Insufficient keypoints data")
        
        if not motion_phases or "preparation" not in motion_phases:
            errors.append("Missing motion phase analysis")
        
        kick_frame = kick_data.get("kick_frame_idx", -1)
        if kick_frame < 0 or kick_frame >= len(keypoints_list):
            errors.append("Invalid kick frame index")
        
        return {
            "valid": len(errors) == 0,
            "error": "; ".join(errors) if errors else None
        }
    
    def generate_score_explanation(self, overall_score: float, 
                                 component_scores: Dict) -> str:
        """Generate simple explanation of the score."""
        if overall_score >= 85:
            return "Excellent technique - all key components well executed"
        elif overall_score >= 70:
            return "Good technique - solid fundamentals with minor improvements possible"
        elif overall_score >= 50:
            return "Developing technique - focus on key areas for improvement"
        else:
            # Find lowest scoring component
            if component_scores:
                # Filter out None scores
                valid_scores = {k: v for k, v in component_scores.items() if v is not None}
                if valid_scores:
                    lowest_component = min(valid_scores.items(), key=lambda x: x[1])
                    return f"Basic technique - significant improvement needed in {lowest_component[0].replace('_', ' ')}"
            
            return "Basic technique - focus on fundamentals"