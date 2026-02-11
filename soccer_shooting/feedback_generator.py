"""
Enhanced feedback generator for soccer shooting analysis.
Now includes component-specific feedback.
"""

def generate_feedback(score: float, age: int, historical_scores: list, 
                     component_scores: dict = None) -> dict:
    """
    Generate coach-like feedback based on score and component analysis.
    
    Args:
        score: Overall shooting score (0-100)
        age: Player age for age-appropriate feedback
        historical_scores: List of previous scores for progress tracking
        component_scores: Dictionary of component scores (optional)
        
    Returns:
        Dictionary with feedback components
    """
    # Determine age group
    if age <= 10:
        age_group = "U10"
        tone = "encouraging"
    elif age <= 14:
        age_group = "U14"
        tone = "instructional"
    else:
        age_group = "U18"
        tone = "technical"
    
    # Determine performance level
    if score >= 85:
        performance_level = "excellent"
        primary_emoji = "⭐"
    elif score >= 70:
        performance_level = "good"
        primary_emoji = "👍"
    elif score >= 50:
        performance_level = "developing"
        primary_emoji = "📈"
    else:
        performance_level = "basic"
        primary_emoji = "💪"
    
    # Base feedback structure
    feedback = {
        "primary_focus": "",
        "suggestions": [],
        "strengths": [],
        "areas_for_improvement": [],
        "performance_level": performance_level,
        "age_group": age_group,
        "tone": tone,
        "score": score,
        "primary_emoji": primary_emoji
    }
    
    # Generate component-specific feedback if available
    if component_scores and isinstance(component_scores, dict):
        feedback["component_feedback"] = {}
        
        # Identify top and bottom components
        sorted_components = sorted(component_scores.items(), key=lambda x: x[1])
        
        if sorted_components:
            # Weakest component (for primary focus)
            weakest_component, weakest_score = sorted_components[0]
            
            # Strongest component (for encouragement)
            strongest_component, strongest_score = sorted_components[-1]
            
            # Set primary focus based on weakest component
            component_focus_map = {
                "plant_foot_angle": "Plant Foot Angle",
                "plant_foot_stability": "Plant Foot Stability",
                "knee_extension": "Kicking Leg Extension",
                "body_lean": "Body Position",
                "arm_coordination": "Arm Coordination",
                "follow_through": "Follow Through"
            }
            
            feedback["primary_focus"] = component_focus_map.get(
                weakest_component, 
                "Overall Technique"
            )
            
            # Generate specific suggestions based on components
            suggestions = generate_component_suggestions(component_scores, age_group)
            feedback["suggestions"] = suggestions[:3]  # Limit to 3 suggestions
            
            # Identify strengths (components > 75)
            for component, comp_score in component_scores.items():
                if comp_score >= 75:
                    component_name = component.replace('_', ' ').title()
                    feedback["strengths"].append(f"{component_name}: {comp_score:.1f}/100")
            
            # Identify areas for improvement (components < 60)
            for component, comp_score in component_scores.items():
                if comp_score < 60:
                    component_name = component.replace('_', ' ').title()
                    feedback["areas_for_improvement"].append(f"{component_name}: {comp_score:.1f}/100")
    
    # Fallback feedback if no component scores
    if not feedback["suggestions"]:
        feedback["primary_focus"] = get_primary_focus_based_on_score(score)
        feedback["suggestions"] = get_general_suggestions(score, age_group)
    
    # Add progress note if historical data available
    if historical_scores and len(historical_scores) > 0:
        feedback["progress_note"] = generate_progress_note(score, historical_scores)
    
    # Add age-appropriate encouragement
    feedback["encouragement"] = get_encouragement_message(score, age_group, tone)
    
    return feedback

def generate_component_suggestions(component_scores: dict, age_group: str) -> list:
    """Generate specific suggestions based on component scores."""
    suggestions = []
    
    component_advice = {
        "plant_foot_angle": {
            "U10": "Try to keep your plant foot pointing at the target",
            "U14": "Plant foot should be beside the ball, pointing forward",
            "U18": "Optimize plant foot angle (10-20° from vertical) for power transfer"
        },
        "plant_foot_stability": {
            "U10": "Keep your standing foot steady when you kick",
            "U14": "Maintain stable plant foot position throughout the kick",
            "U18": "Minimize plant foot movement during preparation phase"
        },
        "knee_extension": {
            "U10": "Try to straighten your kicking leg when you hit the ball",
            "U14": "Extend your kicking leg fully at impact for more power",
            "U18": "Aim for 150-170° knee extension at ball contact"
        },
        "body_lean": {
            "U10": "Lean forward a little when you kick",
            "U14": "Lean forward 15-30° for better balance and power",
            "U18": "Optimize forward lean (15-30°) for power generation"
        },
        "arm_coordination": {
            "U10": "Use your arms for balance when kicking",
            "U14": "Keep arms extended for counter-balance",
            "U18": "Maintain symmetrical arm extension (0.8x shoulder width)"
        },
        "follow_through": {
            "U10": "Let your leg swing through after kicking",
            "U14": "Continue your kicking motion after ball contact",
            "U18": "Maintain 50-80% of peak velocity in follow-through"
        }
    }
    
    # Sort components by score (lowest first)
    sorted_components = sorted(component_scores.items(), key=lambda x: x[1])
    
    for component, score in sorted_components:
        if score < 70:  # Focus on components under 70
            if component in component_advice and age_group in component_advice[component]:
                suggestions.append(component_advice[component][age_group])
        
        # Limit to avoid overwhelming feedback
        if len(suggestions) >= 3:
            break
    
    return suggestions

def get_primary_focus_based_on_score(score: float) -> str:
    """Determine primary focus based on overall score."""
    if score >= 85:
        return "Maintain Excellent Technique"
    elif score >= 70:
        return "Refine Key Technical Elements"
    elif score >= 50:
        return "Develop Fundamental Skills"
    else:
        return "Build Basic Technique Foundation"

def get_general_suggestions(score: float, age_group: str) -> list:
    """Get general suggestions when component scores aren't available."""
    suggestions = []
    
    if score >= 85:
        suggestions = [
            "Your technique is excellent - focus on consistency",
            "Work on power and accuracy variations",
            "Practice under game-like pressure"
        ]
    elif score >= 70:
        suggestions = [
            "Good fundamentals - refine one key element at a time",
            "Focus on consistency across multiple attempts",
            "Record regularly to track improvements"
        ]
    elif score >= 50:
        suggestions = [
            "Focus on proper plant foot placement",
            "Work on full leg extension at impact",
            "Practice with slower, controlled motions first"
        ]
    else:
        suggestions = [
            "Start with stationary ball practice",
            "Focus on basic contact with the ball",
            "Use slower motions to build muscle memory"
        ]
    
    # Age-appropriate adjustments
    if age_group == "U10":
        suggestions = [s.replace("technique", "way of kicking").replace("fundamentals", "basics") 
                      for s in suggestions]
    
    return suggestions[:3]

def generate_progress_note(current_score: float, historical_scores: list) -> str:
    """Generate a note about progress based on historical data."""
    if len(historical_scores) == 0:
        return "First session - great starting point!"
    
    if len(historical_scores) == 1:
        prev_score = historical_scores[0]
        if current_score > prev_score + 5:
            return f"Great improvement! Up {current_score - prev_score:.1f} points from last time!"
        elif current_score < prev_score - 5:
            return "Focus on consistency - your score varied from last session"
        else:
            return "Consistent performance - now focus on incremental improvements"
    
    # With multiple historical scores
    avg_score = sum(historical_scores) / len(historical_scores)
    best_score = max(historical_scores)
    
    if current_score > best_score:
        return f"New personal best! Previous best was {best_score:.1f}"
    elif current_score > avg_score + 5:
        return f"Above your average of {avg_score:.1f} - good progress!"
    elif current_score < avg_score - 5:
        return f"Below your average of {avg_score:.1f} - focus on consistency"
    else:
        return f"Performing at your typical level (average: {avg_score:.1f})"

def get_encouragement_message(score: float, age_group: str, tone: str) -> str:
    """Get age-appropriate encouragement message."""
    if tone == "encouraging":
        if score >= 70:
            return "Awesome job! Keep up the great work! 🎯"
        elif score >= 50:
            return "Good effort! Every practice makes you better! ⚽"
        else:
            return "Great try! Every champion started as a beginner! 💪"
    
    elif tone == "instructional":
        if score >= 70:
            return "Solid technique. Focus on consistency and power."
        elif score >= 50:
            return "Good foundation. Work on the key areas identified."
        else:
            return "Focus on basics. Break down each component and practice slowly."
    
    else:  # technical tone
        if score >= 70:
            return "Technique is developing well. Consider advanced variations."
        elif score >= 50:
            return "Fundamentals are emerging. Systematic practice will yield results."
        else:
            return "Focus on technical fundamentals. Quality over quantity in practice."