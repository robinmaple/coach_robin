def generate_feedback(score, age, historical_scores=None):
    """
    Generate age-appropriate feedback based on score
    """
    # Determine age group
    if age < 11:
        age_group = "young"
    elif age < 15:
        age_group = "middle"
    else:
        age_group = "older"
    
    # Generate base feedback
    feedback = {
        "score": score,
        "primary_focus": "Plant Foot Placement",
        "suggestions": []
    }
    
    # Score-based feedback with age-appropriate language
    if score >= 80:
        if age_group == "young":
            suggestions = ["Awesome plant foot position! 🎯", "Your strong base helps you kick with power!"]
        elif age_group == "middle":
            suggestions = ["Excellent plant foot placement!", "This gives you a stable platform for accurate shots"]
        else:
            suggestions = ["Optimal plant foot placement detected", "Maintain this consistency for maximum power transfer"]
            
    elif score >= 60:
        if age_group == "young":
            suggestions = ["Good job with your plant foot!", "Try to step right beside the ball next time"]
        elif age_group == "middle":
            suggestions = ["Solid plant foot position", "Aim for 6-8 inches from the ball for even better balance"]
        else:
            suggestions = ["Plant foot is in good position", "Minor adjustments could improve power transfer"]
            
    else:
        if age_group == "young":
            suggestions = ["Let's work on where you place your foot", "Try stepping next to the ball like you're giving it a high-five!"]
        elif age_group == "middle":
            suggestions = ["Focus on plant foot placement", "Film yourself and check if your foot is beside the ball"]
        else:
            suggestions = ["Plant foot positioning needs attention", "Adjust distance from ball for better balance and power"]
    
    feedback["suggestions"] = suggestions
    
    # Add progress context if historical data exists
    if historical_scores and len(historical_scores) > 1:
        last_score = historical_scores[-2]
        if score > last_score + 10:
            feedback["progress"] = "Great improvement! Keep it up!"
        elif score > last_score:
            feedback["progress"] = "You're getting better! Continue practicing."
        else:
            feedback["progress"] = "Let's focus on this area in your next session."
    else:
        feedback["progress"] = "First measurement - track your improvement over time!"
    
    return feedback