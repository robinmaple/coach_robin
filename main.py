import os
import sys
import yaml
import json
import argparse
import time
from datetime import datetime
from typing import Dict, List, Optional

# Add project root to Python path
sys.path.append(os.path.dirname(os.path.abspath(__file__)))

# Import our modules
from soccer_shooting.scoring_pipeline import ShootingScoringPipeline
from soccer_shooting.video_processor import extract_frames
from soccer_shooting.pose_extractor import PoseExtractor
from utils.storage import save_analysis

def load_config(config_path: Optional[str] = None) -> Dict:
    """Load configuration file."""
    if config_path is None:
        config_path = os.path.join(os.path.dirname(__file__), 'config.yaml')
    
    if not os.path.exists(config_path):
        print(f"Warning: Config file not found at {config_path}, using defaults")
        return {}
    
    try:
        with open(config_path, 'r') as f:
            return yaml.safe_load(f)
    except Exception as e:
        print(f"Error loading config: {e}")
        return {}

def analyze_shooting_single(video_path: str, player_id: str, age: int, 
                          config: Dict, save_video: bool = False) -> Dict:
    """
    Analyze single shooting video using the new scoring pipeline.
    
    Args:
        video_path: Path to video file
        player_id: Player identifier
        age: Player age
        config: Configuration dictionary
        save_video: Whether to save annotated video
        
    Returns:
        Analysis results dictionary
    """
    print(f"\n{'='*60}")
    print(f"Starting analysis for player: {player_id}, age: {age}")
    print(f"Video: {os.path.basename(video_path)}")
    print(f"{'='*60}\n")
    
    # Check if video exists
    if not os.path.exists(video_path):
        return {
            "success": False,
            "error": f"Video file not found: {video_path}",
            "player_id": player_id,
            "timestamp": datetime.now().isoformat()
        }
    
    # Initialize pipeline
    pipeline = ShootingScoringPipeline(config)
    
    # Process video
    start_time = time.time()
    result = pipeline.process_video(video_path, player_id, age, save_annotated_video=save_video)
    processing_time = time.time() - start_time
    
    # Add processing time
    result["pipeline_processing_time"] = processing_time
    
    # Display results
    if result.get("success", False):
        print(f"\n{'='*60}")
        print("ANALYSIS COMPLETE")
        print(f"{'='*60}")
        print(f"Score: {result.get('score', 0):.1f}/100")
        print(f"Session ID: {result.get('session_id', 'N/A')}")
        print(f"Processing Time: {processing_time:.1f}s")
        
        # Display feedback
        feedback = result.get("feedback", {})
        if isinstance(feedback, dict):
            print(f"\nPrimary Focus: {feedback.get('primary_focus', 'N/A')}")
            print("Suggestions:")
            for suggestion in feedback.get("suggestions", []):
                print(f"  • {suggestion}")
            if "progress_note" in feedback:
                print(f"\nProgress: {feedback['progress_note']}")
        else:
            print(f"\nFeedback: {feedback}")
        
        # Display component scores if available
        scoring_results = result.get("scoring_results", {})
        if scoring_results:
            component_scores = scoring_results.get("component_scores", {})
            if component_scores:
                print(f"\nComponent Scores:")
                for component, score in component_scores.items():
                    print(f"  {component.replace('_', ' ').title()}: {score:.1f}/100")
        
        print(f"\nResults saved to: {result.get('storage_path', 'N/A')}")
        if save_video and "annotated_video_path" in result:
            print(f"Annotated video: {result['annotated_video_path']}")
        
        # Display performance summary
        perf = result.get("performance_summary", {})
        reliability = perf.get("score_reliability", "unknown")
        reliability_map = {
            "very_high": "⭐⭐⭐⭐⭐",
            "high": "⭐⭐⭐⭐",
            "medium": "⭐⭐⭐",
            "low": "⭐⭐"
        }
        print(f"\nScore Reliability: {reliability_map.get(reliability, '⭐')} ({reliability})")
        
    else:
        print(f"\n❌ ANALYSIS FAILED")
        errors = result.get("errors", ["Unknown error"])
        for error in errors:
            print(f"  Error: {error}")
    
    print(f"{'='*60}")
    return result

def analyze_shooting_batch(input_list: List[Dict], config: Dict) -> Dict:
    """
    Analyze multiple videos in batch mode.
    
    Args:
        input_list: List of dicts with 'video_path', 'player_id', and 'age'
        config: Configuration dictionary
        
    Returns:
        Batch results dictionary
    """
    print(f"\n{'='*60}")
    print(f"BATCH PROCESSING: {len(input_list)} videos")
    print(f"{'='*60}\n")
    
    pipeline = ShootingScoringPipeline(config)
    results = []
    
    for i, item in enumerate(input_list, 1):
        video_path = item.get("video_path")
        player_id = item.get("player_id", f"player_{i}")
        age = item.get("age", 12)
        
        print(f"\n[{i}/{len(input_list)}] Processing: {os.path.basename(video_path)}")
        
        if not os.path.exists(video_path):
            print(f"  ❌ File not found, skipping")
            results.append({
                "success": False,
                "player_id": player_id,
                "error": "File not found",
                "video_path": video_path
            })
            continue
        
        result = pipeline.process_video(video_path, player_id, age)
        results.append(result)
        
        if result.get("success", False):
            print(f"  ✅ Score: {result.get('score', 0):.1f}/100")
        else:
            print(f"  ❌ Failed: {result.get('errors', ['Unknown'])[0]}")
    
    # Generate batch summary
    successful = [r for r in results if r.get("success", False)]
    scores = [r.get("score", 0) for r in successful]
    
    batch_summary = {
        "total_videos": len(input_list),
        "successful_analyses": len(successful),
        "success_rate": len(successful) / len(input_list) if input_list else 0,
        "average_score": sum(scores) / len(scores) if scores else 0,
        "min_score": min(scores) if scores else 0,
        "max_score": max(scores) if scores else 0,
        "total_processing_time": sum(r.get("total_processing_time", 0) for r in results)
    }
    
    # Display batch summary
    print(f"\n{'='*60}")
    print("BATCH SUMMARY")
    print(f"{'='*60}")
    print(f"Total Videos: {batch_summary['total_videos']}")
    print(f"Successful: {batch_summary['successful_analyses']} ({batch_summary['success_rate']:.1%})")
    print(f"Average Score: {batch_summary['average_score']:.1f}")
    print(f"Score Range: {batch_summary['min_score']:.1f} - {batch_summary['max_score']:.1f}")
    print(f"Total Time: {batch_summary['total_processing_time']:.1f}s")
    
    # Save batch results
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    batch_file = f"batch_results_{timestamp}.json"
    
    try:
        batch_data = {
            "batch_summary": batch_summary,
            "individual_results": results,
            "timestamp": datetime.now().isoformat()
        }
        
        with open(batch_file, 'w') as f:
            json.dump(batch_data, f, indent=2, default=str)
        
        print(f"\nBatch results saved to: {batch_file}")
    except Exception as e:
        print(f"\nWarning: Could not save batch results: {e}")
    
    return {
        "batch_summary": batch_summary,
        "individual_results": results,
        "results_file": batch_file
    }

def quick_demo(video_path: Optional[str] = None):
    """Run a quick demo with sample data or provided video."""
    print(f"\n{'='*60}")
    print("COACH ROBIN - SHOOTING ANALYSIS DEMO")
    print(f"{'='*60}\n")
    
    # Use provided video or sample
    if video_path and os.path.exists(video_path):
        demo_video = video_path
    else:
        demo_video = os.path.join('data', 'raw_videos', 'sample_kick.mp4')
        
        if not os.path.exists(demo_video):
            print("No demo video found. Creating sample output...")
            
            # Create sample data directory
            os.makedirs('data/player_data', exist_ok=True)
            
            # Generate sample result
            sample_result = {
                "success": True,
                "player_id": "demo_player_001",
                "session_id": datetime.now().strftime("%Y%m%d_%H%M%S"),
                "score": 78.5,
                "feedback": {
                    "primary_focus": "Plant Foot Placement",
                    "suggestions": [
                        "Your plant foot is close to ideal position",
                        "Aim for 6-8 inches from the ball for better balance",
                        "Keep your head steady during the kick"
                    ],
                    "progress_note": "Great foundation to build upon!"
                },
                "scoring_results": {
                    "overall_score": 78.5,
                    "component_scores": {
                        "plant_foot_angle": 85.2,
                        "plant_foot_stability": 72.3,
                        "knee_extension": 81.5,
                        "body_lean": 75.0,
                        "arm_coordination": 68.7,
                        "follow_through": 70.4
                    },
                    "score_explanation": "Good technique with solid fundamentals"
                }
            }
            
            print("\nSample Analysis Output:")
            print(json.dumps(sample_result, indent=2))
            return sample_result
    
    print(f"Running demo with: {os.path.basename(demo_video)}")
    print("This demonstrates the complete scoring pipeline.\n")
    
    config = load_config()
    result = analyze_shooting_single(demo_video, "demo_player_001", 12, config)
    
    return result

def main():
    """Main entry point with command-line interface."""
    parser = argparse.ArgumentParser(
        description='Coach Robin - Soccer Shooting Analysis System',
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
  %(prog)s demo                          # Run demo with sample video
  %(prog)s analyze video.mp4 --player john --age 14
  %(prog)s batch batch_list.json         # Process multiple videos from JSON file
  
Batch JSON format:
  [
    {"video_path": "video1.mp4", "player_id": "player1", "age": 12},
    {"video_path": "video2.mp4", "player_id": "player2", "age": 14}
  ]
        """
    )
    
    subparsers = parser.add_subparsers(dest='command', help='Command to execute')
    
    # Demo command
    demo_parser = subparsers.add_parser('demo', help='Run demonstration with sample data')
    demo_parser.add_argument('--video', help='Optional video file for demo')
    
    # Analyze command
    analyze_parser = subparsers.add_parser('analyze', help='Analyze a single video')
    analyze_parser.add_argument('video_path', help='Path to video file')
    analyze_parser.add_argument('--player', '-p', required=True, help='Player ID')
    analyze_parser.add_argument('--age', '-a', type=int, required=True, help='Player age')
    analyze_parser.add_argument('--save-video', '-s', action='store_true', 
                               help='Save annotated video output')
    analyze_parser.add_argument('--config', '-c', help='Path to config file')
    analyze_parser.add_argument('--quick', '-q', action='store_true',
                               help='Quick analysis (faster, less detailed)')
    
    # Batch command
    batch_parser = subparsers.add_parser('batch', help='Batch process multiple videos')
    batch_parser.add_argument('input_file', help='JSON file with video list')
    batch_parser.add_argument('--config', '-c', help='Path to config file')
    
    args = parser.parse_args()
    
    if not args.command:
        parser.print_help()
        return
    
    # Load configuration
    config = load_config(args.config if hasattr(args, 'config') and args.config else None)
    
    if args.command == 'demo':
        quick_demo(args.video if hasattr(args, 'video') else None)
    
    elif args.command == 'analyze':
        if hasattr(args, 'quick') and args.quick:
            print("Running quick analysis...")
            # Quick analysis would use a simplified pipeline
            # For now, use full pipeline but with higher sampling
            config["processing"] = config.get("processing", {})
            config["processing"]["sampling_rate"] = 5  # Faster processing
        
        result = analyze_shooting_single(
            args.video_path,
            args.player,
            args.age,
            config,
            save_video=args.save_video if hasattr(args, 'save_video') else False
        )
        
        # Optionally save results to file
        if result.get("success", False):
            output_file = f"analysis_{args.player}_{datetime.now().strftime('%Y%m%d_%H%M%S')}.json"
            try:
                with open(output_file, 'w') as f:
                    json.dump(result, f, indent=2, default=str)
                print(f"\nFull results saved to: {output_file}")
            except Exception as e:
                print(f"\nNote: Could not save results to file: {e}")
    
    elif args.command == 'batch':
        if not os.path.exists(args.input_file):
            print(f"Error: Input file not found: {args.input_file}")
            return
        
        try:
            with open(args.input_file, 'r') as f:
                video_list = json.load(f)
            
            if not isinstance(video_list, list):
                print("Error: Input file must contain a JSON array")
                return
            
            analyze_shooting_batch(video_list, config)
            
        except json.JSONDecodeError as e:
            print(f"Error: Invalid JSON file: {e}")
        except Exception as e:
            print(f"Error processing batch: {e}")

if __name__ == "__main__":
    main()