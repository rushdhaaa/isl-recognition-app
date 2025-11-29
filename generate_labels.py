import os
import json
import cv2
from pathlib import Path

def get_video_info(video_path):
    """Extract video information using OpenCV"""
    try:
        cap = cv2.VideoCapture(str(video_path))
        fps = cap.get(cv2.CAP_PROP_FPS)
        frame_count = cap.get(cv2.CAP_PROP_FRAME_COUNT)
        width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
        duration = frame_count / fps if fps > 0 else 0
        cap.release()
        
        return {
            "fps": int(fps),
            "duration": round(duration, 2),
            "resolution": f"{width}x{height}",
            "frame_count": int(frame_count)
        }
    except Exception as e:
        print(f"Error reading {video_path}: {e}")
        return {
            "fps": 30,
            "duration": 3.0,
            "resolution": "640x480", 
            "frame_count": 90
        }

def generate_dataset_labels():
    """Generate labels based on actual video files"""
    
    # Base path
    base_path = Path("isl_datasets/INCLUDE")
    videos_path = base_path / "videos"
    labels_path = base_path / "labels"
    
    # Create labels directory
    labels_path.mkdir(exist_ok=True)
    
    # Gesture mapping
    gesture_mapping = {
        "gesture_0_hello": {"id": 0, "name": "Hello"},
        "gesture_1_how_are_you": {"id": 1, "name": "How are you"},
        "gesture_2_alright": {"id": 2, "name": "Alright"}, 
        "gesture_3_good_morning": {"id": 3, "name": "Good morning"},
        "gesture_4_good_afternoon": {"id": 4, "name": "Good afternoon"}
    }
    
    video_labels = []
    total_videos = 0
    
    print("🔍 Scanning your video files...")
    
    # Scan all gesture folders
    for folder_name, gesture_info in gesture_mapping.items():
        folder_path = videos_path / folder_name
        
        if folder_path.exists():
            print(f"📁 Processing: {folder_name}")
            
            # Get all video files in folder - FIXED FOR .MOV FILES
            video_files = (list(folder_path.glob("*.mp4")) + 
                          list(folder_path.glob("*.avi")) + 
                          list(folder_path.glob("*.MOV")) +
                          list(folder_path.glob("*.mov")) +
                          list(folder_path.glob("*.mkv")) +
                          list(folder_path.glob("*.webm")))
            
            print(f"   🎬 Found {len(video_files)} video files")
            
            for video_file in video_files:
                # Get video information
                video_info = get_video_info(video_file)
                
                # Create relative path
                relative_path = str(video_file.relative_to(base_path))
                
                # Create label entry
                label_entry = {
                    "video_id": video_file.stem,
                    "video_path": relative_path.replace("\\", "/"),  # Use forward slashes
                    "gesture_id": gesture_info["id"],
                    "gesture_name": gesture_info["name"],
                    "duration": video_info["duration"],
                    "fps": video_info["fps"],
                    "resolution": video_info["resolution"],
                    "frame_count": video_info["frame_count"]
                }
                
                video_labels.append(label_entry)
                total_videos += 1
                print(f"   ✅ {video_file.name} - {video_info['duration']}s")
        else:
            print(f"❌ Folder not found: {folder_name}")
    
    # Save video labels
    labels_file = labels_path / "video_labels.json"
    with open(labels_file, 'w') as f:
        json.dump(video_labels, f, indent=2)
    
    print(f"\n✅ Generated labels for {total_videos} videos")
    print(f"📄 Labels saved to: {labels_file}")
    
    # Generate gesture classes
    gesture_classes = {
        "num_classes": len(gesture_mapping),
        "gesture_classes": {}
    }
    
    for folder_name, gesture_info in gesture_mapping.items():
        gesture_classes["gesture_classes"][str(gesture_info["id"])] = {
            "name": gesture_info["name"],
            "description": f"ISL gesture for {gesture_info['name']}",
            "category": "greeting" if "good" in gesture_info["name"].lower() or "hello" in gesture_info["name"].lower() else "response",
            "complexity": "simple" if gesture_info["name"] in ["Hello", "Alright"] else "medium"
        }
    
    # Save gesture classes
    classes_file = labels_path / "gesture_classes.json"
    with open(classes_file, 'w') as f:
        json.dump(gesture_classes, f, indent=2)
    
    print(f"📄 Gesture classes saved to: {classes_file}")
    
    return total_videos, len(gesture_mapping)

def generate_dataset_metadata(total_videos, num_gestures):
    """Generate dataset metadata"""
    
    base_path = Path("isl_datasets/INCLUDE")
    metadata_path = base_path / "metadata"
    metadata_path.mkdir(exist_ok=True)
    
    metadata = {
        "dataset_name": "Custom ISL Gestures",
        "description": "Custom Indian Sign Language dataset with greeting gestures",
        "version": "1.0",
        "created_date": "2025-08-06",
        "total_videos": total_videos,
        "total_gestures": num_gestures,
        "video_format": "MOV/mp4/avi",
        "data_split": {
            "train": max(1, int(total_videos * 0.8)),
            "validation": max(1, int(total_videos * 0.2)),
            "test": 0
        },
        "quality_check": {
            "hand_visibility": "required",
            "face_visibility": "recommended",
            "lighting": "adequate",
            "background": "clean"
        }
    }
    
    metadata_file = metadata_path / "dataset_info.json"
    with open(metadata_file, 'w') as f:
        json.dump(metadata, f, indent=2)
    
    print(f"📄 Metadata saved to: {metadata_file}")

if __name__ == "__main__":
    print("🚀 Generating dataset labels automatically (FINAL VERSION)...")
    print("=" * 60)
    
    # Check if videos directory exists
    videos_path = Path("isl_datasets/INCLUDE/videos")
    if not videos_path.exists():
        print("❌ Videos directory not found!")
        print("Make sure you're running this from the correct directory.")
        exit(1)
    
    # First, let's verify the structure
    print("🔍 Checking directory structure...")
    for gesture_folder in ["gesture_0_hello", "gesture_1_how_are_you", "gesture_2_alright", 
                          "gesture_3_good_morning", "gesture_4_good_afternoon"]:
        folder_path = videos_path / gesture_folder
        if folder_path.exists():
            files = list(folder_path.glob("*.*"))
            print(f"📁 {gesture_folder}: {len(files)} files")
        else:
            print(f"❌ {gesture_folder}: NOT FOUND")
    
    print("=" * 60)
    
    # Generate labels
    total_videos, num_gestures = generate_dataset_labels()
    
    # Generate metadata  
    generate_dataset_metadata(total_videos, num_gestures)
    
    print("\n" + "=" * 60)
    print("✅ DATASET SETUP COMPLETE!")
    print(f"📊 Total Videos: {total_videos}")
    print(f"🤟 Total Gestures: {num_gestures}")
    
    if total_videos > 0:
        print(f"📈 Average videos per gesture: {total_videos // num_gestures}")
        print("\n🎯 Your dataset is now ready for training!")
        print("You can now run your training application.")
        
        # Training readiness check
        min_videos_per_gesture = total_videos // num_gestures
        if min_videos_per_gesture >= 10:
            print("✅ EXCELLENT: 10+ videos per gesture - Great for training!")
        elif min_videos_per_gesture >= 5:
            print("✅ GOOD: 5+ videos per gesture - Should work well!")
        else:
            print("⚠️  WARNING: <5 videos per gesture - Consider adding more videos")
    else:
        print("\n❌ NO VIDEOS FOUND!")
        print("📋 TROUBLESHOOTING:")
        print("1. Check if you moved videos from nested 'videos' folders")
        print("2. Check if your videos have .MOV, .mp4, or .avi extensions")
        print("3. Verify folder names match: gesture_0_hello, gesture_1_how_are_you, etc.")