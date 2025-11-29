#!/usr/bin/env python3
"""
ISL Dataset Organizer for Custom Gestures
This script will organize your custom ISL gestures into proper training format
"""

import os
import json
import shutil
from pathlib import Path
import cv2
from datetime import datetime

# Define your custom ISL gestures
CUSTOM_ISL_GESTURES = {
    0: {
        "english": "Hello",
        "hindi": "नमस्ते",
        "description": "Greeting gesture - hello",
        "category": "greeting"
    },
    1: {
        "english": "How are you",
        "hindi": "आप कैसे हैं",
        "description": "Inquiry about wellbeing",
        "category": "question"
    },
    2: {
        "english": "Alright",
        "hindi": "ठीक है",
        "description": "Agreement or confirmation",
        "category": "response"
    },
    3: {
        "english": "Good Morning",
        "hindi": "सुप्रभात",
        "description": "Morning greeting",
        "category": "greeting"
    },
    4: {
        "english": "Good Afternoon", 
        "hindi": "शुभ दोपहर",
        "description": "Afternoon greeting",
        "category": "greeting"
    }
}

def organize_custom_isl_dataset():
    """
    Organize your custom ISL dataset into proper training format
    """
    print("🔧 ORGANIZING CUSTOM ISL DATASET")
    print("=" * 50)
    
    # Paths
    base_dir = Path("./isl_datasets/INCLUDE")
    videos_dir = base_dir / "videos"
    
    # Check current structure
    print("📁 Current Structure Analysis:")
    print(f"Base directory: {base_dir}")
    print(f"Videos directory: {videos_dir}")
    
    if not videos_dir.exists():
        print("❌ Videos directory not found!")
        return False
    
    # List current folders in videos
    current_folders = [d for d in videos_dir.iterdir() if d.is_dir()]
    print(f"\n📂 Found {len(current_folders)} folders in videos/:")
    
    for folder in current_folders:
        video_files = list(folder.glob("*.mp4")) + list(folder.glob("*.avi"))
        print(f"   📁 {folder.name}: {len(video_files)} video files")
    
    # Create proper gesture structure
    print(f"\n🏗️ Creating Proper Gesture Structure...")
    
    # Create gesture mapping based on your folders
    folder_to_gesture_mapping = {
        "greetings": [0, 3, 4],  # Hello, Good Morning, Good Afternoon
        "questions": [1],        # How are you
        "responses": [2]         # Alright
    }
    
    # If you only have "greetings" folder, we'll need to organize by gesture type
    greetings_folder = videos_dir / "greetings"
    
    if greetings_folder.exists():
        print(f"✅ Found greetings folder with videos")
        
        # Create individual gesture folders
        for gesture_id, gesture_info in CUSTOM_ISL_GESTURES.items():
            gesture_folder = videos_dir / f"gesture_{gesture_id}_{gesture_info['english'].lower().replace(' ', '_')}"
            gesture_folder.mkdir(exist_ok=True)
            print(f"📁 Created: {gesture_folder.name}")
        
        # Manual organization guide
        print(f"\n📋 MANUAL ORGANIZATION NEEDED:")
        print("You need to manually move videos from 'greetings' folder to appropriate gesture folders:")
        print()
        
        for gesture_id, gesture_info in CUSTOM_ISL_GESTURES.items():
            folder_name = f"gesture_{gesture_id}_{gesture_info['english'].lower().replace(' ', '_')}"
            print(f"📁 {folder_name}/")
            print(f"   → Move videos of '{gesture_info['english']}' gesture here")
            print(f"   → Example: hello_video1.mp4, hello_video2.mp4")
            print()
        
        return True
    
    print("⚠️ Please organize your videos first")
    return False

def create_annotations_and_labels():
    """
    Create proper annotations and labels for your custom dataset
    """
    print("\n🏷️ CREATING ANNOTATIONS AND LABELS")
    print("=" * 40)
    
    base_dir = Path("./isl_datasets/INCLUDE")
    videos_dir = base_dir / "videos"
    annotations_dir = base_dir / "annotations"
    labels_dir = base_dir / "labels" 
    metadata_dir = base_dir / "metadata"
    
    # Create directories
    for directory in [annotations_dir, labels_dir, metadata_dir]:
        directory.mkdir(exist_ok=True)
        print(f"✅ Created: {directory.name}/")
    
    # Create gesture mapping file
    gesture_mapping_file = metadata_dir / "gesture_mapping.json"
    with open(gesture_mapping_file, 'w') as f:
        json.dump(CUSTOM_ISL_GESTURES, f, indent=2, ensure_ascii=False)
    print(f"✅ Created: gesture_mapping.json")
    
    # Create dataset info
    dataset_info = {
        "name": "Custom_ISL_Dataset",
        "description": "Custom ISL gestures - Hello, How are you, Alright, Good Morning, Good Afternoon",
        "total_gestures": len(CUSTOM_ISL_GESTURES),
        "gesture_list": [info["english"] for info in CUSTOM_ISL_GESTURES.values()],
        "created_date": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
        "data_format": "mp4/avi videos",
        "target_fps": 30,
        "recommended_duration": "3-5 seconds per gesture"
    }
    
    dataset_info_file = metadata_dir / "dataset_info.json"
    with open(dataset_info_file, 'w') as f:
        json.dump(dataset_info, f, indent=2, ensure_ascii=False)
    print(f"✅ Created: dataset_info.json")
    
    # Scan videos and create labels
    print(f"\n🔍 Scanning videos for label creation...")
    
    labels_data = []
    total_videos = 0
    
    # Look for gesture folders
    gesture_folders = [d for d in videos_dir.iterdir() if d.is_dir() and d.name.startswith("gesture_")]
    
    for folder in gesture_folders:
        # Extract gesture ID from folder name
        try:
            gesture_id = int(folder.name.split("_")[1])
        except (IndexError, ValueError):
            print(f"⚠️ Skipping folder with invalid format: {folder.name}")
            continue
        
        # Find video files
        video_files = list(folder.glob("*.mp4")) + list(folder.glob("*.avi"))
        
        for video_file in video_files:
            # Get video info
            video_info = get_video_info(video_file)
            
            label_entry = {
                "video_path": str(video_file.relative_to(base_dir)),
                "gesture_id": gesture_id,
                "gesture_name": CUSTOM_ISL_GESTURES[gesture_id]["english"],
                "duration": video_info["duration"],
                "fps": video_info["fps"],
                "width": video_info["width"],
                "height": video_info["height"],
                "valid": video_info["valid"]
            }
            
            labels_data.append(label_entry)
            total_videos += 1
        
        print(f"   📁 {folder.name}: {len(video_files)} videos")
    
    # Save labels file
    labels_file = labels_dir / "video_labels.json"
    with open(labels_file, 'w') as f:
        json.dump(labels_data, f, indent=2, ensure_ascii=False)
    print(f"✅ Created: video_labels.json ({total_videos} videos)")
    
    # Create training split suggestions
    create_train_split_file(labels_data, metadata_dir)
    
    return True

def get_video_info(video_path):
    """Get information about a video file"""
    try:
        cap = cv2.VideoCapture(str(video_path))
        
        if not cap.isOpened():
            return {"duration": 0, "fps": 0, "width": 0, "height": 0, "valid": False}
        
        fps = cap.get(cv2.CAP_PROP_FPS)
        frame_count = cap.get(cv2.CAP_PROP_FRAME_COUNT)
        width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
        
        duration = frame_count / fps if fps > 0 else 0
        
        cap.release()
        
        return {
            "duration": round(duration, 2),
            "fps": round(fps, 2),
            "width": width,
            "height": height,
            "valid": duration > 0.5  # At least 0.5 seconds
        }
        
    except Exception as e:
        print(f"⚠️ Error reading {video_path}: {e}")
        return {"duration": 0, "fps": 0, "width": 0, "height": 0, "valid": False}

def create_train_split_file(labels_data, metadata_dir):
    """Create training split recommendations"""
    
    # Count videos per gesture
    gesture_counts = {}
    for label in labels_data:
        gesture_id = label["gesture_id"]
        if gesture_id not in gesture_counts:
            gesture_counts[gesture_id] = []
        gesture_counts[gesture_id].append(label["video_path"])
    
    # Create split recommendations
    split_info = {
        "total_videos": len(labels_data),
        "total_gestures": len(gesture_counts),
        "videos_per_gesture": {str(k): len(v) for k, v in gesture_counts.items()},
        "recommended_split": {
            "train": 0.7,
            "validation": 0.15,
            "test": 0.15
        },
        "minimum_videos_needed": {
            "per_gesture": 10,
            "for_training": 7,
            "for_validation": 2, 
            "for_test": 2
        }
    }
    
    # Check if we have enough data
    min_videos = min(len(videos) for videos in gesture_counts.values()) if gesture_counts else 0
    split_info["ready_for_training"] = min_videos >= 10
    split_info["current_min_videos_per_gesture"] = min_videos
    
    split_file = metadata_dir / "training_split_info.json"
    with open(split_file, 'w') as f:
        json.dump(split_info, f, indent=2)
    
    print(f"✅ Created: training_split_info.json")
    
    if split_info["ready_for_training"]:
        print("✅ Dataset ready for training!")
    else:
        print(f"⚠️ Need more videos: minimum {min_videos}, recommended 10+ per gesture")

def create_step_by_step_guide():
    """Create a step-by-step guide for organizing the dataset"""
    
    guide = """
🎯 STEP-BY-STEP DATASET ORGANIZATION GUIDE

1. ORGANIZE YOUR VIDEOS:
   Move videos from 'greetings' folder to specific gesture folders:
   
   📁 videos/
   ├── gesture_0_hello/
   │   ├── hello_001.mp4
   │   ├── hello_002.mp4
   │   └── hello_003.mp4
   │
   ├── gesture_1_how_are_you/
   │   ├── how_are_you_001.mp4
   │   └── how_are_you_002.mp4
   │
   ├── gesture_2_alright/
   │   ├── alright_001.mp4
   │   └── alright_002.mp4
   │
   ├── gesture_3_good_morning/
   │   ├── good_morning_001.mp4
   │   └── good_morning_002.mp4
   │
   └── gesture_4_good_afternoon/
       ├── good_afternoon_001.mp4
       └── good_afternoon_002.mp4

2. MINIMUM REQUIREMENTS:
   - At least 10 videos per gesture
   - Videos should be 3-5 seconds each
   - Clear visibility of hands and face
   - Consistent lighting

3. RECOMMENDED:
   - 15-20 videos per gesture for better accuracy
   - Multiple people performing same gesture
   - Different backgrounds/lighting conditions

4. AFTER ORGANIZING:
   - Run this script again to create labels
   - Use "Train Model" in your Streamlit app
   - Select "INCLUDE" dataset for training

5. FILE NAMING CONVENTION:
   - [gesture_name]_[number].mp4
   - Example: hello_001.mp4, hello_002.mp4
   - Or: participant01_hello_001.mp4
"""
    
    print(guide)
    return guide

def main():
    """Main execution"""
    
    print("🚀 ISL CUSTOM DATASET ORGANIZER")
    print("=" * 60)
    print("This will organize your custom ISL gestures for training")
    print()
    
    # Step 1: Organize dataset structure
    success = organize_custom_isl_dataset()
    
    if success:
        # Step 2: Create annotations and labels
        create_annotations_and_labels()
        
        print("\n" + "=" * 60)
        print("✅ DATASET ORGANIZATION COMPLETED!")
        print("=" * 60)
        
        # Step 3: Show next steps
        create_step_by_step_guide()
        
        print("\n🎯 NEXT STEPS:")
        print("1. Organize your videos into gesture-specific folders (see guide above)")
        print("2. Ensure at least 10 videos per gesture")
        print("3. Run your Streamlit app: streamlit run your_app.py")
        print("4. Go to 'Train Model' → Select 'INCLUDE' → Click 'Start Training'")
        print("\n🚀 Your enhanced ISL model will be ready to train!")
        
    else:
        print("\n❌ Please check your dataset structure and try again")

if __name__ == "__main__":
    main()