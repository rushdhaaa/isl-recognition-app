import cv2
import numpy as np
import mediapipe as mp
import tensorflow as tf
from pathlib import Path

class ISLTester:
    def __init__(self, model_path="isl_datasets/INCLUDE/trained_model.h5"):
        # Load trained model
        self.model = tf.keras.models.load_model(model_path)
        print(f"✅ Model loaded from: {model_path}")
        
        # Initialize MediaPipe
        self.mp_hands = mp.solutions.hands
        self.mp_pose = mp.solutions.pose
        
        self.hands = self.mp_hands.Hands(
            static_image_mode=False,
            max_num_hands=2,
            min_detection_confidence=0.7,
            min_tracking_confidence=0.5
        )
        
        self.pose = self.mp_pose.Pose(
            static_image_mode=False,
            min_detection_confidence=0.7,
            min_tracking_confidence=0.5
        )
        
        # Feature dimensions (same as training)
        self.HAND_LANDMARKS = 21 * 3
        self.POSE_LANDMARKS = 33 * 3
        self.TOTAL_FEATURES = (self.HAND_LANDMARKS * 2) + self.POSE_LANDMARKS
        
        # Gesture labels (based on your training - only 2 classes detected)
        self.gesture_labels = {
            0: "Hello",
            1: "How are you"
        }
    
    def extract_landmarks(self, frame):
        """Extract landmarks (same as training)"""
        try:
            rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            features = np.zeros(self.TOTAL_FEATURES)
            
            # Extract hand landmarks
            hand_results = self.hands.process(rgb_frame)
            if hand_results.multi_hand_landmarks:
                for idx, hand_landmarks in enumerate(hand_results.multi_hand_landmarks):
                    if idx < 2:
                        start_idx = idx * self.HAND_LANDMARKS
                        for i, landmark in enumerate(hand_landmarks.landmark):
                            if i < 21:
                                base_idx = start_idx + (i * 3)
                                features[base_idx] = landmark.x
                                features[base_idx + 1] = landmark.y
                                features[base_idx + 2] = landmark.z
            
            # Extract pose landmarks
            pose_results = self.pose.process(rgb_frame)
            if pose_results.pose_landmarks:
                pose_start_idx = self.HAND_LANDMARKS * 2
                for i, landmark in enumerate(pose_results.pose_landmarks.landmark):
                    if i < 33:
                        base_idx = pose_start_idx + (i * 3)
                        features[base_idx] = landmark.x
                        features[base_idx + 1] = landmark.y
                        features[base_idx + 2] = landmark.z
            
            return features
            
        except Exception as e:
            print(f"Error extracting landmarks: {e}")
            return np.zeros(self.TOTAL_FEATURES)
    
    def test_video(self, video_path, max_frames=30):
        """Test a single video"""
        print(f"\n🎬 Testing: {video_path}")
        
        cap = cv2.VideoCapture(str(video_path))
        if not cap.isOpened():
            print(f"❌ Cannot open video: {video_path}")
            return
        
        sequence = []
        frames_processed = 0
        
        while frames_processed < max_frames:
            ret, frame = cap.read()
            if not ret:
                break
            
            landmarks = self.extract_landmarks(frame)
            sequence.append(landmarks)
            frames_processed += 1
        
        cap.release()
        
        # Pad sequence if needed
        sequence = np.array(sequence)
        if len(sequence) < max_frames:
            padding = np.zeros((max_frames - len(sequence), self.TOTAL_FEATURES))
            sequence = np.vstack([sequence, padding])
        elif len(sequence) > max_frames:
            sequence = sequence[:max_frames]
        
        # Predict
        sequence = sequence.reshape(1, max_frames, self.TOTAL_FEATURES)
        prediction = self.model.predict(sequence, verbose=0)
        predicted_class = np.argmax(prediction[0])
        confidence = prediction[0][predicted_class]
        
        # Get gesture name
        gesture_name = self.gesture_labels.get(predicted_class, "Unknown")
        
        print(f"📊 Prediction: {gesture_name}")
        print(f"📊 Confidence: {confidence:.3f}")
        print(f"📊 Raw prediction: {prediction[0]}")
        
        return gesture_name, confidence
    
    def test_sample_videos(self):
        """Test some sample videos from your dataset"""
        print("🧪 Testing sample videos from your dataset...")
        
        # Test a few videos from different gestures
        test_videos = [
            "isl_datasets/INCLUDE/videos/gesture_0_hello/hello_001.mp4.MOV",
            "isl_datasets/INCLUDE/videos/gesture_0_hello/hello_002.mp4.MOV",
            "isl_datasets/INCLUDE/videos/gesture_1_how_are_you/how_are_you_001.mp4.MOV",
            "isl_datasets/INCLUDE/videos/gesture_1_how_are_you/how_are_you_002.mp4.MOV",
        ]
        
        results = []
        
        for video_path in test_videos:
            video_path = Path(video_path)
            if video_path.exists():
                gesture_name, confidence = self.test_video(video_path)
                results.append((video_path.name, gesture_name, confidence))
            else:
                print(f"❌ Video not found: {video_path}")
        
        # Summary
        print(f"\n📋 TEST SUMMARY:")
        print("=" * 60)
        for video_name, prediction, confidence in results:
            print(f"🎬 {video_name}")
            print(f"   Prediction: {prediction} (confidence: {confidence:.3f})")
        
        return results

def main():
    print("🧪 ISL Model Testing")
    print("=" * 60)
    
    # Check if model exists
    model_path = "isl_datasets/INCLUDE/trained_model.h5"
    if not Path(model_path).exists():
        print(f"❌ Model not found at: {model_path}")
        print("Run train_fixed.py first to train the model.")
        return
    
    # Initialize tester
    tester = ISLTester(model_path)
    
    # Test sample videos
    results = tester.test_sample_videos()
    
    print(f"\n✅ Testing completed!")
    print(f"Your model can recognize {len(tester.gesture_labels)} gestures:")
    for id, name in tester.gesture_labels.items():
        print(f"  - Class {id}: {name}")

if __name__ == "__main__":
    main()