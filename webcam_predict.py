import cv2
import numpy as np
import tensorflow as tf
from tensorflow.keras.models import load_model
import os
import time
import threading
from collections import deque
import warnings
warnings.filterwarnings('ignore')

print("Advanced Traffic Sign Recognition - Real-time Webcam")
print("="*60)

class RealTimeTrafficSignRecognizer:
    def __init__(self, model_path='final_traffic_sign_model.h5', confidence_threshold=0.7):
        self.model_path = model_path
        self.confidence_threshold = confidence_threshold
        self.model = None
        self.class_names = []
        self.img_size = (128, 128)  # Updated to match our trained model
        self.prediction_history = deque(maxlen=10)  # Store last 10 predictions
        self.current_prediction = None
        self.current_confidence = 0
        self.is_running = False
        
        # Load model and class names
        self.load_model_and_classes()
        
    def load_model_and_classes(self):
        """Load model and class names"""
        print(f"Loading model: {self.model_path}")
        
        # Try different model paths
        possible_models = [
            self.model_path,
            'final_traffic_sign_model.h5',
            'traffic_sign_fold1_best.h5'
        ]
        
        loaded = False
        for model_file in possible_models:
            if os.path.exists(model_file):
                try:
                    self.model = load_model(model_file, compile=False)
                    self.model_path = model_file
                    print(f"Successfully loaded model: {model_file}")
                    
                    # Get input shape
                    if hasattr(self.model, 'input_shape') and self.model.input_shape:
                        self.img_size = self.model.input_shape[1:3]
                    print(f"Model input size: {self.img_size}")
                    loaded = True
                    break
                except Exception as e:
                    print(f"Failed to load {model_file}: {e}")
                    continue
        
        if not loaded:
            raise FileNotFoundError("No valid model found! Please train first.")
        
        # Try to load class names from class_names.npy
        try:
            if os.path.exists('class_names.npy'):
                class_names_array = np.load('class_names.npy', allow_pickle=True)
                # Convert numpy array to list
                if isinstance(class_names_array, np.ndarray):
                    self.class_names = class_names_array.tolist()
                else:
                    self.class_names = class_names_array
                print(f"Loaded {len(self.class_names)} classes from class_names.npy: {self.class_names}")
        except Exception as e:
            print(f"Could not load class names from npy: {e}")
            self.class_names = []
        
        # If still no class names, try to get from model or dataset
        if not self.class_names or len(self.class_names) == 0:
            # Try to get from model output shape
            if hasattr(self.model, 'output_shape'):
                num_classes = self.model.output_shape[-1]
                self.class_names = [f'Class_{i}' for i in range(num_classes)]
                print(f"Created {num_classes} generic class names")
            
            # Try to get from dataset directory
            elif os.path.exists('dataset/raw_images'):
                self.class_names = sorted([d for d in os.listdir('dataset/raw_images') 
                                         if os.path.isdir(os.path.join('dataset/raw_images', d))])
                print(f"Loaded {len(self.class_names)} classes from dataset: {self.class_names}")
            else:
                # Default fallback
                self.class_names = ['Stop', 'Speed_Limit_50', 'Yield']
                print(f"Using default class names: {self.class_names}")
        
        print(f"Number of classes: {len(self.class_names)}")
        print(f"Confidence threshold: {self.confidence_threshold}")
    
    def advanced_preprocessing(self, image):
        """Advanced preprocessing matching training - ENSURES 3 CHANNELS"""
        # Ensure image has 3 channels
        if len(image.shape) == 2:  # Grayscale image
            image = cv2.cvtColor(image, cv2.COLOR_GRAY2BGR)
        elif image.shape[2] == 4:  # RGBA image
            image = cv2.cvtColor(image, cv2.COLOR_RGBA2BGR)
        
        # Convert BGR to RGB (OpenCV uses BGR by default)
        img_rgb = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
        
        # Resize to model input size
        img_resized = cv2.resize(img_rgb, self.img_size)
        
        # Apply simple contrast enhancement (matching training)
        img_enhanced = cv2.convertScaleAbs(img_resized, alpha=1.2, beta=10)
        
        # Normalize to [0, 1]
        img_normalized = img_enhanced.astype(np.float32) / 255.0
        
        # Apply ImageNet normalization
        mean = np.array([0.485, 0.456, 0.406])
        std = np.array([0.229, 0.224, 0.225])
        img_normalized = (img_normalized - mean) / std
        
        return img_normalized, img_resized
    
    def predict_frame(self, frame):
        """Predict traffic sign from frame"""
        try:
            # Preprocess (ensures 3 channels)
            img_normalized, img_resized = self.advanced_preprocessing(frame)
            img_input = np.expand_dims(img_normalized, axis=0)
            
            # Predict
            predictions = self.model.predict(img_input, verbose=0)[0]
            predicted_idx = np.argmax(predictions)
            confidence = predictions[predicted_idx]
            
            # Apply confidence threshold
            if confidence < self.confidence_threshold:
                return "Unknown", 0, predictions, img_resized
            
            # Get class name
            if predicted_idx < len(self.class_names):
                predicted_class = self.class_names[predicted_idx]
            else:
                predicted_class = f"Class_{predicted_idx}"
            
            # Add to history
            self.prediction_history.append((predicted_class, confidence))
            
            # Apply temporal smoothing (mode of last N predictions)
            if len(self.prediction_history) >= 5:
                recent_preds = [p[0] for p in list(self.prediction_history)[-5:]]
                smoothed_pred = max(set(recent_preds), key=recent_preds.count)
                
                # Only update if we have consistency
                if recent_preds.count(smoothed_pred) >= 3:
                    predicted_class = smoothed_pred
                    # Recalculate confidence as average
                    smoothed_confs = [p[1] for p in list(self.prediction_history)[-5:] 
                                    if p[0] == smoothed_pred]
                    confidence = np.mean(smoothed_confs) if smoothed_confs else confidence
            
            self.current_prediction = predicted_class
            self.current_confidence = confidence
            
            return predicted_class, confidence, predictions, img_resized
            
        except Exception as e:
            print(f"Prediction error: {e}")
            return None, 0, None, None
    
    def draw_detection_ui(self, frame, roi, prediction, confidence):
        """Draw detection UI on frame"""
        height, width = frame.shape[:2]
        
        # Draw ROI rectangle
        box_size = min(400, width - 100, height - 100)
        x1 = (width - box_size) // 2
        y1 = (height - box_size) // 2
        x2 = x1 + box_size
        y2 = y1 + box_size
        
        # Draw ROI
        cv2.rectangle(frame, (x1, y1), (x2, y2), (0, 255, 0), 3)
        cv2.putText(frame, "Detection Area", (x1, y1 - 10), 
                   cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 0), 2)
        
        # Draw prediction
        if prediction and prediction != "Unknown":
            # Draw background for text
            text = f"{prediction} ({confidence:.1%})"
            text_size = cv2.getTextSize(text, cv2.FONT_HERSHEY_SIMPLEX, 1.2, 3)[0]
            text_x = x1
            text_y = y2 + 50
            
            # Draw rectangle background
            cv2.rectangle(frame, 
                         (text_x - 10, text_y - text_size[1] - 10),
                         (text_x + text_size[0] + 10, text_y + 10),
                         (0, 0, 0), -1)
            
            # Draw prediction text
            color = (0, 255, 0) if confidence > 0.85 else (0, 255, 255)
            cv2.putText(frame, text, (text_x, text_y), 
                       cv2.FONT_HERSHEY_SIMPLEX, 1.2, color, 3)
            
            # Draw confidence bar
            bar_width = 300
            bar_height = 20
            bar_x = x1
            bar_y = y2 + 80
            
            # Background
            cv2.rectangle(frame, (bar_x, bar_y), 
                         (bar_x + bar_width, bar_y + bar_height),
                         (100, 100, 100), -1)
            
            # Fill based on confidence
            fill_width = int(bar_width * confidence)
            fill_color = (0, 255, 0) if confidence > 0.85 else (0, 200, 255) if confidence > 0.7 else (0, 165, 255)
            cv2.rectangle(frame, (bar_x, bar_y), 
                         (bar_x + fill_width, bar_y + bar_height),
                         fill_color, -1)
            
            # Border
            cv2.rectangle(frame, (bar_x, bar_y), 
                         (bar_x + bar_width, bar_y + bar_height),
                         (255, 255, 255), 2)
            
            # Confidence text
            conf_text = f"Confidence: {confidence:.1%}"
            cv2.putText(frame, conf_text, (bar_x, bar_y + bar_height + 25),
                       cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2)
        
        # Draw instructions
        instructions = [
            "Instructions:",
            "1. Place traffic sign in green detection area",
            "2. System will auto-detect (no key press needed)",
            "3. Press 's' to save current frame",
            "4. Press 'r' to reset predictions",
            "5. Press 't' to toggle threshold (0.7/0.85)",
            "6. Press 'd' for debug info",
            "7. Press 'q' to quit"
        ]
        
        for i, line in enumerate(instructions):
            cv2.putText(frame, line, (10, 30 + i*30),
                       cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2)
        
        # Draw stats
        model_name = os.path.basename(self.model_path)
        stats_text = f"Model: {model_name} | Classes: {len(self.class_names)} | Input: {self.img_size[0]}x{self.img_size[1]}"
        cv2.putText(frame, stats_text, (width - 500, 30),
                   cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2)
        
        # Show current threshold
        threshold_text = f"Threshold: {self.confidence_threshold}"
        cv2.putText(frame, threshold_text, (width - 200, height - 30),
                   cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2)
        
        return frame
    
    def process_frame(self, frame):
        """Process single frame"""
        height, width = frame.shape[:2]
        box_size = min(400, width - 100, height - 100)
        x1 = (width - box_size) // 2
        y1 = (height - box_size) // 2
        x2 = x1 + box_size
        y2 = y1 + box_size
        
        # Extract ROI
        if y2 > y1 and x2 > x1:
            roi = frame[y1:y2, x1:x2]
        else:
            roi = frame
        
        # Predict
        prediction, confidence, all_probs, processed_img = self.predict_frame(roi)
        
        # Draw UI
        frame = self.draw_detection_ui(frame, roi, prediction, confidence)
        
        # Show probabilities in console for debugging (optional)
        if all_probs is not None and confidence > 0.5:
            # Show top 3 predictions
            top_indices = np.argsort(all_probs)[-3:][::-1]
            print(f"\rTop: ", end="")
            for idx in top_indices:
                class_name = self.class_names[idx] if idx < len(self.class_names) else f"Class_{idx}"
                prob = all_probs[idx]
                print(f"{class_name}: {prob:.3f}  ", end="")
        
        return frame, prediction, confidence, processed_img
    
    def run_webcam(self):
        """Main webcam loop"""
        cap = cv2.VideoCapture(0)
        if not cap.isOpened():
            print("Error: Cannot open webcam!")
            return
        
        # Set camera properties
        cap.set(cv2.CAP_PROP_FRAME_WIDTH, 1280)
        cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 720)
        cap.set(cv2.CAP_PROP_FPS, 30)
        
        print("\n" + "="*60)
        print("Starting webcam...")
        print("Camera resolution: 1280x720")
        print(f"Model: {os.path.basename(self.model_path)}")
        print(f"Classes: {', '.join(self.class_names)}")
        print("="*60)
        print("\nControls:")
        print("  'q' - Quit")
        print("  's' - Save current frame")
        print("  'r' - Reset predictions")
        print("  't' - Toggle confidence threshold (0.7/0.85)")
        print("  'd' - Show debug information")
        print("="*60)
        
        self.is_running = True
        last_prediction_time = time.time()
        prediction_interval = 0.3  # Predict every 0.3 seconds
        
        # Create directory for saved frames
        os.makedirs('saved_detections', exist_ok=True)
        
        frame_count = 0
        start_time = time.time()
        
        while self.is_running:
            ret, frame = cap.read()
            if not ret:
                print("Error: Cannot read frame!")
                break
            
            frame_count += 1
            
            # Process frame at intervals
            current_time = time.time()
            if current_time - last_prediction_time > prediction_interval:
                processed_frame, pred, conf, proc_img = self.process_frame(frame)
                last_prediction_time = current_time
            else:
                processed_frame = self.draw_detection_ui(frame, None, 
                                                        self.current_prediction, 
                                                        self.current_confidence)
            
            # Calculate and display FPS
            if frame_count % 30 == 0:
                elapsed = time.time() - start_time
                fps = frame_count / elapsed
                fps_text = f"FPS: {fps:.1f}"
                cv2.putText(processed_frame, fps_text, (10, processed_frame.shape[0] - 10),
                           cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 0), 2)
            
            # Show frame
            cv2.imshow('Traffic Sign Recognition - Real Time', processed_frame)
            
            # Handle keyboard input
            key = cv2.waitKey(1) & 0xFF
            
            if key == ord('q'):  # Quit
                break
                
            elif key == ord('s'):  # Save current frame
                timestamp = time.strftime("%Y%m%d_%H%M%S")
                filename = f"saved_detections/detection_{timestamp}.jpg"
                cv2.imwrite(filename, processed_frame)
                
                # Also save ROI
                height, width = processed_frame.shape[:2]
                box_size = min(400, width - 100, height - 100)
                x1 = (width - box_size) // 2
                y1 = (height - box_size) // 2
                x2 = x1 + box_size
                y2 = y1 + box_size
                
                if x2 > x1 and y2 > y1:
                    roi = processed_frame[y1:y2, x1:x2]
                    roi_filename = f"saved_detections/roi_{timestamp}.jpg"
                    cv2.imwrite(roi_filename, roi)
                
                print(f"\n✓ Frame saved: {filename}")
                
                # Show saved message on screen
                cv2.putText(processed_frame, "FRAME SAVED!", (width//2 - 150, height//2),
                           cv2.FONT_HERSHEY_SIMPLEX, 1.5, (0, 255, 0), 3)
                cv2.imshow('Traffic Sign Recognition - Real Time', processed_frame)
                cv2.waitKey(300)
                
            elif key == ord('r'):  # Reset predictions
                self.prediction_history.clear()
                self.current_prediction = None
                self.current_confidence = 0
                print("\n✓ Predictions reset!")
                
            elif key == ord('t'):  # Toggle threshold
                if self.confidence_threshold == 0.7:
                    self.confidence_threshold = 0.85
                elif self.confidence_threshold == 0.85:
                    self.confidence_threshold = 0.7
                print(f"\n✓ Confidence threshold: {self.confidence_threshold}")
                
            elif key == ord('d'):  # Debug info
                print(f"\n" + "="*40)
                print("DEBUG INFORMATION")
                print("="*40)
                print(f"Model: {os.path.basename(self.model_path)}")
                print(f"Input shape: {self.img_size}")
                print(f"Number of classes: {len(self.class_names)}")
                print(f"Classes: {self.class_names}")
                print(f"Current prediction: {self.current_prediction}")
                print(f"Current confidence: {self.current_confidence}")
                print(f"Prediction history: {len(self.prediction_history)} entries")
                print("="*40)
        
        # Calculate final stats
        elapsed = time.time() - start_time
        fps = frame_count / elapsed if elapsed > 0 else 0
        
        cap.release()
        cv2.destroyAllWindows()
        self.is_running = False
        
        print("\n" + "="*60)
        print("Webcam stopped.")
        print(f"Total frames processed: {frame_count}")
        print(f"Average FPS: {fps:.1f}")
        print(f"Session duration: {elapsed:.1f} seconds")
        print("="*60)

def main():
    """Main function"""
    print("Initializing Advanced Traffic Sign Recognition System...")
    
    try:
        # Create recognizer
        recognizer = RealTimeTrafficSignRecognizer(
            model_path='final_traffic_sign_model.h5',
            confidence_threshold=0.7
        )
        
        # Run webcam
        recognizer.run_webcam()
        
    except Exception as e:
        print(f"\nError: {e}")
        
        # Check if we need to train first
        print("\nChecking for trained model...")
        if not os.path.exists('final_traffic_sign_model.h5'):
            print("\nNo trained model found!")
            print("Please run training first using:")
            print("python Traffic_sign_Reco.py")
            print("\nThis will create 'final_traffic_sign_model.h5'")
        else:
            print("\nModel exists but failed to load. Possible issues:")
            print("1. Model file might be corrupted")
            print("2. TensorFlow/Keras version mismatch")
            print("3. Missing dependencies")
            print("\nTry retraining the model:")

if __name__ == "__main__":
    # Set environment variable to disable oneDNN warnings
    os.environ['TF_ENABLE_ONEDNN_OPTS'] = '0'
    main()