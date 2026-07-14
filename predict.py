# predict.py
"""
Command-Line Prediction Script for Traffic Signs & Lights
---------------------------------------------------------
Loads the trained CNN model and runs OpenCV HSV color filters to detect
both traffic signs and traffic light states from a single input image.
Filters light signals based on a 65% confidence threshold.

Usage:
    python predict.py <path_to_image>
"""

import os
import sys
import numpy as np
import cv2
import tensorflow as tf

# Import class mappings
from classes import get_class_name

MODEL_PATH = "traffic_sign_model.h5"

def analyze_traffic_light(img_rgb):
    """
    Checks if a traffic light color signal is present in the image.
    Returns: label, confidence score, total pixels detected.
    """
    hsv = cv2.cvtColor(img_rgb, cv2.COLOR_RGB2HSV)
    
    # Red boundary (Hue 0-15 and 160-180)
    lower_red1 = np.array([0, 40, 50])
    upper_red1 = np.array([15, 255, 255])
    lower_red2 = np.array([160, 40, 50])
    upper_red2 = np.array([180, 255, 255])
    mask_red = cv2.inRange(hsv, lower_red1, upper_red1) + cv2.inRange(hsv, lower_red2, upper_red2)
    
    # Yellow boundary (Hue 16-30)
    lower_yellow = np.array([16, 40, 50])
    upper_yellow = np.array([30, 255, 255])
    mask_yellow = cv2.inRange(hsv, lower_yellow, upper_yellow)
    
    # Green boundary (Hue 31-90)
    lower_green = np.array([31, 40, 50])
    upper_green = np.array([90, 255, 255])
    mask_green = cv2.inRange(hsv, lower_green, upper_green)
    
    # Count pixels
    r_pix = cv2.countNonZero(mask_red)
    y_pix = cv2.countNonZero(mask_yellow)
    g_pix = cv2.countNonZero(mask_green)
    
    total = r_pix + y_pix + g_pix
    if total < 100:  # Threshold to ensure a light bulb is present
        return None, 0.0, 0
        
    confs = [r_pix/total, y_pix/total, g_pix/total]
    max_idx = np.argmax(confs)
    max_conf = confs[max_idx] * 100
    
    # Apply 65% check
    if max_conf < 65.0:
        return "Unsure (Low Confidence)", max_conf, total
        
    labels = ["RED (STOP)", "YELLOW (GET READY / SLOW DOWN)", "GREEN (GO)"]
    return labels[max_idx], max_conf, total

def predict_image(image_path):
    # 1. Validate image path
    if not os.path.exists(image_path):
        print(f"\n[!] Error: Image file '{image_path}' does not exist.")
        return

    # Load image (RGB)
    img_bgr = cv2.imread(image_path)
    if img_bgr is None:
        print("[!] Error: Could not read image file. Ensure it is a valid PNG/JPG/JPEG.")
        return
    img_rgb = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2RGB)

    print("\n" + "="*60)
    print("                 SMART TRAFFIC VISION ANALYSIS")
    print("="*60)
    print(f"  Image Path:        {os.path.basename(image_path)}")
    print("-"*60)

    # --- Mode 1: OpenCV Traffic Light Detection ---
    light_label, light_conf, pixel_count = analyze_traffic_light(img_rgb)
    if light_label:
        print("  🚦 TRAFFIC LIGHT ANALYSIS (OpenCV HSV):")
        if "RED" in light_label:
            print(f"    State Detected:  \033[91m{light_label}\033[0m")
        elif "YELLOW" in light_label:
            print(f"    State Detected:  \033[93m{light_label}\033[0m")
        elif "GREEN" in light_label:
            print(f"    State Detected:  \033[92m{light_label}\033[0m")
        else:
            print(f"    State Detected:  \033[90m{light_label}\033[0m") # Gray for Unsure
        print(f"    Color Match Conf: {light_conf:.2f}%")
        print(f"    Signal Pixels:   {pixel_count} active pixels")
    else:
        print("  🚦 TRAFFIC LIGHT ANALYSIS (OpenCV HSV):")
        print("    No active traffic light color signal detected.")

    print("-"*60)

    # --- Mode 2: CNN Traffic Sign Classification ---
    if not os.path.exists(MODEL_PATH):
        print("  🛑 TRAFFIC SIGN ANALYSIS (CNN):")
        print(f"    CNN Model file '{MODEL_PATH}' not found. Run 'train.py' first.")
    else:
        try:
            # Load the model
            model = tf.keras.models.load_model(MODEL_PATH)
            
            # Preprocess
            img_resized = cv2.resize(img_rgb, (30, 30))
            img_normalized = img_resized / 255.0
            img_batch = np.expand_dims(img_normalized, axis=0)

            # Predict
            predictions = model.predict(img_batch, verbose=0)[0]
            predicted_class = np.argmax(predictions)
            confidence = predictions[predicted_class] * 100
            sign_name = get_class_name(predicted_class)

            print("  🛑 TRAFFIC SIGN ANALYSIS (CNN):")
            print(f"    Predicted Class: {predicted_class}")
            print(f"    Sign Description: \033[94m{sign_name}\033[0m")
            print(f"    CNN Confidence:   {confidence:.2f}%")

        except Exception as e:
            print(f"    [!] Error running CNN inference: {e}")
            
    print("="*60 + "\n")

if __name__ == "__main__":
    # Check command-line arguments
    if len(sys.argv) > 1:
        img_path = sys.argv[1]
        predict_image(img_path)
    else:
        print("="*60)
        print("        TRAFFIC VISION SYSTEM - CLI PREDICTION")
        print("="*60)
        print("Usage: python predict.py <path_to_image>")
        print("-"*60)
        # Interactive fallback
        img_path = input("Enter path to image: ").strip()
        if img_path:
            img_path = img_path.strip("'\"")
            predict_image(img_path)
        else:
            print("[!] No image path entered. Exiting.")
