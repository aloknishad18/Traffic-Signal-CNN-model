# app.py
"""
Premium Streamlit Web Application for Traffic Sign & Light Recognition
---------------------------------------------------------------------
Provides a dual-mode interface:
1. Traffic Signs: Classifies 43 classes of signs using the trained CNN.
2. Traffic Lights: Detects Red (STOP), Yellow (GET READY), and Green (GO)
   using OpenCV HSV color space masking. Filters signals based on a 65%
   confidence threshold.

Run using: streamlit run app.py
"""

import os
import numpy as np
import streamlit as st
import cv2
from PIL import Image
import tensorflow as tf

# Import class mappings
from classes import get_class_name, CLASSES

# Set page configuration
st.set_page_config(
    page_title="AI Smart Traffic Vision System",
    page_icon="🚦",
    layout="centered",
    initial_sidebar_state="collapsed"
)

# Premium Custom CSS for Aesthetics
st.markdown("""
<style>
    /* Google Fonts */
    @import url('https://fonts.googleapis.com/css2?family=Outfit:wght@300;400;600;800&family=Space+Grotesk:wght@400;700&display=swap');
    
    html, body, [class*="css"] {
        font-family: 'Outfit', sans-serif;
    }
    
    h1, h2, h3 {
        font-family: 'Space Grotesk', sans-serif;
        color: #ffffff;
        font-weight: 700;
    }
    
    /* Main Background & Glassmorphic Container */
    .stApp {
        background: linear-gradient(135deg, #0f172a 0%, #1e1b4b 50%, #020617 100%);
    }
    
    /* Sleek card containers */
    .prediction-card {
        background: rgba(255, 255, 255, 0.05);
        backdrop-filter: blur(12px);
        border: 1px solid rgba(255, 255, 255, 0.1);
        border-radius: 16px;
        padding: 24px;
        box-shadow: 0 8px 32px 0 rgba(0, 0, 0, 0.37);
        text-align: center;
        margin-top: 15px;
    }
    
    .status-warning {
        background-color: rgba(239, 68, 68, 0.15);
        color: #f87171;
        border: 1px solid rgba(239, 68, 68, 0.3);
        border-radius: 10px;
        padding: 15px;
        margin-bottom: 20px;
    }
    
    .status-success {
        background-color: rgba(16, 185, 129, 0.15);
        color: #34d399;
        border: 1px solid rgba(16, 185, 129, 0.3);
        border-radius: 10px;
        padding: 15px;
        margin-bottom: 20px;
    }

    .prediction-title {
        font-size: 1.4rem;
        font-weight: 600;
        margin-bottom: 5px;
        color: #818cf8;
    }

    .prediction-class {
        font-size: 2.2rem;
        font-weight: 800;
        line-height: 1.2;
        margin: 10px 0;
        text-shadow: 0 0 10px rgba(255,255,255,0.1);
    }

    .confidence-badge {
        display: inline-block;
        padding: 6px 16px;
        border-radius: 50px;
        font-weight: 600;
        font-size: 1.1rem;
        border: 1px solid rgba(255, 255, 255, 0.2);
    }
</style>
""", unsafe_allow_html=True)

MODEL_PATH = "traffic_sign_model.h5"

@st.cache_resource
def load_trained_model():
    """Caches and loads the TensorFlow/Keras model."""
    if os.path.exists(MODEL_PATH):
        try:
            model = tf.keras.models.load_model(MODEL_PATH)
            return model, None
        except Exception as e:
            return None, f"Error loading model: {e}"
    else:
        return None, "Model file not found"

def detect_traffic_light_state(img_rgb):
    """
    Detects Red, Yellow, or Green traffic light states using HSV color thresholding.
    Applies a 65% confidence barrier.
    """
    # Convert RGB to HSV
    hsv = cv2.cvtColor(img_rgb, cv2.COLOR_RGB2HSV)
    
    # 1. Red Light HSV boundaries
    lower_red1 = np.array([0, 40, 50])
    upper_red1 = np.array([15, 255, 255])
    lower_red2 = np.array([160, 40, 50])
    upper_red2 = np.array([180, 255, 255])
    
    mask_red1 = cv2.inRange(hsv, lower_red1, upper_red1)
    mask_red2 = cv2.inRange(hsv, lower_red2, upper_red2)
    mask_red = mask_red1 + mask_red2
    
    # 2. Yellow/Orange Light HSV boundaries
    lower_yellow = np.array([16, 40, 50])
    upper_yellow = np.array([30, 255, 255])
    mask_yellow = cv2.inRange(hsv, lower_yellow, upper_yellow)
    
    # 3. Green Light HSV boundaries
    lower_green = np.array([31, 40, 50])
    upper_green = np.array([90, 255, 255])
    mask_green = cv2.inRange(hsv, lower_green, upper_green)
    
    # Calculate pixel counts
    red_pixels = cv2.countNonZero(mask_red)
    yellow_pixels = cv2.countNonZero(mask_yellow)
    green_pixels = cv2.countNonZero(mask_green)
    
    total_pixels = red_pixels + yellow_pixels + green_pixels
    
    if total_pixels == 0:
        return "No clear light active", 0.0, [0, 0, 0], [mask_red, mask_yellow, mask_green]
    
    # Calculate confidence percentages
    red_conf = red_pixels / total_pixels
    yellow_conf = yellow_pixels / total_pixels
    green_conf = green_pixels / total_pixels
    
    confs = [red_conf, yellow_conf, green_conf]
    max_idx = np.argmax(confs)
    max_conf = confs[max_idx] * 100
    
    # Apply 65% threshold check
    if max_conf < 65.0:
        return "Unsure (Low Confidence)", max_conf, confs, [mask_red, mask_yellow, mask_green]
    
    if max_idx == 0:
        return "RED (STOP)", max_conf, confs, [mask_red, mask_yellow, mask_green]
    elif max_idx == 1:
        return "YELLOW (GET READY / SLOW DOWN)", max_conf, confs, [mask_red, mask_yellow, mask_green]
    else:
        return "GREEN (GO)", max_conf, confs, [mask_red, mask_yellow, mask_green]

# Header section
st.markdown("<h1 style='text-align: center; margin-bottom: 10px;'>🚦 Smart Traffic Vision System</h1>", unsafe_allow_html=True)
st.markdown("<p style='text-align: center; color: #94a3b8; font-size: 1.1rem;'>A unified AI dashboard for Traffic Sign Classification and Traffic Light State Detection.</p>", unsafe_allow_html=True)
st.markdown("---")

# Load model
model, error_msg = load_trained_model()

if error_msg:
    st.markdown(f"""
    <div class="status-warning">
        <h4>⚠️ CNN Model Not Ready</h4>
        <p>{error_msg}</p>
        <p>Please place <b>archive.zip</b> in the root folder and run training first to unlock sign recognition:</p>
        <code>python train.py</code>
    </div>
    """, unsafe_allow_html=True)
else:
    st.markdown("""
    <div class="status-success">
        <h4>✅ Deep Learning CNN Model Loaded</h4>
        <p>CNN model loaded from <code>traffic_sign_model.h5</code>. All features ready!</p>
    </div>
    """, unsafe_allow_html=True)

# Tabs configuration
tab1, tab2 = st.tabs(["🚦 Traffic Lights (State Detection)", "🛑 Traffic Signs (GTSRB CNN)"])

with tab1:
    st.write("### Detect Traffic Light States (Red, Yellow, Green)")
    st.write("Upload an image of a street traffic light to identify if drivers should **Stop**, **Get Ready**, or **Go**.")
    
    uploaded_light = st.file_uploader(
        "Upload a Traffic Light Image...", 
        type=["png", "jpg", "jpeg"],
        key="light_uploader"
    )
    
    if uploaded_light is not None:
        image = Image.open(uploaded_light)
        img_array = np.array(image.convert('RGB'))
        
        col1, col2 = st.columns([1, 1], gap="large")
        
        with col1:
            st.image(image, caption="Uploaded Image", use_container_width=True)
            
        with col2:
            st.write("#### Computer Vision Analysis")
            state_label, confidence, confs, masks = detect_traffic_light_state(img_array)
            
            # Determine color styling
            if "RED" in state_label:
                card_style = "background-color: rgba(239, 68, 68, 0.15); color: #ef4444; border: 1px solid rgba(239, 68, 68, 0.3);"
                badge_style = "background-color: rgba(239, 68, 68, 0.2); color: #f87171; border: 1px solid rgba(239, 68, 68, 0.3);"
            elif "YELLOW" in state_label:
                card_style = "background-color: rgba(245, 158, 11, 0.15); color: #f59e0b; border: 1px solid rgba(245, 158, 11, 0.3);"
                badge_style = "background-color: rgba(245, 158, 11, 0.2); color: #fbbf24; border: 1px solid rgba(245, 158, 11, 0.3);"
            elif "GREEN" in state_label:
                card_style = "background-color: rgba(16, 185, 129, 0.15); color: #10b981; border: 1px solid rgba(16, 185, 129, 0.3);"
                badge_style = "background-color: rgba(16, 185, 129, 0.2); color: #34d399; border: 1px solid rgba(16, 185, 129, 0.3);"
            else:
                # Gray card style for 'Unsure'
                card_style = "background-color: rgba(148, 163, 184, 0.15); color: #94a3b8; border: 1px solid rgba(148, 163, 184, 0.3);"
                badge_style = "background-color: rgba(148, 163, 184, 0.2); color: #cbd5e1; border: 1px solid rgba(148, 163, 184, 0.3);"
                
            st.markdown(f"""
            <div class="prediction-card" style="{card_style}">
                <div class="prediction-title" style="color: inherit;">Current Active Light</div>
                <div class="prediction-class">{state_label}</div>
                <div class="confidence-badge" style="{badge_style}">Color Match Confidence: {confidence:.2f}%</div>
            </div>
            """, unsafe_allow_html=True)
            
        # Display breakdown
        st.write("#### Color Segmentation Analysis")
        c_red, c_yellow, c_green = st.columns(3)
        with c_red:
            st.write("**Red Pixels**")
            st.progress(float(confs[0]))
            st.caption(f"{confs[0]*100:.1f}% score")
        with c_yellow:
            st.write("**Yellow Pixels**")
            st.progress(float(confs[1]))
            st.caption(f"{confs[1]*100:.1f}% score")
        with c_green:
            st.write("**Green Pixels**")
            st.progress(float(confs[2]))
            st.caption(f"{confs[2]*100:.1f}% score")

with tab2:
    st.write("### Classify Traffic Signs (GTSRB Dataset)")
    st.write("Upload a traffic sign image to predict its class using our Convolutional Neural Network (CNN).")
    
    if model is None:
        st.warning("CNN Model is not loaded. Please run 'train.py' first.")
    else:
        uploaded_sign = st.file_uploader(
            "Upload a Traffic Sign Image...", 
            type=["png", "jpg", "jpeg"],
            key="sign_uploader"
        )
        
        if uploaded_sign is not None:
            image = Image.open(uploaded_sign)
            img_array = np.array(image.convert('RGB'))
            
            col1, col2 = st.columns([1, 1], gap="large")
            
            with col1:
                st.image(image, caption="Uploaded Image", use_container_width=True)
                
            with col2:
                # Preprocess for Keras CNN
                img_resized = cv2.resize(img_array, (30, 30))
                img_normalized = img_resized / 255.0
                img_batch = np.expand_dims(img_normalized, axis=0)
                
                # Predict
                predictions = model.predict(img_batch)[0]
                predicted_class = np.argmax(predictions)
                confidence = predictions[predicted_class] * 100
                
                sign_name = get_class_name(predicted_class)
                
                st.markdown(f"""
                <div class="prediction-card">
                    <div class="prediction-title">Class ID: {predicted_class}</div>
                    <div class="prediction-class" style="color: #10b981;">{sign_name}</div>
                    <div class="confidence-badge" style="background-color: rgba(16, 185, 129, 0.2); color: #34d399; border: 1px solid rgba(16,185,129,0.3)">
                        CNN Confidence: {confidence:.2f}%
                    </div>
                </div>
                """, unsafe_allow_html=True)
                
            # Confidence Breakdown (Top 3 predictions)
            st.write("#### Top 3 CNN Match Projections")
            top_indices = np.argsort(predictions)[-3:][::-1]
            
            for idx in top_indices:
                class_label = get_class_name(idx)
                conf = predictions[idx]
                col_name, col_bar = st.columns([1, 2])
                with col_name:
                    st.write(f"**{class_label}**")
                with col_bar:
                    st.progress(float(conf))
                    st.caption(f"{conf*100:.2f}% Match (Class {idx})")

# Footer section
st.markdown("<br><br>", unsafe_allow_html=True)
st.markdown("""
<div style="text-align: center; color: #64748b; font-size: 0.85rem; border-top: 1px solid rgba(255,255,255,0.05); padding-top: 15px;">
    <b>College Mini Project submission</b><br>
    Built using Python • TensorFlow • OpenCV • Streamlit
</div>
""", unsafe_allow_html=True)
