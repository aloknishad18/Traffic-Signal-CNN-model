# PowerPoint Presentation Outline (12 Slides)
## Traffic Sign & Light Recognition System

---

### **Slide 1: Title Slide**
* **Slide Title**: Traffic Sign & Light State Recognition System
* **Subtitle**: A Computer Vision & Deep Learning Mini-Project
* **Visuals**: Icon representing traffic signals and regulatory signs.
* **Content**:
  * **Presented By**: [Your Name / Group Members]
  * **Department**: Department of Computer Science & Engineering
  * **Technologies**: Python, TensorFlow/Keras, OpenCV, Streamlit

---

### **Slide 2: Introduction & Motivation**
* **Slide Title**: Introduction & Motivation
* **Content**:
  * In **Autonomous Vehicles (AV)**, vision systems must identify two primary features:
    1. **Traffic Signs**: Regulatory speed limits, warnings, and stops (to obey traffic rules).
    2. **Traffic Lights**: Colored light bulbs (to control vehicle movement: Stop, Get Ready, Go).
  * Sign identification requires structural pattern recognition.
  * Light identification requires color state segmentation under outdoor lighting variations.
  * **Our Approach**: A dual-paradigm system combining Deep Learning (CNN) and Classical Computer Vision (OpenCV HSV).

---

### **Slide 3: Project Objectives**
* **Slide Title**: Project Objectives
* **Content**:
  * Implement an automated pipeline to extract and pre-process the **German Traffic Sign Recognition Benchmark (GTSRB)**.
  * Build a 3-layer Convolutional Neural Network (CNN) to classify 43 traffic sign classes.
  * Build a classical computer vision pipeline using **OpenCV HSV Segmentation** to detect traffic light states.
  * Train and save the CNN model as `traffic_sign_model.h5`.
  * Construct Streamlit (Web) and Tkinter (Desktop) UIs supporting both classification modes.

---

### **Slide 4: System Architecture**
* **Slide Title**: Dual-Mode Workflow Architecture
* **Content**:
  * **System Flow**:
    * **User Input**: Image Upload -> select classification mode.
    * **Mode A (Traffic Sign)**: Image -> resize (30x30) -> normalize -> CNN model -> predict class ID (0-42).
    * **Mode B (Traffic Light)**: Image -> HSV conversion -> apply Red/Yellow/Green masks -> pixel count -> predict state (STOP/READY/GO).

---

### **Slide 5: Software & Hardware Specifications**
* **Slide Title**: System Specifications
* **Content**:
  * **Hardware Requirements**:
    * CPU: Multi-core 64-bit CPU
    * RAM: Minimum 8 GB
    * Disk Space: ~5 GB free space
  * **Software Requirements**:
    * Language: Python 3.8+
    * Core Libraries: TensorFlow/Keras, OpenCV, NumPy, Pandas, Matplotlib, Streamlit

---

### **Slide 6: Mode A - Traffic Sign CNN Architecture**
* **Slide Title**: Traffic Sign CNN Model
* **Content**:
  * **Layer 1-4**: 2x Conv2D (32 filters, 5x5) -> MaxPool2D (2x2) -> Dropout (25%)
  * **Layer 5-8**: 2x Conv2D (64 filters, 3x3) -> MaxPool2D (2x2) -> Dropout (25%)
  * **Layer 9-12**: Flatten -> Dense (256 nodes, ReLU) -> Dropout (50%) -> Dense (43 classes, Softmax)
  * **Total Parameters**: 242,251 trainable weights.

---

### **Slide 7: Mode B - Traffic Light HSV Segmentation**
* **Slide Title**: Traffic Light Color Masking
* **Content**:
  * **Hue, Saturation, Value (HSV)** isolates color values from light intensity/shadows.
  * **Masking Thresholds (Hue)**:
    * Red: $[0, 10]$ and $[160, 180]$
    * Yellow/Orange: $[11, 34]$
    * Green: $[35, 85]$
  * **Detection Rule**: The mask yielding the highest count of active pixels (`cv2.countNonZero`) determines the light state (Red = STOP, Yellow = GET READY, Green = GO).

---

### **Slide 8: Code Explanations**
* **Slide Title**: Core Logic Snippets
* **Content**:
  * **CNN Normalization**: `images = np.array(images) / 255.0`
  * **CNN Loss**: Compiled with `sparse_categorical_crossentropy` for integer labels.
  * **HSV Filtering**:
    * `hsv = cv2.cvtColor(img, cv2.COLOR_RGB2HSV)`
    * `mask_red = cv2.inRange(hsv, lower_red, upper_red)`
    * `red_pixels = cv2.countNonZero(mask_red)`

---

### **Slide 9: CNN Training & Evaluation**
* **Slide Title**: Training Progress
* **Content**:
  * Model trained for 5 epochs on GTSRB.
  * **Validation Accuracy**: **`99.43%`** (loss: `0.0249`).
  * **Test Accuracy (Unseen Test Set)**: **`96.21%`** (loss: `0.1456`).
  * Convergence curves saved as `training_history.png`.
  * Saved weight size: `~2.9 MB` (ideal for edge systems).

---

### **Slide 10: Interactive User Interfaces**
* **Slide Title**: Multi-Platform Prediction Portal
* **Content**:
  * **Streamlit Web Dashboard**:
    * Features glassmorphic dark UI.
    * Tabs for selecting Sign CNN vs Light CV Mode.
    * Real-time image upload, output cards, and progress bar confidences.
  * **Tkinter Desktop Window**:
    * Mode select radio buttons, canvas loader, and prediction update labels.
  * **CLI Mode**:
    * Run `python predict.py <path>` for concurrent Sign & Light stdout logging.

---

### **Slide 11: System Advantages & Limitations**
* **Slide Title**: System Analysis
* **Content**:
  * **Advantages**:
    * Dual-paradigm structure demonstrates both Deep Learning and classical CV.
    * Zero training time required for traffic lights using color space rules.
    * High validation and test accuracies.
  * **Limitations**:
    * High-exposure backgrounds (e.g. sunsets) can cause color mask bleeding if the light region is not cropped.

---

### **Slide 12: Conclusion & Future Scope**
* **Slide Title**: Future Work & Summary
* **Content**:
  * **Conclusion**: Computer Vision successfully automates street signal detection, proving highly applicable to autonomous vehicles.
  * **Future Scope**:
    * Real-time object localization: Transitioning from classification to detection using **YOLO / SSD** bounding boxes.
    * Embedded Systems: Running `.tflite` model weights on Raspberry Pi microcontrollers with live cameras.
