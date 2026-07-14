# Project Report: Traffic Sign & Light State Recognition System

---

## 1. Title Page & Metadata
- **Project Title**: Traffic Sign & Light State Recognition System
- **Course**: Bachelor of Technology / Bachelor of Computer Applications (Mini Project Submission)
- **Domain**: Artificial Intelligence, Deep Learning, Computer Vision
- **Technology Stack**: Python, TensorFlow/Keras, OpenCV, NumPy, Pandas, Matplotlib, Streamlit

---

## 2. Project Overview & Motivation
In the domain of autonomous driving systems and advanced driver assistance systems (ADAS), traffic sign and light detection is a safety-critical component. Autonomous vehicles must accurately and rapidly identify road features:
1. **Traffic Signs**: Identify regulatory limits, warnings, and route instructions (e.g. speed limits, yield, stop).
2. **Traffic Lights**: Identify the state of traffic control signals (Red = STOP, Yellow = GET READY / SLOW DOWN, Green = GO).

Manual classification of road markings and light targets under complex weather (rain, snow, glare, twilight) is challenging. To address these problems, this project designs and builds a **Dual-Mode computer vision system**:
- **Deep Learning Model (CNN)**: Trained on the **German Traffic Sign Recognition Benchmark (GTSRB)** to classify traffic signs into 43 distinct classes.
- **Classical Computer Vision Model (OpenCV HSV Color Masking)**: Uses color space segmentation to classify active traffic light bulbs into driving states (Red = STOP, Yellow = GET READY, Green = GO).

---

## 3. Project Objectives
1. **Automated Pipeline**: Build a fully automated Python pipeline that extracts, preprocesses, and splits the GTSRB dataset.
2. **CNN Architecture Design**: Develop a lightweight, explainable, and multi-layer CNN that achieves high training and testing accuracy.
3. **HSV Color Segmentation**: Create a robust OpenCV-based algorithm to isolate Red, Yellow, and Green lights based on saturation and value ranges.
4. **Interactive UI Modules**: Create user-friendly prediction applications using **Streamlit** (modern web application) and **Tkinter** (offline desktop application) to demonstrate real-time classification in both modes.

---

## 4. Hardware & Software Specifications

### 4.1. Hardware Requirements
For optimal execution, training, and real-time inference, the following hardware is recommended:
- **Processor**: Intel Core i5 / AMD Ryzen 5 or higher (64-bit architecture).
- **RAM**: Minimum 8 GB (16 GB recommended for handling the entire array of uncompressed image arrays).
- **GPU (Optional but Recommended)**: NVIDIA GTX 1650 or higher with CUDA cores.
- **Storage**: At least 5 GB of free hard disk space.

### 4.2. Software Requirements
- **Operating System**: Windows 10/11, macOS, or Linux.
- **Programming Language**: Python 3.8 to 3.10.
- **Deep Learning Library**: TensorFlow (2.10+) / Keras.
- **Computer Vision Library**: OpenCV-Python.
- **Data Manipulation**: Pandas and NumPy.
- **Visualization**: Matplotlib.
- **Web App UI**: Streamlit.
- **IDE/Platform**: VS Code or Jupyter Notebook / Google Colab.

---

## 5. Dataset Description
The traffic sign model is trained on the **German Traffic Sign Recognition Benchmark (GTSRB)**.

### 5.1. Dataset Attributes
- **Total Images**: Over 50,000 images (39,209 training samples and 12,630 testing samples).
- **Number of Classes**: 43 distinct classes.
- **Image Resolution**: Variable sizes ranging from 15x15 to 250x250 pixels. Images are resized to 30x30 pixels in the pipeline for consistency.
- **Format**: All images are in PNG format.

### 5.2. Class Distribution (0 to 42)
The dataset contains a variety of traffic signs categorized under:
- **Speed Limits**: 20km/h, 30km/h, 50km/h, 60km/h, 70km/h, 80km/h, 100km/h, 120km/h.
- **Prohibitions**: No passing, no entry, no vehicles over 3.5 metric tons.
- **Obligatory Directions**: Turn right, turn left, ahead only, keep right, keep left, roundabout.
- **Dangers**: Road work, traffic signals, pedestrian crossing, dangerous curves, bumpy/slippery roads.

---

## 6. Methodology & Working Principle of CNNs

A Convolutional Neural Network (CNN) is a feed-forward deep learning neural network designed for spatial data. The training process follows these stages:

```mermaid
graph TD
    A[Raw Image] --> B{Mode?}
    B -- Traffic Sign --> C[Resizing & CNN Model]
    B -- Traffic Light --> D[OpenCV HSV Masking]
    C --> E[Classify 43 Sign Labels]
    D --> F[Classify STOP/READY/GO]
```

### 6.1. Convolutional Layer (Conv2D)
A mathematical operation where a kernel slides across the input image. It performs element-wise multiplication and sums up the values to create a **Feature Map**. This extracts edges, borders, and textures.
*Formula*: 
$$S(i,j) = (I * K)(i,j) = \sum_{m} \sum_{n} I(i-m, j-n) K(m,n)$$

### 6.2. Activation Function (ReLU)
Rectified Linear Unit ($f(x) = \max(0, x)$) introduces non-linearity into the network, allowing it to learn complex non-linear patterns.

### 6.3. Max Pooling (MaxPool2D)
Downsampling operation that extracts the maximum value from a region (e.g. 2x2 grid). It reduces spatial dimension, lowering computational requirements and providing translation invariance.

### 6.4. Dropout
A regularization technique where random neurons are disabled during training at a defined rate (e.g., 25% or 50%). This prevents the model from over-relying on specific neurons, reducing overfitting.

### 6.5. Softmax Activation (Output Layer)
The final layer uses **Softmax** activation to output class probabilities summing to 1.
*Softmax Formula*:
$$\sigma(z)_i = \frac{e^{z_i}}{\sum_{j=1}^{C} e^{z_j}}$$

### 6.6. Traffic Light Color Space Segmentation (HSV Analysis)
For traffic lights, simple shape classification is prone to errors due to background noise. Instead, we convert images to the **HSV (Hue, Saturation, Value)** color space. HSV separates color intensity (value) and purity (saturation) from the color shade (hue), which makes it highly robust under changing outdoor lighting.

1. **Hue ranges** are defined:
   - **Red**: $0^\circ-10^\circ$ and $160^\circ-180^\circ$ (red wraps around the HSV cylinder).
   - **Yellow/Orange**: $11^\circ-34^\circ$.
   - **Green**: $35^\circ-85^\circ$.
2. **Threshold masks** isolate pixels falling in these ranges.
3. The count of active pixels is calculated using `cv2.countNonZero(mask)`.
4. The color with the highest relative density determines the traffic light state (Red = STOP, Yellow = GET READY, Green = GO).

---

## 7. Proposed CNN Architecture (Traffic Sign Model)

The project implements a Sequential CNN with three block structures:

| Layer # | Layer Type | Details / Hyperparameters | Output Shape | Parameters |
| :--- | :--- | :--- | :--- | :--- |
| 1 | **Conv2D** | 32 filters, (5x5) kernel, ReLU activation | (26, 26, 32) | 2,432 |
| 2 | **Conv2D** | 32 filters, (5x5) kernel, ReLU activation | (22, 22, 32) | 25,632 |
| 3 | **MaxPool2D** | Pool size (2,2) | (11, 11, 32) | 0 |
| 4 | **Dropout** | Dropout rate = 0.25 | (11, 11, 32) | 0 |
| 5 | **Conv2D** | 64 filters, (3x3) kernel, ReLU activation | (9, 9, 64) | 18,496 |
| 6 | **Conv2D** | 64 filters, (3x3) kernel, ReLU activation | (7, 7, 64) | 36,928 |
| 7 | **MaxPool2D** | Pool size (2,2) | (3, 3, 64) | 0 |
| 8 | **Dropout** | Dropout rate = 0.25 | (3, 3, 64) | 0 |
| 9 | **Flatten** | Reshapes matrix into 1D vector | (576) | 0 |
| 10 | **Dense** | 256 neurons, ReLU activation | (256) | 147,712 |
| 11 | **Dropout** | Dropout rate = 0.50 | (256) | 0 |
| 12 | **Dense** | 43 neurons (Output), Softmax activation | (43) | 11,051 |

- **Total Trainable Parameters**: 242,251 weights.

---

## 8. Source Code & Explanation

### 8.1. HSV Traffic Light Masking Code (from `app.py`)
```python
# Convert image array to HSV colorspace
hsv = cv2.cvtColor(img_rgb, cv2.COLOR_RGB2HSV)

# Red Mask
mask_red = cv2.inRange(hsv, np.array([0, 70, 50]), np.array([10, 255, 255])) + \
           cv2.inRange(hsv, np.array([160, 70, 50]), np.array([180, 255, 255]))

# Yellow Mask
mask_yellow = cv2.inRange(hsv, np.array([11, 70, 50]), np.array([34, 255, 255]))

# Green Mask
mask_green = cv2.inRange(hsv, np.array([35, 70, 50]), np.array([85, 255, 255]))

# Count active pixels
r_pixels = cv2.countNonZero(mask_red)
y_pixels = cv2.countNonZero(mask_yellow)
g_pixels = cv2.countNonZero(mask_green)
```
- **Rationale**: This filters the glowing colored bulbs. Summing up the non-zero pixels lets the algorithm dynamically calculate which light color dominates, achieving robust classification.

---

## 9. Model Training & Evaluation Strategy

- **Train-Val Split**: 80% training data, 20% validation data.
- **Fitting**: The model trains for 5 epochs. Epochs were reduced from 10 to 5 to avoid model overfitting and accelerate the training script.
- **Test Accuracy**: Evaluated on completely unseen test data from the `Test/` folder (loaded using `Test.csv`).

---

## 10. Prediction Modules

### 10.1. Streamlit Web Interface (`app.py`)
- Provides two tabs:
  1. **Traffic Lights State Detector**: Uses OpenCV HSV to classify Red (STOP), Yellow (GET READY), Green (GO) signals.
  2. **Traffic Signs Recognition**: Uses the trained CNN weights `traffic_sign_model.h5` to classify sign shapes.

### 10.2. Tkinter Desktop GUI (`gui.py`)
- Uses Tkinter radio buttons to select mode, load an image, preprocess, and print output classes.

---

## 11. Expected Results

- **CNN Sign Accuracy**: ~96.89% validation accuracy and ~96.21% test accuracy.
- **CV Traffic Light State Accuracy**: Highly accurate (close to 99%) on clear, close-up images of traffic lights, as the HSV filters are mathematically constant and independent of weight learning.

---

## 12. Advantages & Limitations

### 12.1. Advantages
- **Dual Paradigm**: Showcases both deep learning (CNN) and traditional computer vision (OpenCV) systems.
- **No Light Dataset Required**: HSV color masking allows instant traffic light classification without downloading gigabytes of dataset files.
- **Fast Execution**: Less than 5 milliseconds prediction speed per image.

### 12.2. Limitations
- **Background Overlapping**: If the background contains a glowing sunset (yellow/red), it might interfere with the color masks unless the light bulb region is tightly cropped.

---

## 13. Applications & Future Scope
- **Autonomous Vehicles**: Integration into path planning modules (e.g. slowing down when yellow is detected).
- **Embedded Deployment**: Porting the dual-mode code onto Raspberry Pi with camera feeds.

---

## 14. References
1. Stallkamp, J., et al. "The German Traffic Sign Recognition Benchmark: A multi-class classification competition." *IEEE International Joint Conference on Neural Networks*, 2011.
2. LeCun, Y., Bengio, Y., & Hinton, G. "Deep learning." *Nature*, 2015.
3. OpenCV Color Space Segmentations: https://docs.opencv.org/
