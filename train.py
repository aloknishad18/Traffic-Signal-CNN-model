# train.py
"""
Traffic Sign Recognition Training Script
----------------------------------------
This script automates the pipeline for extracting the GTSRB dataset, 
preprocessing images, training a CNN model, evaluating it on the test set,
and saving the model for predictions.

Author: College Mini Project Developer
"""

import os
import zipfile
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import cv2
from sklearn.model_selection import train_test_split
import tensorflow as tf
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import Conv2D, MaxPool2D, Dense, Flatten, Dropout

# Set random seed for reproducibility
np.random.seed(42)
tf.random.set_seed(42)

# Global configuration
IMG_HEIGHT = 30
IMG_WIDTH = 30
CHANNELS = 3
NUM_CLASSES = 43
BATCH_SIZE = 64
EPOCHS = 5
ZIP_FILE_NAME = "archive.zip"
EXTRACT_DIR = "gtsrb_dataset"
MODEL_NAME = "traffic_sign_model.h5"

def extract_dataset():
    """Extracts the zip dataset if not already extracted."""
    if not os.path.exists(ZIP_FILE_NAME):
        print("\n" + "="*70)
        print("ERROR: 'archive.zip' was not found in the current directory!")
        print("Please place the GTSRB dataset zip file (archive.zip) in:")
        print(os.path.abspath(os.getcwd()))
        print("="*70 + "\n")
        raise FileNotFoundError(f"Missing {ZIP_FILE_NAME}")

    if not os.path.exists(EXTRACT_DIR):
        print(f"[*] Extracting '{ZIP_FILE_NAME}' to '{EXTRACT_DIR}'... This might take a minute.")
        os.makedirs(EXTRACT_DIR, exist_ok=True)
        with zipfile.ZipFile(ZIP_FILE_NAME, 'r') as zip_ref:
            zip_ref.extractall(EXTRACT_DIR)
        print("[+] Extraction completed successfully!")
    else:
        print(f"[+] Dataset directory '{EXTRACT_DIR}' already exists. Skipping extraction.")

def locate_paths():
    """
    Recursively scans the extracted directory to find the Train folder, 
    Test folder, and Test.csv file. This handles nested folders inside the ZIP.
    """
    print("[*] Automatically locating Train, Test, and Test.csv paths...")
    train_path = None
    test_path = None
    csv_path = None

    for root, dirs, files in os.walk(EXTRACT_DIR):
        # Look for the Train folder (the one containing folders 0 to 42)
        if "train" in [d.lower() for d in dirs]:
            # Found the directory containing train
            for d in dirs:
                if d.lower() == "train":
                    train_path = os.path.join(root, d)
        
        # Look for the Test folder
        if "test" in [d.lower() for d in dirs]:
            for d in dirs:
                if d.lower() == "test":
                    test_path = os.path.join(root, d)

        # Look for Test.csv
        for file in files:
            if file.lower() == "test.csv":
                csv_path = os.path.join(root, file)

    # Secondary check in case Train/Test folders are top-level in the ZIP
    if not train_path or not test_path or not csv_path:
        for root, dirs, files in os.walk(EXTRACT_DIR):
            # Check if folders named '0', '1', '2' exist in the directory
            has_class_folders = any(os.path.isdir(os.path.join(root, str(i))) for i in range(5))
            if has_class_folders:
                if "train" in root.lower():
                    train_path = root
                elif "test" in root.lower():
                    test_path = root
            
            for file in files:
                if file.lower() == "test.csv" and not csv_path:
                    csv_path = os.path.join(root, file)

    # Assertions to ensure we found everything
    if not train_path:
        # Fallback: search for a folder named Train or containing '0'
        raise FileNotFoundError("Could not locate the 'Train' directory. Ensure the ZIP contains a Train folder.")
    if not csv_path:
        raise FileNotFoundError("Could not locate 'Test.csv'. Ensure the ZIP contains a Test.csv file.")
    if not test_path:
        # We can extract test directory from Test.csv's location
        test_path = os.path.dirname(csv_path)

    print(f" -> Found Train Path: {train_path}")
    print(f" -> Found Test.csv: {csv_path}")
    print(f" -> Found Test Path: {test_path}")

    return train_path, test_path, csv_path

def load_train_data(train_path):
    """Loads and preprocesses all images from the training directory."""
    print("[*] Loading training dataset...")
    images = []
    labels = []

    # Iterate over all 43 classes
    for i in range(NUM_CLASSES):
        path = os.path.join(train_path, str(i))
        if not os.path.exists(path):
            # Try padded format like '00000', '00001'
            path = os.path.join(train_path, f"{i:05d}")
        
        if not os.path.exists(path):
            continue

        class_files = os.listdir(path)
        print(f" -> Loading Class {i}: {len(class_files)} images", end="\r")

        for img_name in class_files:
            if img_name.lower().endswith(('.png', '.jpg', '.jpeg')):
                try:
                    img_file = os.path.join(path, img_name)
                    # Load image in BGR format
                    img = cv2.imread(img_file)
                    if img is None:
                        continue
                    # Convert to RGB
                    img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
                    # Resize to 30x30 pixels
                    img = cv2.resize(img, (IMG_WIDTH, IMG_HEIGHT))
                    # Append to dataset
                    images.append(img)
                    labels.append(i)
                except Exception as e:
                    print(f"\n[!] Error loading image {img_name}: {e}")

    print("\n[+] Training dataset loaded successfully!")
    images = np.array(images)
    labels = np.array(labels)
    
    # Normalize pixel values between 0 and 1
    images = images / 255.0
    return images, labels

def build_cnn_model():
    """Defines and compiles the CNN architecture."""
    print("[*] Initializing CNN Architecture...")
    model = Sequential([
        # 1st Convolutional Layer
        Conv2D(filters=32, kernel_size=(5, 5), activation='relu', input_shape=(IMG_HEIGHT, IMG_WIDTH, CHANNELS)),
        Conv2D(filters=32, kernel_size=(5, 5), activation='relu'),
        MaxPool2D(pool_size=(2, 2)),
        Dropout(rate=0.25),

        # 2nd Convolutional Layer
        Conv2D(filters=64, kernel_size=(3, 3), activation='relu'),
        Conv2D(filters=64, kernel_size=(3, 3), activation='relu'),
        MaxPool2D(pool_size=(2, 2)),
        Dropout(rate=0.25),

        # Flatten & Fully Connected layers
        Flatten(),
        Dense(units=256, activation='relu'),
        Dropout(rate=0.5),
        
        # Output Layer (43 Classes)
        Dense(units=NUM_CLASSES, activation='softmax')
    ])

    # Compile the model
    model.compile(
        optimizer='adam',
        loss='sparse_categorical_crossentropy',
        metrics=['accuracy']
    )
    
    model.summary()
    return model

def plot_history(history):
    """Plots training and validation accuracy and loss graphs."""
    plt.figure(figsize=(12, 5))

    # Accuracy Plot
    plt.subplot(1, 2, 1)
    plt.plot(history.history['accuracy'], label='Training Accuracy', color='blue', linewidth=2)
    plt.plot(history.history['val_accuracy'], label='Validation Accuracy', color='orange', linewidth=2)
    plt.title('Training & Validation Accuracy')
    plt.xlabel('Epochs')
    plt.ylabel('Accuracy')
    plt.legend()
    plt.grid(True)

    # Loss Plot
    plt.subplot(1, 2, 2)
    plt.plot(history.history['loss'], label='Training Loss', color='blue', linewidth=2)
    plt.plot(history.history['val_loss'], label='Validation Loss', color='orange', linewidth=2)
    plt.title('Training & Validation Loss')
    plt.xlabel('Epochs')
    plt.ylabel('Loss')
    plt.legend()
    plt.grid(True)

    plt.tight_layout()
    plt.savefig("training_history.png", dpi=300)
    print("[+] Saved training curves to 'training_history.png'")

def evaluate_on_test_set(model, csv_path):
    """Loads test images based on Test.csv and evaluates model accuracy."""
    print("[*] Loading test dataset for evaluation...")
    
    # Read Test.csv
    test_df = pd.read_csv(csv_path)
    
    # Check for correct columns
    if 'Path' not in test_df.columns or 'ClassId' not in test_df.columns:
        raise ValueError("Test.csv must contain 'Path' and 'ClassId' columns.")
    
    test_images = []
    test_labels = test_df['ClassId'].values
    csv_dir = os.path.dirname(csv_path)
    
    # Track missing files
    missing_count = 0
    
    for path in test_df['Path'].values:
        # Standardize path separator for cross-platform compatibility
        standard_path = path.replace('/', os.sep)
        img_full_path = os.path.join(csv_dir, standard_path)
        
        # If not found directly, try relative to extraction folder
        if not os.path.exists(img_full_path):
            img_full_path = os.path.join(EXTRACT_DIR, standard_path)

        if os.path.exists(img_full_path):
            try:
                img = cv2.imread(img_full_path)
                img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
                img = cv2.resize(img, (IMG_WIDTH, IMG_HEIGHT))
                test_images.append(img)
            except Exception as e:
                print(f"[!] Error reading test image {img_full_path}: {e}")
                test_images.append(np.zeros((IMG_HEIGHT, IMG_WIDTH, CHANNELS), dtype=np.uint8))
        else:
            missing_count += 1
            # Add an empty placeholder to keep indexing aligned with label array
            test_images.append(np.zeros((IMG_HEIGHT, IMG_WIDTH, CHANNELS), dtype=np.uint8))

    if missing_count > 0:
        print(f"[!] Warning: {missing_count} test images were missing/not found in the directory.")

    X_test = np.array(test_images)
    X_test = X_test / 255.0
    
    print("[*] Evaluating model on the test dataset...")
    test_loss, test_acc = model.evaluate(X_test, test_labels, verbose=1)
    
    print("\n" + "="*50)
    print(f"  Test Loss:     {test_loss:.4f}")
    print(f"  Test Accuracy: {test_acc * 100:.2f}%")
    print("="*50 + "\n")
    
    return test_acc

def main():
    print("="*70)
    print("        TRAFFIC SIGN RECOGNITION USING CNN - TRAINING PIPELINE")
    print("="*70)
    
    try:
        # Step 1: Extract zip
        extract_dataset()
        
        # Step 2: Locate Paths
        train_path, test_path, csv_path = locate_paths()
        
        # Step 3: Load Data
        X, y = load_train_data(train_path)
        print(f"[+] Total training images: {X.shape[0]}")
        print(f"[+] Image dimensions: {X.shape[1]}x{X.shape[2]}x{X.shape[3]}")
        
        # Step 4: Split into Train & Validation sets (80-20 Split)
        X_train, X_val, y_train, y_val = train_test_split(X, y, test_size=0.2, random_state=42, stratify=y)
        print(f"[+] Training Split: {X_train.shape[0]} images")
        print(f"[+] Validation Split: {X_val.shape[0]} images")
        
        # Step 5: Build CNN Model
        model = build_cnn_model()
        
        # Step 6: Train the Model
        print(f"[*] Training model for {EPOCHS} epochs...")
        history = model.fit(
            X_train, y_train,
            batch_size=BATCH_SIZE,
            epochs=EPOCHS,
            validation_data=(X_val, y_val)
        )
        print("[+] Model training completed!")
        
        # Step 7: Plot Training history
        plot_history(history)
        
        # Step 8: Evaluate on Test Set
        evaluate_on_test_set(model, csv_path)
        
        # Step 9: Save the trained model
        print(f"[*] Saving trained model to '{MODEL_NAME}'...")
        model.save(MODEL_NAME)
        print(f"[+] Model saved successfully as '{MODEL_NAME}'!")
        
        print("\n[+] Done! You can now run 'app.py' (web interface) or 'gui.py' (desktop interface) to make predictions.")
        
    except Exception as e:
        print(f"\n[!] An execution error occurred: {e}")
        import traceback
        traceback.print_exc()

if __name__ == "__main__":
    main()
