import tensorflow as tf
from tensorflow.keras.models import load_model
from tensorflow.keras.preprocessing import image
import numpy as np
import os

# Load the model
model = load_model("dental_caries_combined.h5")

# Labels
class_labels = ["Caries", "Healthy"]  # 0 → Caries, 1 → Healthy

# Path to test image
img_path = r"C:\Users\Public\DL Micro\helathy.jpg"  # replace with your image path

# Check if file exists
if not os.path.exists(img_path):
    raise FileNotFoundError(f"File not found: {img_path}")

# Load and preprocess
img = image.load_img(img_path, target_size=(224, 224))
img_array = image.img_to_array(img) / 255.0
img_array = np.expand_dims(img_array, axis=0)

# Predict
prediction = model.predict(img_array)[0][0]

# Determine class and confidence
if prediction >= 0.5:
    predicted_class = "Caries"
    confidence = prediction * 100
else:
    predicted_class = "Healthy"
    confidence = (1 - prediction) * 100

print(f"✅ Prediction: {predicted_class}")
print(f"💯 Confidence: {confidence:.2f}%")
