# predict_model.py

import tensorflow as tf
from tensorflow.keras import models
import numpy as np
from tensorflow.keras.preprocessing import image
import os

IMG_SIZE = (224, 224)

# Load trained model
model = models.load_model("cattle_model.h5")
print("✅ Model loaded!")

# Class names (must match train_model.py dataset)
breed_classes = ["gir", "murrah", "holistein"]
age_classes = ["young", "adult", "old"]
weight_classes = ["light", "medium", "heavy"]
health_classes = ["healthy", "sick"]

def predict(img_path):
    img = image.load_img(img_path, target_size=IMG_SIZE)
    img_array = image.img_to_array(img)
    img_array = img_array / 255.0
    img_array = np.expand_dims(img_array, axis=0)

    preds = model.predict(img_array)
    
    print("Predictions:")
    print("Breed:", breed_classes[np.argmax(preds[0])])
    print("Age:", age_classes[np.argmax(preds[1])])
    print("Weight:", weight_classes[np.argmax(preds[2])])
    print("Health:", health_classes[np.argmax(preds[3])])

# Example usage:
predict("test_images/cow1.jpg")  # put an image in test_images folder
