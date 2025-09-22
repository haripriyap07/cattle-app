# gui_app.py

import tkinter as tk
from tkinter import filedialog
from PIL import Image, ImageTk
import numpy as np
import tensorflow as tf

# -------------------------------
# Load Model
# -------------------------------
model = tf.keras.models.load_model("cattle_model.h5")
IMG_SIZE = (224, 224)

# Class labels (replace with your exact dataset classes)
breed_classes = ["Gir", "Murrah", "Holstein"]
age_classes = ["Young", "Adult", "Old"]
weight_classes = ["Light", "Medium", "Heavy"]
health_classes = ["Healthy", "Sick"]

# -------------------------------
# Prediction Function
# -------------------------------
def predict(img_path):
    # Load and preprocess image
    img = Image.open(img_path).convert("RGB")
    img_resized = img.resize(IMG_SIZE)
    x = np.array(img_resized) / 255.0
    x = np.expand_dims(x, axis=0)

    # Model prediction
    breed_pred, age_pred, weight_pred, health_pred = model.predict(x)

    # Convert predictions to class names
    breed = breed_classes[np.argmax(breed_pred)]
    age = age_classes[np.argmax(age_pred)]
    weight = weight_classes[np.argmax(weight_pred)]
    health = health_classes[np.argmax(health_pred)]

    # Update labels
    lbl_breed.config(text=f"Breed: {breed}")
    lbl_age.config(text=f"Age: {age}")
    lbl_weight.config(text=f"Weight: {weight}")
    lbl_health.config(text=f"Health: {health}")

    # Display image in GUI
    img_tk = ImageTk.PhotoImage(img_resized)
    lbl_image.config(image=img_tk)
    lbl_image.image = img_tk

# -------------------------------
# GUI Setup
# -------------------------------
root = tk.Tk()
root.title("Cattle & Buffalo Health Prediction")

# Upload Button
def upload_image():
    file_path = filedialog.askopenfilename(filetypes=[("Image files", "*.jpg *.jpeg *.png")])
    if file_path:
        predict(file_path)

btn_upload = tk.Button(root, text="Upload Image", command=upload_image, width=25, height=2, bg="skyblue")
btn_upload.pack(pady=10)

# Image Label
lbl_image = tk.Label(root)
lbl_image.pack(pady=10)

# Prediction Labels
lbl_breed = tk.Label(root, text="Breed: ", font=("Arial", 14))
lbl_breed.pack()
lbl_age = tk.Label(root, text="Age: ", font=("Arial", 14))
lbl_age.pack()
lbl_weight = tk.Label(root, text="Weight: ", font=("Arial", 14))
lbl_weight.pack()
lbl_health = tk.Label(root, text="Health: ", font=("Arial", 14))
lbl_health.pack()

# Run the GUI
root.mainloop()
