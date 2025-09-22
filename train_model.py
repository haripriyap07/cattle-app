import os
import tensorflow as tf
from tensorflow.keras import layers, models

# -------------------------------
# STEP 1: DATASET LOADING
# -------------------------------

IMG_SIZE = (224, 224)
BATCH_SIZE = 8
DATASET_DIR = "datasets"  # Corrected path

def load_dataset(folder):
    path = os.path.join(DATASET_DIR, folder)
    
    # Training dataset
    train_ds = tf.keras.utils.image_dataset_from_directory(
        path,
        image_size=IMG_SIZE,
        batch_size=BATCH_SIZE,
        label_mode="categorical",
        shuffle=False,  # Set shuffle to False for correct zipping
        validation_split=0.2,
        subset="training",
        seed=123
    )
    # Validation dataset
    val_ds = tf.keras.utils.image_dataset_from_directory(
        path,
        image_size=IMG_SIZE,
        batch_size=BATCH_SIZE,
        label_mode="categorical",
        shuffle=False,  # Set shuffle to False for correct zipping
        validation_split=0.2,
        subset="validation",
        seed=123
    )
    return train_ds, val_ds

# Load datasets with shuffle=False to ensure correct zipping
train_breed_ds, val_breed_ds = load_dataset("breed")
train_age_ds, val_age_ds = load_dataset("age")
train_weight_ds, val_weight_ds = load_dataset("weight")
train_health_ds, val_health_ds = load_dataset("health")

# Get class names from the original datasets BEFORE any normalization
num_classes_breed = len(train_breed_ds.class_names)
num_classes_age = len(train_age_ds.class_names)
num_classes_weight = len(train_weight_ds.class_names)
num_classes_health = len(train_health_ds.class_names)

# Define normalization function
normalization_layer = layers.Rescaling(1./255)
def normalize_ds(ds):
    return ds.map(lambda x, y: (normalization_layer(x), y))

# Apply normalization
train_breed_ds = normalize_ds(train_breed_ds)
val_breed_ds = normalize_ds(val_breed_ds)
train_age_ds = normalize_ds(train_age_ds)
val_age_ds = normalize_ds(val_age_ds)
train_weight_ds = normalize_ds(train_weight_ds)
val_weight_ds = normalize_ds(val_weight_ds)
train_health_ds = normalize_ds(train_health_ds)
val_health_ds = normalize_ds(val_health_ds)

# Format zipped dataset into (images, labels_dict)
def format_dataset(breed, age, weight, health):
    images = breed[0]
    labels = {
        "breed": breed[1],
        "age": age[1],
        "weight": weight[1],
        "health": health[1]
    }
    return images, labels

# Zip the datasets and format them for the multi-output model
train_dataset = tf.data.Dataset.zip((train_breed_ds, train_age_ds, train_weight_ds, train_health_ds)).map(format_dataset).prefetch(tf.data.AUTOTUNE)
val_dataset = tf.data.Dataset.zip((val_breed_ds, val_age_ds, val_weight_ds, val_health_ds)).map(format_dataset).prefetch(tf.data.AUTOTUNE)


# -------------------------------
# STEP 2: BUILD MULTI-OUTPUT MODEL
# -------------------------------

base_model = tf.keras.applications.MobileNetV2(
    input_shape=IMG_SIZE + (3,),
    include_top=False,
    weights="imagenet"
)
base_model.trainable = False

x = layers.GlobalAveragePooling2D()(base_model.output)
x = layers.Dense(128, activation="relu")(x)

# Outputs for each task
output_breed = layers.Dense(num_classes_breed, activation="softmax", name="breed")(x)
output_age = layers.Dense(num_classes_age, activation="softmax", name="age")(x)
output_weight = layers.Dense(num_classes_weight, activation="softmax", name="weight")(x)
output_health = layers.Dense(num_classes_health, activation="softmax", name="health")(x)

model = models.Model(inputs=base_model.input, outputs=[output_breed, output_age, output_weight, output_health])

# -------------------------------
# STEP 3: COMPILE MODEL
# -------------------------------

model.compile(
    optimizer="adam",
    loss={
        "breed": "categorical_crossentropy",
        "age": "categorical_crossentropy",
        "weight": "categorical_crossentropy",
        "health": "categorical_crossentropy"
    },
    # CORRECTED LINE: Provide a metric for each of the four outputs
    metrics={
        "breed": "accuracy",
        "age": "accuracy",
        "weight": "accuracy",
        "health": "accuracy"
    }
)

# -------------------------------
# STEP 4: TRAINING
# -------------------------------

# Train model
history = model.fit(
    train_dataset,
    validation_data=val_dataset,
    epochs=5
)

# -------------------------------
# STEP 5: SAVE MODEL
# -------------------------------
model.save("cattle_model.h5")
print("✅ Model training complete. Saved as cattle_model.h5")