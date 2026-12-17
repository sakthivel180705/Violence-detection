
import os
import tensorflow as tf
from tensorflow.keras.applications.resnet50 import preprocess_input

model_path = os.path.join(
    "models",
    "violence_detection_model.keras"
)

print("Checking model file...")

if not os.path.exists(model_path):
    print("ERROR: Model file not found!")
else:
    print("Model file found.")
    print("Loading model...")

    model = tf.keras.models.load_model(
        model_path,
        custom_objects={"preprocess_input": preprocess_input},
        compile=False
    )

    print("Model loaded successfully!")
    print("Input shape:", model.input_shape)
    print("Output shape:", model.output_shape)
