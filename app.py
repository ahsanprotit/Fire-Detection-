"""Simple Streamlit interface for the trained fire image classifier."""

import json
import os
from pathlib import Path

os.environ["MPLCONFIGDIR"] = str(Path(".matplotlib_cache").resolve())

import numpy as np
import streamlit as st
import tensorflow as tf
from PIL import Image, UnidentifiedImageError


MODEL_PATH = Path("models/fire_detector.keras")
METADATA_PATH = Path("models/model_metadata.json")


@st.cache_resource
def load_model_and_metadata():
    """Load the trained model once and reuse it for later uploads."""
    if not MODEL_PATH.is_file() or not METADATA_PATH.is_file():
        raise FileNotFoundError(
            "The trained model is missing. Run 'python train.py' before starting the app."
        )
    model = tf.keras.models.load_model(MODEL_PATH)
    metadata = json.loads(METADATA_PATH.read_text(encoding="utf-8"))
    return model, metadata


def predict_image(image, model, metadata):
    """Return the class and confidence for one Pillow image."""
    height, width = metadata["image_size"]
    image_array = np.asarray(image.convert("RGB"), dtype=np.float32)
    # Use the same bilinear resizing method as the Keras training dataset.
    image_array = tf.image.resize(image_array, (height, width), method="bilinear").numpy()
    batch = np.expand_dims(image_array, axis=0)

    fire_probability = float(model.predict(batch, verbose=0)[0][0])
    threshold = float(metadata["threshold"])
    if fire_probability >= threshold:
        return "Fire", fire_probability
    return "No Fire", 1.0 - fire_probability


def main():
    st.set_page_config(page_title="Fire Detection System", page_icon="🔥")
    st.title("Fire Detection System")
    st.write(
        "Upload an image and the trained model will classify it as Fire or No Fire."
    )
    st.caption("Educational prototype - not an emergency fire safety system.")

    try:
        model, metadata = load_model_and_metadata()
    except (FileNotFoundError, OSError, ValueError) as error:
        st.error(str(error))
        st.stop()

    uploaded_file = st.file_uploader(
        "Upload Image", type=["png", "jpg", "jpeg"]
    )
    if uploaded_file is None:
        return

    try:
        image = Image.open(uploaded_file)
        image.load()
    except (UnidentifiedImageError, OSError):
        st.error("The uploaded file could not be read as an image.")
        return

    st.image(image, caption="Uploaded image", width="stretch")

    try:
        predicted_class, confidence = predict_image(image, model, metadata)
    except (ValueError, tf.errors.OpError) as error:
        st.error(f"Prediction could not be completed: {error}")
        return

    if predicted_class == "Fire":
        st.error("FIRE DETECTED")
    else:
        st.success("NO FIRE DETECTED")
    st.write(f"**Prediction:** {predicted_class}")
    st.write(f"**Confidence:** {confidence:.1%}")


if __name__ == "__main__":
    main()
