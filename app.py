
import os
import logging
import tensorflow as tf
import numpy as np

from flask import Flask, request, jsonify
from PIL import Image, UnidentifiedImageError
from io import BytesIO


# =========================================
# FLASK CONFIGURATION
# =========================================

app = Flask(__name__)

app.config["MAX_CONTENT_LENGTH"] = 10 * 1024 * 1024

logging.basicConfig(level=logging.INFO)


# =========================================
# MODEL FILE PATHS
# =========================================

BASE_DIR = os.path.dirname(os.path.abspath(__file__))

BINARY_MODEL_PATH = os.path.join(
    BASE_DIR,
    "Waste_NonWaste_Binary_Portable.keras"
)

WASTE_MODEL_PATH = os.path.join(
    BASE_DIR,
    "EfficientNetB0_Final.keras"
)


# =========================================
# LOAD AI MODELS
# =========================================

try:

    logging.info("Loading Binary Model...")

    binary_model = tf.keras.models.load_model(
        BINARY_MODEL_PATH,
        compile=False
    )

    logging.info("Binary Model Loaded Successfully!")

    logging.info("Loading EfficientNetB0 Model...")

    waste_model = tf.keras.models.load_model(
        WASTE_MODEL_PATH,
        compile=False
    )

    logging.info("EfficientNetB0 Model Loaded Successfully!")

except Exception:

    logging.exception("Failed to load AI models.")
    raise


# =========================================
# WASTE CATEGORIES
# =========================================

class_names = [
    "cardboard",
    "glass",
    "metal",
    "organic",
    "paper",
    "plastic"
]


# =========================================
# IMAGE PREPROCESSING
# =========================================

def preprocess_image(file):

    image = Image.open(
        BytesIO(file.read())
    ).convert("RGB")

    image = image.resize((224, 224))

    image_array = np.array(
        image,
        dtype=np.float32
    )

    image_array = np.expand_dims(
        image_array,
        axis=0
    )

    return image_array


# =========================================
# HOME ROUTE
# =========================================

@app.route("/", methods=["GET"])
def home():

    return jsonify({
        "success": True,
        "message": "EcoSmart AI API is Running!"
    })


# =========================================
# HEALTH CHECK ROUTE
# =========================================

@app.route("/health", methods=["GET"])
def health():

    return jsonify({
        "success": True,
        "status": "healthy",
        "message": "AI API is ready."
    })


# =========================================
# IMAGE PREDICTION ROUTE
# =========================================

@app.route("/predict", methods=["POST"])
def predict():

    # Check uploaded image

    if "image" not in request.files:

        return jsonify({
            "success": False,
            "error": "No image uploaded."
        }), 400

    file = request.files["image"]

    if file.filename == "":

        return jsonify({
            "success": False,
            "error": "No image selected."
        }), 400

    try:

        # =================================
        # STEP 1: IMAGE PREPROCESSING
        # =================================

        image_array = preprocess_image(file)

        # =================================
        # STEP 2: BINARY CLASSIFICATION
        # =================================

        binary_prediction = binary_model.predict(
            image_array,
            verbose=0
        )

        binary_output = np.array(binary_prediction)

        # This implementation expects one sigmoid output.
        if binary_output.size != 1:

            raise ValueError(
                "Unexpected Binary Model output shape."
            )

        waste_probability = float(
            binary_output.reshape(-1)[0]
        )

        if not 0 <= waste_probability <= 1:

            raise ValueError(
                "Binary Model output is not a probability."
            )

        # IMPORTANT:
        # This assumes sigmoid output:
        # 0 = Non-Waste
        # 1 = Waste
        # Confirm this mapping against training labels.

        if waste_probability < 0.5:

            return jsonify({
                "success": False,
                "status": "non_waste",
                "error": "This image is not recognized as waste."
            }), 200

        # =================================
        # STEP 3: SIX-CLASS CLASSIFICATION
        # =================================

        predictions = waste_model.predict(
            image_array,
            verbose=0
        )

        predictions = np.array(predictions)

        if predictions.shape != (1, len(class_names)):

            raise ValueError(
                "Unexpected EfficientNetB0 output shape."
            )

        predicted_index = int(
            np.argmax(predictions[0])
        )

        category = class_names[predicted_index]

        confidence = float(
            predictions[0][predicted_index] * 100
        )

        # =================================
        # STEP 4: CONFIDENCE CHECK
        # =================================

        if confidence >= 80:

            status = "normal"

        elif confidence >= 50:

            status = "low_confidence"

        else:

            return jsonify({
                "success": False,
                "status": "uncertain",
                "error": "AI cannot confidently classify this image."
            }), 200

        # =================================
        # STEP 5: RETURN RESULT
        # =================================

        return jsonify({
            "success": True,
            "status": status,
            "category": category,
            "confidence": round(confidence, 2)
        }), 200

    except UnidentifiedImageError:

        return jsonify({
            "success": False,
            "error": "Invalid image file."
        }), 400

    except Exception:

        logging.exception("Prediction failed.")

        return jsonify({
            "success": False,
            "error": "An error occurred during image classification."
        }), 500


# =========================================
# FILE SIZE ERROR HANDLER
# =========================================

@app.errorhandler(413)
def file_too_large(error):

    return jsonify({
        "success": False,
        "error": "Image size must not exceed 10 MB."
    }), 413


# =========================================
# RUN FLASK API
# =========================================

if __name__ == "__main__":

    port = int(os.environ.get("PORT", 5000))

    app.run(
        host="0.0.0.0",
        port=port,
        debug=False
    )
