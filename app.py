import psutil
import os
import os
import time
import gc
import logging

# =========================================
# TENSORFLOW CONFIGURATION
# =========================================

os.environ["CUDA_VISIBLE_DEVICES"] = "-1"
os.environ["TF_CPP_MIN_LOG_LEVEL"] = "2"

import tensorflow as tf
import numpy as np

from flask import Flask, request, jsonify
from PIL import Image, UnidentifiedImageError
from io import BytesIO

# =========================================
# LOGGING
# =========================================

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s - %(levelname)s - %(message)s"
)

logger = logging.getLogger(__name__)

# =========================================
# TENSORFLOW CPU THREADS
# =========================================

try:
    tf.config.threading.set_intra_op_parallelism_threads(1)
    tf.config.threading.set_inter_op_parallelism_threads(1)

except RuntimeError:
    logger.warning("TensorFlow threading was already initialized.")

# =========================================
# FLASK CONFIGURATION
# =========================================

app = Flask(__name__)

app.config["MAX_CONTENT_LENGTH"] = 10 * 1024 * 1024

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
# LOAD AI MODELS ONCE
# =========================================

try:

    logger.info("Loading Binary Model...")

    binary_model = tf.keras.models.load_model(
        BINARY_MODEL_PATH,
        compile=False
    )

    logger.info("Binary Model Loaded Successfully!")

    logger.info("Loading EfficientNetB0 Model...")

    waste_model = tf.keras.models.load_model(
        WASTE_MODEL_PATH,
        compile=False
    )

    logger.info("EfficientNetB0 Model Loaded Successfully!")

except Exception:

    logger.exception("Failed to load AI models.")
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

    with Image.open(BytesIO(file.read())) as image:

        image = image.convert("RGB")
        image = image.resize((224, 224))

        image_array = np.asarray(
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

    image_array = None
    image_tensor = None
    binary_prediction = None
    predictions = None

    request_start = time.time()

    try:

        # =================================
        # STEP 1: IMAGE PREPROCESSING
        # =================================

        step_start = time.time()

        logger.info("STARTING IMAGE PREPROCESSING")

        image_array = preprocess_image(file)

        image_tensor = tf.convert_to_tensor(
            image_array,
            dtype=tf.float32
        )

        logger.info(
            "IMAGE PREPROCESSING FINISHED: %.2f seconds",
            time.time() - step_start
        )

        # =================================
        # STEP 2: BINARY CLASSIFICATION
        # =================================

        step_start = time.time()

        logger.info("STARTING BINARY INFERENCE")

        binary_prediction = binary_model(
            image_tensor,
            training=False
        ).numpy()

        logger.info(
            "BINARY INFERENCE FINISHED: %.2f seconds",
            time.time() - step_start
        )

        if binary_prediction.size != 1:

            raise ValueError(
                "Unexpected Binary Model output shape."
            )

        waste_probability = float(
            binary_prediction.reshape(-1)[0]
        )

        if not 0 <= waste_probability <= 1:

            raise ValueError(
                "Binary Model output is not a probability."
            )

        # 0 = Non-Waste
        # 1 = Waste

        if waste_probability < 0.5:

            logger.info("NON-WASTE IMAGE DETECTED")

            return jsonify({
                "success": False,
                "status": "non_waste",
                "error": "This image is not recognized as waste."
            }), 200

        # =================================
        # STEP 3: EFFICIENTNET CLASSIFICATION
        # =================================

        step_start = time.time()

        logger.info("STARTING EFFICIENTNET INFERENCE")

        predictions = waste_model(
            image_tensor,
            training=False
        ).numpy()

        logger.info(
            "EFFICIENTNET INFERENCE FINISHED: %.2f seconds",
            time.time() - step_start
        )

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

            logger.info("UNCERTAIN CLASSIFICATION")

            return jsonify({
                "success": False,
                "status": "uncertain",
                "error": "AI cannot confidently classify this image."
            }), 200

        # =================================
        # STEP 5: RETURN RESULT
        # =================================

        logger.info(
            "PREDICTION COMPLETED: %s (%.2f%%)",
            category,
            confidence
        )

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

        logger.exception("Prediction failed.")

        return jsonify({
            "success": False,
            "error": "An error occurred during image classification."
        }), 500

    finally:

        image_array = None
        image_tensor = None
        binary_prediction = None
        predictions = None

        gc.collect()

        logger.info(
            "TOTAL REQUEST TIME: %.2f seconds",
            time.time() - request_start
        )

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
