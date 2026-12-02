
import os
import gc
import time
import logging
import psutil

# -----------------------------------------
# ENVIRONMENT SETTINGS
# -----------------------------------------

os.environ["CUDA_VISIBLE_DEVICES"] = "-1"
os.environ["TF_CPP_MIN_LOG_LEVEL"] = "2"

import numpy as np
import tensorflow as tf

from flask import Flask, request, jsonify
from PIL import Image
from io import BytesIO


# -----------------------------------------
# TENSORFLOW CPU SETTINGS
# -----------------------------------------

try:
    tf.config.threading.set_intra_op_parallelism_threads(1)
    tf.config.threading.set_inter_op_parallelism_threads(1)
except RuntimeError:
    pass


# -----------------------------------------
# FLASK CONFIGURATION
# -----------------------------------------

app = Flask(__name__)

app.config["MAX_CONTENT_LENGTH"] = 10 * 1024 * 1024

BASE_DIR = os.path.dirname(os.path.abspath(__file__))

BINARY_MODEL_PATH = os.path.join(
    BASE_DIR,
    "Waste_NonWaste_Binary_Portable.keras"
)

WASTE_MODEL_PATH = os.path.join(
    BASE_DIR,
    "EfficientNetB0_Final.keras"
)

IMAGE_SIZE = (224, 224)

CLASS_NAMES = [
    "cardboard",
    "glass",
    "metal",
    "organic",
    "paper",
    "plastic"
]

BINARY_THRESHOLD = 0.5

NORMAL_THRESHOLD = 80
LOW_CONFIDENCE_THRESHOLD = 50


# -----------------------------------------
# LOGGING CONFIGURATION
# -----------------------------------------

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s - %(levelname)s - %(message)s"
)


# -----------------------------------------
# MEMORY LOGGING FUNCTION
# -----------------------------------------

def log_memory_usage(stage=""):

    try:
        process = psutil.Process(os.getpid())

        memory_mb = (
            process.memory_info().rss / (1024 * 1024)
        )

        logging.info(
            f"MEMORY USAGE [{stage}]: {memory_mb:.2f} MB"
        )

    except Exception as e:

        logging.warning(
            f"Unable to read memory usage: {str(e)}"
        )


# -----------------------------------------
# LOAD BINARY MODEL
# -----------------------------------------

logging.info("Loading Binary Model...")

binary_model = tf.keras.models.load_model(
    BINARY_MODEL_PATH,
    compile=False
)

logging.info("Binary Model Loaded Successfully!")

log_memory_usage("AFTER BINARY MODEL LOADING")


# -----------------------------------------
# LOAD EFFICIENTNET MODEL
# -----------------------------------------

logging.info("Loading EfficientNetB0 Model...")

waste_model = tf.keras.models.load_model(
    WASTE_MODEL_PATH,
    compile=False
)

logging.info("EfficientNetB0 Model Loaded Successfully!")

log_memory_usage("AFTER BOTH MODELS LOADING")


# -----------------------------------------
# ROOT ROUTE
# -----------------------------------------

@app.route("/", methods=["GET"])
def home():

    return jsonify({
        "success": True,
        "message": "EcoSmart AI Waste Classification API is running."
    }), 200


# -----------------------------------------
# HEALTH CHECK ROUTE
# -----------------------------------------

@app.route("/health", methods=["GET"])
def health():

    return jsonify({
        "success": True,
        "status": "healthy",
        "message": "AI API is ready."
    }), 200


# -----------------------------------------
# IMAGE PREPROCESSING
# -----------------------------------------

def preprocess_image(image_file):

    image = Image.open(
        BytesIO(image_file.read())
    )

    image = image.convert("RGB")

    image = image.resize(
        IMAGE_SIZE,
        Image.Resampling.BILINEAR
    )

    image_array = np.asarray(
        image,
        dtype=np.float32
    )

    image_tensor = np.expand_dims(
        image_array,
        axis=0
    )

    return image_tensor


# -----------------------------------------
# PREDICTION ROUTE
# -----------------------------------------

@app.route("/predict", methods=["POST"])
def predict():

    request_start = time.time()

    image_tensor = None
    binary_prediction = None
    predictions = None

    try:

        # ---------------------------------
        # CHECK IMAGE FILE
        # ---------------------------------

        if "image" not in request.files:

            return jsonify({
                "success": False,
                "error": "No image file provided.",
                "status": "error"
            }), 400

        image_file = request.files["image"]

        if image_file.filename == "":

            return jsonify({
                "success": False,
                "error": "No image selected.",
                "status": "error"
            }), 400

        # ---------------------------------
        # IMAGE PREPROCESSING
        # ---------------------------------

        logging.info("STARTING IMAGE PREPROCESSING")

        preprocessing_start = time.time()

        image_tensor = preprocess_image(image_file)

        preprocessing_time = (
            time.time() - preprocessing_start
        )

        logging.info(
            f"IMAGE PREPROCESSING FINISHED: "
            f"{preprocessing_time:.2f} seconds"
        )

        log_memory_usage("AFTER PREPROCESSING")


        # ---------------------------------
        # BINARY MODEL INFERENCE
        # ---------------------------------

        logging.info("STARTING BINARY INFERENCE")

        binary_start = time.time()

        binary_prediction = binary_model(
            image_tensor,
            training=False
        ).numpy()

        binary_time = time.time() - binary_start

        logging.info(
            f"BINARY INFERENCE FINISHED: "
            f"{binary_time:.2f} seconds"
        )

        log_memory_usage("AFTER BINARY INFERENCE")


        # ---------------------------------
        # BINARY CLASSIFICATION
        # 0 = NON-WASTE
        # 1 = WASTE
        # ---------------------------------

        binary_score = float(
            np.squeeze(binary_prediction)
        )

        if binary_score < BINARY_THRESHOLD:

            logging.info(
                "IMAGE CLASSIFIED AS NON-WASTE"
            )

            return jsonify({
                "success": False,
                "error": "This image is not recognized as waste.",
                "status": "non_waste"
            }), 200


        # ---------------------------------
        # EFFICIENTNET INFERENCE
        # ---------------------------------

        logging.info(
            "STARTING EFFICIENTNET INFERENCE"
        )

        efficientnet_start = time.time()

        predictions = waste_model(
            image_tensor,
            training=False
        ).numpy()

        efficientnet_time = (
            time.time() - efficientnet_start
        )

        logging.info(
            f"EFFICIENTNET INFERENCE FINISHED: "
            f"{efficientnet_time:.2f} seconds"
        )

        log_memory_usage("AFTER EFFICIENTNET INFERENCE")


        # ---------------------------------
        # GET PREDICTED CATEGORY
        # ---------------------------------

        predicted_index = int(
            np.argmax(predictions[0])
        )

        confidence = float(
            predictions[0][predicted_index] * 100
        )

        predicted_category = CLASS_NAMES[
            predicted_index
        ]


        # ---------------------------------
        # CONFIDENCE THRESHOLD
        # ---------------------------------

        if confidence < LOW_CONFIDENCE_THRESHOLD:

            logging.info(
                f"UNCERTAIN PREDICTION: "
                f"{confidence:.2f}%"
            )

            return jsonify({
                "success": False,
                "error": "AI cannot confidently classify this image.",
                "status": "uncertain"
            }), 200


        elif confidence < NORMAL_THRESHOLD:

            classification_status = "low_confidence"


        else:

            classification_status = "normal"


        # ---------------------------------
        # SUCCESS RESPONSE
        # ---------------------------------

        logging.info(
            f"PREDICTION COMPLETED: "
            f"{predicted_category} ({confidence:.2f}%)"
        )

        logging.info(
            f"CLASSIFICATION STATUS: "
            f"{classification_status}"
        )

        log_memory_usage("AFTER PREDICTION")

        total_time = time.time() - request_start

        logging.info(
            f"TOTAL REQUEST TIME: "
            f"{total_time:.2f} seconds"
        )

        return jsonify({

            "success": True,

            "category": predicted_category,

            "confidence": round(confidence, 2),

            "status": classification_status

        }), 200


    except Exception as e:

        logging.exception(
            "PREDICTION ERROR"
        )

        return jsonify({

            "success": False,

            "error": str(e),

            "status": "error"

        }), 500


    finally:

        # ---------------------------------
        # CLEANUP
        # ---------------------------------

        image_tensor = None
        binary_prediction = None
        predictions = None

        gc.collect()

        log_memory_usage("AFTER GARBAGE COLLECTION")


# -----------------------------------------
# FILE TOO LARGE ERROR
# -----------------------------------------

@app.errorhandler(413)
def file_too_large(error):

    return jsonify({

        "success": False,

        "error": "Image size exceeds the 10MB limit.",

        "status": "error"

    }), 413


# -----------------------------------------
# RUN APPLICATION
# -----------------------------------------

if __name__ == "__main__":

    port = int(
        os.environ.get("PORT", 10000)
    )

    app.run(
        host="0.0.0.0",
        port=port,
        debug=False
    )
