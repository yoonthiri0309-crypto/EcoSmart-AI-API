
import os
import tensorflow as tf
from flask import Flask, request, jsonify
from PIL import Image
import numpy as np
from io import BytesIO

app = Flask(__name__)

# Upload size limit: 10 MB
app.config["MAX_CONTENT_LENGTH"] = 10 * 1024 * 1024

# =====================================
# LOAD BINARY WASTE / NON-WASTE MODEL
# =====================================

BINARY_MODEL_PATH = "Waste_NonWaste_Binary_Portable.keras"

binary_model = tf.keras.models.load_model(
    BINARY_MODEL_PATH,
    compile=False
)

# =====================================
# LOAD EXISTING 6-CLASS WASTE MODEL
# =====================================

MODEL_PATH = "EfficientNetB0_Final.keras"

model = tf.keras.models.load_model(
    MODEL_PATH
)

# =====================================
# WASTE CATEGORIES
# =====================================

class_names = [
    "cardboard",
    "glass",
    "metal",
    "organic",
    "paper",
    "plastic"
]

# =====================================
# HOME ROUTE
# =====================================

@app.route("/")
def home():
    return "EcoSmart AI API is Running!"

# =====================================
# IMAGE PREDICTION ROUTE
# =====================================

@app.route("/predict", methods=["POST"])
def predict():

    if "image" not in request.files:
        return jsonify({
            "error": "No image uploaded"
        }), 400

    file = request.files["image"]

    if file.filename == "":
        return jsonify({
            "error": "No image selected"
        }), 400

    try:

        # =====================================
        # READ AND PROCESS IMAGE
        # =====================================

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

        # =====================================
        # STEP 1: BINARY CLASSIFICATION
        # =====================================

        binary_prediction = binary_model.predict(
            image_array,
            verbose=0
        )

        waste_probability = float(
            binary_prediction[0][0]
        )

        # Binary model output:
        # 0 = Non-Waste
        # 1 = Waste

        if waste_probability < 0.5:

            return jsonify({
                "success": False,
                "error": "This image is not recognized as waste.",
                "status": "non_waste"
            }), 200

        # =====================================
        # STEP 2: SIX-CLASS WASTE CLASSIFICATION
        # =====================================

        predictions = model.predict(
            image_array,
            verbose=0
        )

        predicted_index = int(
            np.argmax(predictions[0])
        )

        category = class_names[predicted_index]

        confidence = float(
            predictions[0][predicted_index] * 100
        )

        # =====================================
        # STEP 3: CONFIDENCE STATUS
        # =====================================

        if confidence >= 80:

            status = "normal"

        elif confidence >= 50:

            status = "low_confidence"

        else:

            return jsonify({
                "success": False,
                "error": "AI cannot confidently classify this image.",
                "status": "uncertain"
            }), 200

        # =====================================
        # STEP 4: RETURN CLASSIFICATION RESULT
        # =====================================

        return jsonify({
            "success": True,
            "category": category,
            "confidence": round(confidence, 2),
            "status": status
        })

    except Exception as e:

        return jsonify({
            "error": str(e)
        }), 400

# =====================================
# RUN FLASK API
# =====================================

if __name__ == "__main__":
    app.run(debug=True)