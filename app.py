
import json
import io
import base64
from pathlib import Path

import numpy as np
import tensorflow as tf

from PIL import Image
from flask import Flask, render_template, request
from werkzeug.utils import secure_filename

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt


# ==============================================
# FLASK CONFIGURATION
# ==============================================

app = Flask(__name__)

app.config["MAX_CONTENT_LENGTH"] = 10 * 1024 * 1024

MODEL_DIR = Path("models")
UPLOAD_DIR = Path("uploads")

UPLOAD_DIR.mkdir(exist_ok=True)

# ==============================================
# LOAD MODEL CONFIGURATION
# ==============================================

with open(MODEL_DIR / "class_names.json", "r") as f:
    CLASS_NAMES = json.load(f)

with open(MODEL_DIR / "model_config.json", "r") as f:
    CONFIG = json.load(f)

IMAGE_SIZE = (
    int(CONFIG["image_size"]),
    int(CONFIG["image_size"])
)

MODEL_PATH = MODEL_DIR / f"{CONFIG['model']}.keras"

if not MODEL_PATH.exists():
    raise FileNotFoundError(
        f"Trained model not found: {MODEL_PATH}"
    )

MODEL = tf.keras.models.load_model(MODEL_PATH)

print("\nModel loaded successfully.")
print("Model:", CONFIG["model"])
print("Image size:", IMAGE_SIZE)
print("Number of classes:", len(CLASS_NAMES))


# ==============================================
# IMAGE PREPROCESSING
# ==============================================

def prepare_image(image):

    image = image.convert("RGB")
    image = image.resize(
        (IMAGE_SIZE[1], IMAGE_SIZE[0])
    )

    image_array = np.array(
        image,
        dtype=np.float32
    )

    image_array = np.expand_dims(
        image_array,
        axis=0
    )

    return image_array


# ==============================================
# FIND MOBILENET BACKBONE
# ==============================================

def get_backbone():

    for layer in MODEL.layers:

        if isinstance(layer, tf.keras.Model):

            if CONFIG["model"] == "mobilenet":
                if "mobilenet" in layer.name.lower():
                    return layer

    raise ValueError(
        "MobileNetV2 backbone not found in model."
    )


# ==============================================
# GRAD-CAM
# ==============================================

def gradcam(image_array, class_index):

    backbone = get_backbone()

    target_layer_name = CONFIG["target_layer"]

    target_layer = backbone.get_layer(
        target_layer_name
    )

    # Intermediate feature extraction model
    feature_model = tf.keras.Model(
        inputs=backbone.input,
        outputs=[
            target_layer.output,
            backbone.output
        ]
    )

    # Rebuild the outer model with feature maps
    inputs = MODEL.inputs[0]

    x = inputs
    feature_maps = None
    backbone_found = False

    for layer in MODEL.layers:

        if isinstance(layer, tf.keras.layers.InputLayer):
            continue

        if layer is backbone:

            feature_maps, x = feature_model(
                x,
                training=False
            )

            backbone_found = True

        else:

            x = layer(
                x,
                training=False
            )

    if not backbone_found:
        raise ValueError(
            "Could not connect MobileNetV2 to Grad-CAM."
        )

    grad_model = tf.keras.Model(
        inputs=inputs,
        outputs=[
            feature_maps,
            x
        ]
    )

    image_tensor = tf.convert_to_tensor(
        image_array,
        dtype=tf.float32
    )

    # Gradient calculation
    with tf.GradientTape() as tape:

        conv_output, predictions = grad_model(
            image_tensor,
            training=False
        )

        loss = predictions[:, class_index]

    gradients = tape.gradient(
        loss,
        conv_output
    )

    if gradients is None:
        raise ValueError(
            "Grad-CAM gradients could not be calculated."
        )

    # Importance weights
    weights = tf.reduce_mean(
        gradients,
        axis=(1, 2)
    )

    # Weighted feature maps
    heatmap = tf.reduce_sum(
        conv_output[0] * weights[0],
        axis=-1
    )

    heatmap = tf.maximum(
        heatmap,
        0
    )

    heatmap_max = tf.reduce_max(heatmap)

    heatmap = heatmap / (
        heatmap_max + 1e-8
    )

    return heatmap.numpy()


# ==============================================
# GENERATE HEATMAP IMAGE
# ==============================================

def save_heatmap(original, heatmap):

    original = original.convert("RGB")

    original = original.resize(
        (IMAGE_SIZE[1], IMAGE_SIZE[0])
    )

    heatmap = tf.image.resize(
        heatmap[..., np.newaxis],
        IMAGE_SIZE
    ).numpy().squeeze()

    fig, ax = plt.subplots(figsize=(6, 6))

    ax.imshow(original)

    ax.imshow(
        heatmap,
        cmap="jet",
        alpha=0.40
    )

    ax.axis("off")

    output = io.BytesIO()

    fig.savefig(
        output,
        format="png",
        bbox_inches="tight",
        pad_inches=0
    )

    plt.close(fig)

    output.seek(0)

    return output


# ==============================================
# HOME PAGE AND PREDICTION
# ==============================================

@app.route("/", methods=["GET", "POST"])
def index():

    result = None
    confidence = None
    heatmap_url = None
    error = None

    if request.method == "POST":

        file = request.files.get("image")

        if not file or not file.filename:

            error = "Please select a leaf image."

        else:

            filename = secure_filename(
                file.filename
            )

            allowed_extensions = {
                ".jpg",
                ".jpeg",
                ".png",
                ".bmp"
            }

            if Path(filename).suffix.lower() not in allowed_extensions:

                error = (
                    "Please upload JPG, JPEG, PNG or BMP image."
                )

            else:

                try:

                    # Read image
                    image = Image.open(
                        file.stream
                    ).convert("RGB")

                    # Prepare image
                    image_array = prepare_image(image)

                    # Model prediction
                    predictions = MODEL.predict(
                        image_array,
                        verbose=0
                    )[0]

                    class_index = int(
                        np.argmax(predictions)
                    )

                    result = CLASS_NAMES[class_index]

                    confidence = round(
                        float(predictions[class_index]) * 100,
                        2
                    )

                    # Generate Grad-CAM
                    heatmap = gradcam(
                        image_array,
                        class_index
                    )

                    # Create heatmap image
                    output = save_heatmap(
                        image,
                        heatmap
                    )

                    # Convert to Base64
                    heatmap_url = (
                        "data:image/png;base64,"
                        + base64.b64encode(
                            output.getvalue()
                        ).decode("utf-8")
                    )

                except Exception as exc:

                    print(
                        "Prediction/Grad-CAM error:",
                        repr(exc)
                    )

                    error = (
                        "Image processing failed: "
                        + str(exc)
                    )

    return render_template(
        "index.html",
        result=result,
        confidence=confidence,
        heatmap_url=heatmap_url,
        error=error
    )


# ==============================================
# FILE SIZE ERROR HANDLER
# ==============================================

@app.errorhandler(413)
def file_too_large(error):

    return render_template(
        "index.html",
        result=None,
        confidence=None,
        heatmap_url=None,
        error="Image size exceeds the 10 MB limit."
    ), 413


# ==============================================
# RUN APPLICATION
# ==============================================

if __name__ == "__main__":

    app.run(
        host="127.0.0.1",
        port=5000,
        debug=False
    )
