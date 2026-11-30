
import os
os.environ["TF_CPP_MIN_LOG_LEVEL"] = "2"

import json
import time
import argparse
from pathlib import Path

import numpy as np
import pandas as pd
import tensorflow as tf
import matplotlib.pyplot as plt

from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    classification_report,
    confusion_matrix,
    ConfusionMatrixDisplay
)

layers = tf.keras.layers
models = tf.keras.models
MobileNetV2 = tf.keras.applications.MobileNetV2
EarlyStopping = tf.keras.callbacks.EarlyStopping
ModelCheckpoint = tf.keras.callbacks.ModelCheckpoint
ReduceLROnPlateau = tf.keras.callbacks.ReduceLROnPlateau


# ==========================================
# CONFIGURATION
# ==========================================

IMG_SIZE = 160
BATCH_SIZE = 16
EPOCHS = 5

DATA = Path("dataset/processed")
MODEL_DIR = Path("models")
REPORT_DIR = Path("reports")

MODEL_DIR.mkdir(exist_ok=True)
REPORT_DIR.mkdir(exist_ok=True)

SEED = 42

tf.keras.utils.set_random_seed(SEED)


# ==========================================
# LOAD DATASET
# ==========================================

def load_data():

    for split in ["train", "val", "test"]:
        if not (DATA / split).exists():
            raise FileNotFoundError(
                f"Missing dataset folder: {DATA / split}"
            )

    train_ds = tf.keras.utils.image_dataset_from_directory(
        DATA / "train",
        image_size=(IMG_SIZE, IMG_SIZE),
        batch_size=BATCH_SIZE,
        label_mode="int",
        shuffle=True,
        seed=SEED
    )

    val_ds = tf.keras.utils.image_dataset_from_directory(
        DATA / "val",
        image_size=(IMG_SIZE, IMG_SIZE),
        batch_size=BATCH_SIZE,
        label_mode="int",
        shuffle=False
    )

    test_ds = tf.keras.utils.image_dataset_from_directory(
        DATA / "test",
        image_size=(IMG_SIZE, IMG_SIZE),
        batch_size=BATCH_SIZE,
        label_mode="int",
        shuffle=False
    )

    class_names = train_ds.class_names

    if len(class_names) != 38:
        raise ValueError(
            f"Expected 38 classes, found {len(class_names)}"
        )

    if val_ds.class_names != class_names:
        raise ValueError("Training and validation classes differ.")

    if test_ds.class_names != class_names:
        raise ValueError("Training and testing classes differ.")

    print("\nTotal classes:", len(class_names))
    print("Image size:", IMG_SIZE)
    print("Batch size:", BATCH_SIZE)

    # Memory-efficient data pipeline.
    # Do not cache the entire dataset in RAM.

    options = tf.data.Options()
    options.experimental_deterministic = True

    train_ds = train_ds.with_options(options)
    val_ds = val_ds.with_options(options)
    test_ds = test_ds.with_options(options)

    AUTOTUNE = tf.data.AUTOTUNE

    train_ds = train_ds.prefetch(AUTOTUNE)
    val_ds = val_ds.prefetch(AUTOTUNE)
    test_ds = test_ds.prefetch(AUTOTUNE)

    return train_ds, val_ds, test_ds, class_names


# ==========================================
# BUILD MOBILENETV2 MODEL
# ==========================================

def build_model(number_classes):

    inputs = layers.Input(
        shape=(IMG_SIZE, IMG_SIZE, 3)
    )

    # Data augmentation
    x = layers.RandomFlip("horizontal")(inputs)
    x = layers.RandomRotation(0.08)(x)
    x = layers.RandomZoom(0.08)(x)

    # MobileNetV2 preprocessing
    x = tf.keras.applications.mobilenet_v2.preprocess_input(x)

    # Pretrained ImageNet model
    base_model = MobileNetV2(
        weights="imagenet",
        include_top=False,
        input_shape=(IMG_SIZE, IMG_SIZE, 3)
    )

    # Freeze pretrained layers
    base_model.trainable = False

    x = base_model(x, training=False)

    x = layers.GlobalAveragePooling2D()(x)

    x = layers.Dropout(0.30)(x)

    outputs = layers.Dense(
        number_classes,
        activation="softmax",
        name="predictions"
    )(x)

    model = models.Model(
        inputs=inputs,
        outputs=outputs
    )

    model.compile(
        optimizer=tf.keras.optimizers.Adam(
            learning_rate=0.001
        ),
        loss="sparse_categorical_crossentropy",
        metrics=["accuracy"]
    )

    return model


# ==========================================
# SAVE TRAINING GRAPHS
# ==========================================

def save_training_graphs(history):

    history_data = history.history

    plt.figure(figsize=(9, 5))

    plt.plot(history_data["accuracy"], label="Training Accuracy")
    plt.plot(history_data["val_accuracy"], label="Validation Accuracy")

    plt.title("MobileNetV2 Training and Validation Accuracy")
    plt.xlabel("Epoch")
    plt.ylabel("Accuracy")
    plt.legend()
    plt.grid(True)

    plt.tight_layout()
    plt.savefig(REPORT_DIR / "accuracy_graph.png")
    plt.close()

    plt.figure(figsize=(9, 5))

    plt.plot(history_data["loss"], label="Training Loss")
    plt.plot(history_data["val_loss"], label="Validation Loss")

    plt.title("MobileNetV2 Training and Validation Loss")
    plt.xlabel("Epoch")
    plt.ylabel("Loss")
    plt.legend()
    plt.grid(True)

    plt.tight_layout()
    plt.savefig(REPORT_DIR / "loss_graph.png")
    plt.close()


# ==========================================
# MAIN TRAINING FUNCTION
# ==========================================

def main():

    global BATCH_SIZE

    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--epochs",
        type=int,
        default=EPOCHS
    )

    parser.add_argument(
        "--batch-size",
        type=int,
        default=BATCH_SIZE
    )

    args = parser.parse_args()

    BATCH_SIZE = args.batch_size

    print("\n================================")
    print("PLANT DISEASE CLASSIFICATION")
    print("MobileNetV2 Transfer Learning")
    print("================================")

    print("TensorFlow:", tf.__version__)
    print("GPU:", tf.config.list_physical_devices("GPU"))

    # Load datasets
    train_ds, val_ds, test_ds, class_names = load_data()

    # Save class names
    with open(MODEL_DIR / "class_names.json", "w") as f:
        json.dump(class_names, f, indent=2)

    # Build model
    model = build_model(len(class_names))

    model.summary()

    model_path = MODEL_DIR / "mobilenet.keras"

    callbacks = [

        EarlyStopping(
            monitor="val_loss",
            patience=2,
            restore_best_weights=True,
            verbose=1
        ),

        ReduceLROnPlateau(
            monitor="val_loss",
            factor=0.5,
            patience=1,
            min_lr=0.00001,
            verbose=1
        ),

        ModelCheckpoint(
            filepath=model_path,
            monitor="val_loss",
            save_best_only=True,
            verbose=1
        )
    ]

    # Training
    print("\nStarting training...\n")

    start_time = time.time()

    history = model.fit(
        train_ds,
        validation_data=val_ds,
        epochs=args.epochs,
        callbacks=callbacks,
        verbose=1
    )

    training_time = time.time() - start_time

    save_training_graphs(history)

    # Load best checkpoint
    model = tf.keras.models.load_model(model_path)

    # Testing
    print("\nEvaluating test dataset...")

    y_true = np.concatenate([
        labels.numpy()
        for _, labels in test_ds
    ])

    start_time = time.time()

    probabilities = model.predict(
        test_ds,
        verbose=1
    )

    inference_time = time.time() - start_time

    y_pred = np.argmax(probabilities, axis=1)

    # Evaluation metrics
    metrics = {
        "model": "MobileNetV2",
        "number_of_classes": len(class_names),
        "image_size": IMG_SIZE,
        "batch_size": BATCH_SIZE,
        "accuracy": accuracy_score(y_true, y_pred),
        "precision_macro": precision_score(
            y_true, y_pred,
            average="macro",
            zero_division=0
        ),
        "recall_macro": recall_score(
            y_true, y_pred,
            average="macro",
            zero_division=0
        ),
        "f1_macro": f1_score(
            y_true, y_pred,
            average="macro",
            zero_division=0
        ),
        "training_time_seconds": training_time,
        "test_inference_time_seconds": inference_time
    }

    print("\n========== TEST RESULTS ==========")

    for key, value in metrics.items():
        print(f"{key}: {value}")

    # Save metrics
    pd.DataFrame([metrics]).to_csv(
        REPORT_DIR / "mobilenet_metrics.csv",
        index=False
    )

    # Classification report
    report = classification_report(
        y_true,
        y_pred,
        labels=np.arange(len(class_names)),
        target_names=class_names,
        zero_division=0
    )

    (REPORT_DIR / "classification_report.txt").write_text(
        report,
        encoding="utf-8"
    )

    # Confusion matrix
    cm = confusion_matrix(
        y_true,
        y_pred,
        labels=np.arange(len(class_names))
    )

    fig, ax = plt.subplots(figsize=(18, 16))

    ConfusionMatrixDisplay(
        confusion_matrix=cm,
        display_labels=class_names
    ).plot(
        ax=ax,
        xticks_rotation=90,
        colorbar=False,
        cmap="Blues"
    )

    plt.title("MobileNetV2 - Confusion Matrix")
    plt.tight_layout()

    plt.savefig(
        REPORT_DIR / "confusion_matrix.png",
        dpi=200
    )

    plt.close()

    # Save model configuration
    config = {
        "model": "mobilenet",
        "target_layer": "out_relu",
        "image_size": IMG_SIZE,
        "number_of_classes": len(class_names)
    }

    with open(MODEL_DIR / "model_config.json", "w") as f:
        json.dump(config, f, indent=2)

    print("\n================================")
    print("TRAINING COMPLETED")
    print("================================")

    print("\nSaved model:", model_path)
    print("Saved class names:", MODEL_DIR / "class_names.json")
    print("Saved reports:", REPORT_DIR)


if __name__ == "__main__":
    main()
