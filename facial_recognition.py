import argparse
from pathlib import Path

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
from sklearn.preprocessing import LabelEncoder
from tensorflow import keras
from tensorflow.keras import layers
from tensorflow.keras.utils import to_categorical


def infer_image_shape(flat_size):
    if flat_size == 112 * 92:
        return 112, 92

    side = int(flat_size**0.5)
    if side * side != flat_size:
        raise ValueError(
            f"Cannot infer image dimensions from {flat_size} flattened pixels"
        )
    return side, side


def load_data(npz_path):
    path = Path(npz_path)
    if not path.is_file():
        raise FileNotFoundError(
            f"{path} not found. Download the ORL face database, prepare "
            "trainX/trainY/testX/testY arrays, and place the NPZ at this path."
        )

    with np.load(path, allow_pickle=False) as data:
        required = {"trainX", "trainY", "testX", "testY"}
        if not required.issubset(data.files):
            raise KeyError(
                f"{path} must contain trainX, trainY, testX, and testY"
            )
        return (
            data["trainX"],
            data["trainY"],
            data["testX"],
            data["testY"],
        )


def build_model(image_shape, class_count):
    model = keras.Sequential(
        [
            keras.Input(shape=image_shape + (1,), name="face"),
            layers.Rescaling(1.0 / 255.0),
            layers.Conv2D(32, (3, 3), activation="relu", padding="same"),
            layers.MaxPooling2D((2, 2)),
            layers.Conv2D(64, (3, 3), activation="relu", padding="same"),
            layers.MaxPooling2D((2, 2)),
            layers.Conv2D(128, (3, 3), activation="relu", padding="same"),
            layers.MaxPooling2D((2, 2)),
            layers.Flatten(),
            layers.Dense(128, activation="relu"),
            layers.Dropout(0.3),
            layers.Dense(class_count, activation="softmax"),
        ]
    )
    model.compile(
        optimizer="adam",
        loss="categorical_crossentropy",
        metrics=["accuracy"],
    )
    return model


def main():
    parser = argparse.ArgumentParser(description="Train a facial recognition CNN")
    parser.add_argument("--data", default="ORL_faces.npz")
    parser.add_argument("--epochs", type=int, default=10)
    parser.add_argument("--model-output", default="facial_recognition.keras")
    parser.add_argument("--plot-output", default="training_history.png")
    args = parser.parse_args()

    train_x, train_y, test_x, test_y = load_data(args.data)
    image_shape = infer_image_shape(train_x.shape[1])
    height, width = image_shape

    encoder = LabelEncoder()
    train_labels = encoder.fit_transform(train_y)
    test_labels = encoder.transform(test_y)
    train_categorical = to_categorical(train_labels)
    test_categorical = to_categorical(test_labels)

    train_images = np.asarray(train_x, dtype="float32").reshape(
        (-1, height, width, 1)
    )
    test_images = np.asarray(test_x, dtype="float32").reshape(
        (-1, height, width, 1)
    )

    model = build_model(image_shape, len(encoder.classes_))
    model.summary()
    history = model.fit(
        train_images,
        train_categorical,
        epochs=args.epochs,
        validation_split=0.2,
        verbose=2,
    )

    test_loss, test_accuracy = model.evaluate(test_images, test_categorical, verbose=0)
    print(f"Test accuracy: {test_accuracy:.4f}")
    print(f"Test loss: {test_loss:.4f}")
    model.save(args.model_output)

    figure, axes = plt.subplots(1, 2, figsize=(12, 4))
    axes[0].plot(history.history["accuracy"], label="Training")
    axes[0].plot(history.history["val_accuracy"], label="Validation")
    axes[0].set_title("Accuracy")
    axes[0].legend()
    axes[1].plot(history.history["loss"], label="Training")
    axes[1].plot(history.history["val_loss"], label="Validation")
    axes[1].set_title("Loss")
    axes[1].legend()
    figure.tight_layout()
    figure.savefig(args.plot_output)


if __name__ == "__main__":
    main()
