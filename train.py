"""Train and evaluate a simple MobileNetV2 fire image classifier."""

import argparse
import csv
import json
import os
import random
from pathlib import Path

os.environ["TF_CPP_MIN_LOG_LEVEL"] = "2"
os.environ["MPLCONFIGDIR"] = str(Path(".matplotlib_cache").resolve())

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import tensorflow as tf
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
)


SEED = 42
IMAGE_SIZE = (224, 224)
BATCH_SIZE = 32
CLASS_NAMES = ["No Fire", "Fire"]
FIRE_THRESHOLD = 0.5


def set_random_seeds():
    random.seed(SEED)
    np.random.seed(SEED)
    tf.random.set_seed(SEED)


def count_images(directory):
    return sum(1 for path in directory.rglob("*") if path.is_file())


def check_dataset(dataset_directory):
    """Check that every expected dataset folder exists and contains images."""
    for split in ("train", "validation", "test"):
        for label in CLASS_NAMES:
            folder = dataset_directory / split / label
            if not folder.is_dir():
                raise SystemExit(
                    f"Dataset folder not found: {folder}. Run prepare_dataset.py first."
                )
            if count_images(folder) == 0:
                raise SystemExit(f"Dataset folder is empty: {folder}")


def load_datasets(dataset_directory):
    """Load folders with the explicit mapping No Fire=0 and Fire=1."""
    common_options = {
        "labels": "inferred",
        "label_mode": "binary",
        "class_names": CLASS_NAMES,
        "image_size": IMAGE_SIZE,
        "batch_size": BATCH_SIZE,
    }

    train_dataset = tf.keras.utils.image_dataset_from_directory(
        dataset_directory / "train",
        shuffle=True,
        seed=SEED,
        **common_options,
    )
    validation_dataset = tf.keras.utils.image_dataset_from_directory(
        dataset_directory / "validation",
        shuffle=False,
        **common_options,
    )
    test_dataset = tf.keras.utils.image_dataset_from_directory(
        dataset_directory / "test",
        shuffle=False,
        **common_options,
    )

    test_paths = list(test_dataset.file_paths)
    autotune = tf.data.AUTOTUNE
    return (
        train_dataset.prefetch(autotune),
        validation_dataset.prefetch(autotune),
        test_dataset.prefetch(autotune),
        test_paths,
    )


def calculate_class_weights(dataset_directory):
    """Give the smaller class more importance during training."""
    no_fire_count = count_images(dataset_directory / "train" / "No Fire")
    fire_count = count_images(dataset_directory / "train" / "Fire")
    total = no_fire_count + fire_count
    weights = {
        0: total / (2 * no_fire_count),
        1: total / (2 * fire_count),
    }
    return weights, {"No Fire": no_fire_count, "Fire": fire_count}


def build_model():
    """Create a small classifier on top of frozen MobileNetV2 features."""
    augmentation = tf.keras.Sequential(
        [
            tf.keras.layers.RandomFlip("horizontal"),
            tf.keras.layers.RandomRotation(0.05),
            tf.keras.layers.RandomZoom(0.10),
        ],
        name="light_augmentation",
    )

    # Load the pretrained MobileNetV2 model without its original classifier.
    base_model = tf.keras.applications.MobileNetV2(
        input_shape=IMAGE_SIZE + (3,),
        include_top=False,
        weights="imagenet",
    )
    base_model.trainable = False

    inputs = tf.keras.Input(shape=IMAGE_SIZE + (3,), name="image")
    x = augmentation(inputs)
    x = tf.keras.applications.mobilenet_v2.preprocess_input(x)
    x = base_model(x, training=False)
    x = tf.keras.layers.GlobalAveragePooling2D()(x)
    x = tf.keras.layers.Dropout(0.2)(x)
    outputs = tf.keras.layers.Dense(1, activation="sigmoid", name="fire_probability")(x)
    model = tf.keras.Model(inputs, outputs, name="fire_detector")

    model.compile(
        optimizer=tf.keras.optimizers.Adam(learning_rate=0.001),
        loss="binary_crossentropy",
        metrics=["accuracy"],
    )
    return model, base_model


def plot_history(history, results_directory):
    history_values = history.history
    epochs = range(1, len(history_values["loss"]) + 1)

    plt.figure(figsize=(8, 5))
    plt.plot(epochs, history_values["accuracy"], marker="o", label="Training accuracy")
    plt.plot(epochs, history_values["val_accuracy"], marker="o", label="Validation accuracy")
    plt.xlabel("Epoch")
    plt.ylabel("Accuracy")
    plt.title("Training and Validation Accuracy")
    plt.ylim(0, 1)
    plt.grid(alpha=0.3)
    plt.legend()
    plt.tight_layout()
    plt.savefig(results_directory / "training_accuracy.png", dpi=160)
    plt.close()

    plt.figure(figsize=(8, 5))
    plt.plot(epochs, history_values["loss"], marker="o", label="Training loss")
    plt.plot(epochs, history_values["val_loss"], marker="o", label="Validation loss")
    plt.xlabel("Epoch")
    plt.ylabel("Binary cross-entropy loss")
    plt.title("Training and Validation Loss")
    plt.grid(alpha=0.3)
    plt.legend()
    plt.tight_layout()
    plt.savefig(results_directory / "training_loss.png", dpi=160)
    plt.close()


def plot_confusion_matrix(matrix, results_directory):
    plt.figure(figsize=(6, 5))
    plt.imshow(matrix, cmap="Blues")
    plt.title("Confusion Matrix - Unseen Test Set")
    plt.colorbar()
    positions = np.arange(len(CLASS_NAMES))
    plt.xticks(positions, CLASS_NAMES)
    plt.yticks(positions, CLASS_NAMES)
    plt.xlabel("Predicted class")
    plt.ylabel("Actual class")

    threshold = matrix.max() / 2
    for row in range(matrix.shape[0]):
        for column in range(matrix.shape[1]):
            colour = "white" if matrix[row, column] > threshold else "black"
            plt.text(column, row, str(matrix[row, column]), ha="center", va="center", color=colour)

    plt.tight_layout()
    plt.savefig(results_directory / "confusion_matrix.png", dpi=160)
    plt.close()


def evaluate_model(model, test_dataset, test_paths, results_directory):
    """Evaluate the model once on the completely unseen test set."""
    true_labels = np.concatenate([labels.numpy().ravel() for _, labels in test_dataset]).astype(int)
    fire_probabilities = model.predict(test_dataset, verbose=0).ravel()
    predicted_labels = (fire_probabilities >= FIRE_THRESHOLD).astype(int)

    matrix = confusion_matrix(true_labels, predicted_labels, labels=[0, 1])
    report = classification_report(
        true_labels,
        predicted_labels,
        labels=[0, 1],
        target_names=CLASS_NAMES,
        output_dict=True,
        zero_division=0,
    )
    metrics = {
        "test_accuracy": float(accuracy_score(true_labels, predicted_labels)),
        "precision_fire": float(precision_score(true_labels, predicted_labels, zero_division=0)),
        "recall_fire": float(recall_score(true_labels, predicted_labels, zero_division=0)),
        "f1_score_fire": float(f1_score(true_labels, predicted_labels, zero_division=0)),
        "macro_f1_score": float(f1_score(true_labels, predicted_labels, average="macro", zero_division=0)),
        "threshold": FIRE_THRESHOLD,
        "class_mapping": {"0": "No Fire", "1": "Fire"},
        "confusion_matrix": matrix.tolist(),
        "classification_report": report,
    }
    plot_confusion_matrix(matrix, results_directory)

    test_rows = []
    for path, actual, predicted, fire_probability in zip(
        test_paths, true_labels, predicted_labels, fire_probabilities
    ):
        confidence = fire_probability if predicted == 1 else 1 - fire_probability
        test_rows.append(
            {
                "image_filename": Path(path).name,
                "image_path": Path(path).as_posix(),
                "actual_class": CLASS_NAMES[actual],
                "predicted_class": CLASS_NAMES[predicted],
                "confidence": float(confidence),
                "correct": bool(actual == predicted),
            }
        )

    # Use five examples from each actual class for an easy-to-read test report.
    selected_rows = []
    for class_name in CLASS_NAMES:
        selected_rows.extend(
            [row for row in test_rows if row["actual_class"] == class_name][:5]
        )

    with (results_directory / "test_cases.csv").open(
        "w", newline="", encoding="utf-8"
    ) as file:
        writer = csv.DictWriter(file, fieldnames=selected_rows[0].keys())
        writer.writeheader()
        writer.writerows(selected_rows)

    return metrics


def save_final_results(metrics, dataset_directory, results_directory, epochs_trained):
    split_totals = {
        split: count_images(dataset_directory / split)
        for split in ("train", "validation", "test")
    }
    lines = [
        "Project: Fire Detection Using Deep Learning Image Classification",
        "",
        "Model: MobileNetV2 Transfer Learning (frozen feature extractor)",
        f"Test Accuracy: {metrics['test_accuracy']:.4f}",
        f"Precision (Fire): {metrics['precision_fire']:.4f}",
        f"Recall (Fire): {metrics['recall_fire']:.4f}",
        f"F1-score (Fire): {metrics['f1_score_fire']:.4f}",
        f"Macro F1-score: {metrics['macro_f1_score']:.4f}",
        "",
        f"Training Images: {split_totals['train']}",
        f"Validation Images: {split_totals['validation']}",
        f"Test Images: {split_totals['test']}",
        f"Epochs Trained: {epochs_trained}",
        "Class Mapping: No Fire = 0, Fire = 1",
        "Decision Threshold: 0.5",
    ]
    (results_directory / "final_results.txt").write_text("\n".join(lines) + "\n", encoding="utf-8")
    return split_totals


def main():
    parser = argparse.ArgumentParser(description="Train the fire image classifier.")
    parser.add_argument("--dataset", type=Path, default=Path("dataset"))
    parser.add_argument("--epochs", type=int, default=12)
    args = parser.parse_args()

    set_random_seeds()
    check_dataset(args.dataset)

    models_directory = Path("models")
    results_directory = Path("results")
    models_directory.mkdir(exist_ok=True)
    results_directory.mkdir(exist_ok=True)
    model_path = models_directory / "fire_detector.keras"

    print("1/5 Loading the prepared dataset...")
    train_dataset, validation_dataset, test_dataset, test_paths = load_datasets(args.dataset)
    class_weights, training_class_counts = calculate_class_weights(args.dataset)
    print(f"Class mapping: {CLASS_NAMES}")
    print(f"Training class counts: {training_class_counts}")
    print(f"Class weights: No Fire={class_weights[0]:.3f}, Fire={class_weights[1]:.3f}")

    print("\n2/5 Building frozen MobileNetV2 transfer-learning model...")
    model, base_model = build_model()
    with (results_directory / "model_summary.txt").open("w", encoding="utf-8") as file:
        model.summary(print_fn=lambda line: file.write(line + "\n"))

    callbacks = [
        tf.keras.callbacks.EarlyStopping(
            monitor="val_loss", patience=3, restore_best_weights=True, verbose=1
        ),
        tf.keras.callbacks.ModelCheckpoint(
            model_path, monitor="val_loss", save_best_only=True, verbose=1
        ),
    ]

    print("\n3/5 Training the small classification head...")
    history = model.fit(
        train_dataset,
        validation_data=validation_dataset,
        epochs=args.epochs,
        class_weight=class_weights,
        callbacks=callbacks,
        verbose=2,
    )

    # Save the restored best model and its training history.
    model.save(model_path)
    history_data = {key: [float(value) for value in values] for key, values in history.history.items()}
    (results_directory / "training_history.json").write_text(
        json.dumps(history_data, indent=2), encoding="utf-8"
    )
    plot_history(history, results_directory)

    print("\n4/5 Evaluating once on the unseen test set...")
    metrics = evaluate_model(model, test_dataset, test_paths, results_directory)
    metrics["epochs_trained"] = len(history.history["loss"])
    metrics["base_model_trainable"] = base_model.trainable
    metrics["training_class_counts"] = training_class_counts
    metrics["class_weights"] = {str(key): value for key, value in class_weights.items()}
    split_totals = save_final_results(
        metrics, args.dataset, results_directory, len(history.history["loss"])
    )
    metrics["split_totals"] = split_totals
    (results_directory / "metrics.json").write_text(
        json.dumps(metrics, indent=2), encoding="utf-8"
    )

    metadata = {
        "model_name": "MobileNetV2 transfer learning",
        "image_size": list(IMAGE_SIZE),
        "class_names": CLASS_NAMES,
        "class_mapping": {"0": "No Fire", "1": "Fire"},
        "positive_class": "Fire",
        "output_meaning": "sigmoid probability of Fire",
        "threshold": FIRE_THRESHOLD,
        "preprocessing": "MobileNetV2 preprocess_input is included inside the saved model",
    }
    (models_directory / "model_metadata.json").write_text(
        json.dumps(metadata, indent=2), encoding="utf-8"
    )

    print("\n5/5 Saved the model and all evaluation evidence.")
    print(f"Test accuracy: {metrics['test_accuracy']:.2%}")
    print(f"Precision (Fire): {metrics['precision_fire']:.2%}")
    print(f"Recall (Fire): {metrics['recall_fire']:.2%}")
    print(f"F1-score (Fire): {metrics['f1_score_fire']:.2%}")
    print(f"Model saved to: {model_path}")


if __name__ == "__main__":
    main()
