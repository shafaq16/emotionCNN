"""
Classical 5-block CNN for 9-class emotion classification.

Same stem and training setup as the CNN+VSSM(+quantum) models, but the
SelectiveSSM1D core is replaced by a fifth conv block + dense head, so the
three models can be compared directly in the paper:
  1. classical CNN (this file)   2. CNN + VSSM   3. CNN + VSSM + quantum circuit

Pipeline:
  Image -> Blocks 1-4 (40/80/120/160) -> Block 5 (200) -> GAP
        -> Dense(256) head -> softmax

Requires: tensorflow >= 2.16, numpy, matplotlib
"""

import os
import json
import numpy as np
import tensorflow as tf
from tensorflow.keras import layers, regularizers, models

# ----------------------------------------------------------------------------
# 0. Configuration
# ----------------------------------------------------------------------------
DATA_DIR = "train"            # folder containing the 9 emotion subfolders
IMG_SIZE = (128, 128)
INPUT_SHAPE = (128, 128, 3)
BATCH_SIZE = 32
NUM_CLASSES = 9
SEED = 42
EPOCHS = 50
LR = 5e-4
WEIGHT_DECAY = 1e-4
L2 = regularizers.l2(1e-4)

RUN_NAME = "classical_cnn"
CKPT_PATH = f"model/best_{RUN_NAME}.keras"
RESULTS_DIR = f"results/{RUN_NAME}"

tf.keras.utils.set_random_seed(SEED)

IMG_EXTS = (".jpg", ".jpeg", ".png", ".bmp", ".gif")


# ----------------------------------------------------------------------------
# 1. Locate dataset root and build the tf.data pipeline
# ----------------------------------------------------------------------------
def find_dataset_root(base_dir):
    """Return the directory that directly holds the 9 emotion class folders."""
    for root, dirs, _ in os.walk(base_dir):
        class_dirs = [
            d for d in dirs
            if any(f.lower().endswith(IMG_EXTS)
                   for f in os.listdir(os.path.join(root, d)))
        ]
        if len(class_dirs) == NUM_CLASSES:
            return root
    raise RuntimeError(f"Could not find a folder with {NUM_CLASSES} class subdirectories in {base_dir}")


def build_datasets(data_dir):
    common = dict(
        labels="inferred", label_mode="categorical",
        image_size=IMG_SIZE, batch_size=BATCH_SIZE,
        validation_split=0.5,        # 50/50 -> 4,000 train / 4,000 val
        seed=SEED,                   # same seed in both calls => disjoint split
    )
    train_ds = tf.keras.utils.image_dataset_from_directory(data_dir, subset="training", **common)
    held_out_ds = tf.keras.utils.image_dataset_from_directory(data_dir, subset="validation", **common)

    class_names = train_ds.class_names
    print("Classes:", class_names)
    assert len(class_names) == NUM_CLASSES, "Expected 9 classes"

    n_train = sum(int(x.shape[0]) for x, _ in train_ds)
    n_held = sum(int(x.shape[0]) for x, _ in held_out_ds)

    AUTOTUNE = tf.data.AUTOTUNE
    train_ds = train_ds.cache().shuffle(buffer_size=1000).prefetch(AUTOTUNE)

    # The 50% held-out half is split into:
    #   validation -> used for early stopping, LR reduction, checkpoint selection
    #   test       -> never used for any decision; evaluated once at the end
    held = held_out_ds.unbatch().cache()
    for _ in held:          # one full pass freezes the cached order so take/skip stay disjoint
        pass
    n_val = n_held // 2
    val_ds = held.take(n_val).batch(BATCH_SIZE).prefetch(AUTOTUNE)
    test_ds = held.skip(n_val).batch(BATCH_SIZE).prefetch(AUTOTUNE)
    print(f"Train: {n_train} | Validation: {n_val} | Test: {n_held - n_val}")
    return train_ds, val_ds, test_ds, class_names


# ----------------------------------------------------------------------------
# 2. Model: 5 conv blocks + dense head
# ----------------------------------------------------------------------------
def conv_block(x, filters, drop, names=(None, None)):
    """2x (Conv -> ReLU -> BN) -> MaxPool -> SpatialDropout."""
    for i in range(2):
        x = layers.Conv2D(filters, (3, 3), padding="same",
                          kernel_regularizer=L2, name=names[i])(x)
        x = layers.Activation("relu")(x)
        x = layers.BatchNormalization()(x)
    x = layers.MaxPooling2D(2, 2)(x)
    return layers.SpatialDropout2D(drop)(x)


def build_model():
    augmentation = tf.keras.Sequential([
        layers.RandomFlip("horizontal"),
        layers.RandomRotation(0.1),
        layers.RandomZoom(0.1),
        layers.RandomContrast(0.1),
    ], name="augmentation")

    inputs = layers.Input(shape=INPUT_SHAPE)
    x = augmentation(inputs)                    # active only during training
    x = layers.Rescaling(1.0 / 255)(x)

    x = conv_block(x, 40, 0.1)                                          # Block 1: 128 -> 64
    x = conv_block(x, 80, 0.1)                                          # Block 2: 64  -> 32
    x = conv_block(x, 120, 0.2)                                         # Block 3: 32  -> 16
    x = conv_block(x, 160, 0.2, names=("layer6_conv", "layer7_conv"))   # Block 4: 16  -> 8
    x = conv_block(x, 200, 0.3, names=("layer8_conv", "layer9_conv"))   # Block 5: 8   -> 4

    # Dense head (replaces the SelectiveSSM1D core)
    x = layers.GlobalAveragePooling2D()(x)
    x = layers.Dense(256, kernel_regularizer=L2)(x)
    x = layers.Activation("relu")(x)
    x = layers.BatchNormalization()(x)
    x = layers.Dropout(0.5)(x)
    outputs = layers.Dense(NUM_CLASSES, activation="softmax", kernel_regularizer=L2)(x)

    return models.Model(inputs, outputs, name="CNN_Classical")


# ----------------------------------------------------------------------------
# 3. Evaluation artefacts for the paper
# ----------------------------------------------------------------------------
def save_results(history, model, val_ds, test_ds, class_names):
    os.makedirs(RESULTS_DIR, exist_ok=True)

    # Training history
    with open(f"{RESULTS_DIR}/history.json", "w") as f:
        json.dump({k: [float(v) for v in vs] for k, vs in history.history.items()}, f, indent=2)

    # Curves
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, ax = plt.subplots(1, 2, figsize=(11, 4))
    ax[0].plot(history.history["accuracy"], label="train")
    ax[0].plot(history.history["val_accuracy"], label="val")
    ax[0].set_title("Accuracy"); ax[0].set_xlabel("Epoch"); ax[0].legend()
    ax[1].plot(history.history["loss"], label="train")
    ax[1].plot(history.history["val_loss"], label="val")
    ax[1].set_title("Loss"); ax[1].set_xlabel("Epoch"); ax[1].legend()
    fig.tight_layout(); fig.savefig(f"{RESULTS_DIR}/curves.png", dpi=200); plt.close(fig)

    # Predictions on the TEST set with the best (restored) weights
    y_true, y_pred = [], []
    for xb, yb in test_ds:
        y_true.append(np.argmax(yb.numpy(), axis=1))
        y_pred.append(np.argmax(model.predict(xb, verbose=0), axis=1))
    y_true, y_pred = np.concatenate(y_true), np.concatenate(y_pred)

    cm = tf.math.confusion_matrix(y_true, y_pred, num_classes=NUM_CLASSES).numpy()
    np.savetxt(f"{RESULTS_DIR}/confusion_matrix.csv", cm, fmt="%d", delimiter=",")

    # Per-class precision / recall / F1
    lines = [f"{'class':<14}{'precision':>10}{'recall':>10}{'f1':>10}{'support':>10}"]
    f1s = []
    for i, name in enumerate(class_names):
        tp = cm[i, i]
        prec = tp / max(cm[:, i].sum(), 1)
        rec = tp / max(cm[i, :].sum(), 1)
        f1 = 2 * prec * rec / max(prec + rec, 1e-12)
        f1s.append(f1)
        lines.append(f"{name:<14}{prec:>10.4f}{rec:>10.4f}{f1:>10.4f}{cm[i].sum():>10d}")
    acc = np.trace(cm) / cm.sum()
    val_loss, val_acc = model.evaluate(val_ds, verbose=0)
    lines.append(f"\nTest accuracy: {acc:.4f} | Test macro-F1: {np.mean(f1s):.4f}")
    lines.append(f"Validation accuracy (used for model selection): {val_acc:.4f}")
    report = "\n".join(lines)
    print("\n" + report)
    with open(f"{RESULTS_DIR}/report.txt", "w") as f:
        f.write(report)
    print(f"\nSaved results to {RESULTS_DIR}/")


# ----------------------------------------------------------------------------
# 4. Train
# ----------------------------------------------------------------------------
def main():
    data_dir = find_dataset_root(DATA_DIR)
    print("Dataset root:", data_dir)
    train_ds, val_ds, test_ds, class_names = build_datasets(data_dir)

    model = build_model()
    model.summary()

    model.compile(
        optimizer=tf.keras.optimizers.AdamW(learning_rate=LR, weight_decay=WEIGHT_DECAY),
        loss=tf.keras.losses.CategoricalCrossentropy(label_smoothing=0.1),
        metrics=["accuracy"],
    )

    os.makedirs(os.path.dirname(CKPT_PATH), exist_ok=True)
    callbacks = [
        tf.keras.callbacks.EarlyStopping(
            monitor="val_accuracy", mode="max", patience=10,
            min_delta=0.001, restore_best_weights=True, verbose=1),
        tf.keras.callbacks.ReduceLROnPlateau(
            monitor="val_loss", mode="min", factor=0.5, patience=4,
            min_delta=0.001, min_lr=1e-6, verbose=1),
        tf.keras.callbacks.ModelCheckpoint(
            CKPT_PATH, monitor="val_accuracy", mode="max",
            save_best_only=True, verbose=1),
    ]

    history = model.fit(train_ds, validation_data=val_ds,
                        epochs=EPOCHS, callbacks=callbacks)
    save_results(history, model, val_ds, test_ds, class_names)


if __name__ == "__main__":
    main()
