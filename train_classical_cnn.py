import os
import json
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import tensorflow as tf
from tensorflow.keras import layers, models, optimizers, callbacks
from tensorflow.keras.applications import EfficientNetB0
from sklearn.metrics import classification_report, confusion_matrix
import pennylane as qml

# ==========================================
# 1. CONFIGURATION & HYPERPARAMETERS
# ==========================================
# Set to "baseline" for classical CNN (45.32% test accuracy)
# Options: "baseline", "hybrid", "quantum"
MODEL_MODE = "baseline"
DATA_DIR = "E_DATASET"

IMG_SIZE = 224
BATCH_SIZE = 32
NUM_CLASSES = 8
SEED = 42

# Phase 1: Train top head only (Frozen backbone)
PHASE1_EPOCHS = 20
PHASE1_LR = 1e-3

# Phase 2: Fine-tune backbone
PHASE2_EPOCHS = 30
PHASE2_LR = 1e-4

OUTPUT_DIR = f"results_transfer_{MODEL_MODE}"
MODEL_SAVE_DIR = "model"
os.makedirs(OUTPUT_DIR, exist_ok=True)
os.makedirs(MODEL_SAVE_DIR, exist_ok=True)

tf.random.set_seed(SEED)
np.random.seed(SEED)

# ==========================================
# 2. QUANTUM CIRCUIT DEFINITION (PennyLane)
# ==========================================
N_QUBITS = 8
N_LAYERS = 3  # 3 * 8 * 3 = 72 quantum parameters

dev = qml.device("default.qubit", wires=N_QUBITS)

@qml.qnode(dev, interface="tf", diff_method="backprop")
def quantum_circuit(inputs, weights):
    qml.AngleEmbedding(inputs, wires=range(N_QUBITS), rotation="Y")
    qml.StronglyEntanglingLayers(weights, wires=range(N_QUBITS))
    return [qml.expval(qml.PauliZ(i)) for i in range(N_QUBITS)]

weight_shapes = {"weights": (N_LAYERS, N_QUBITS, 3)}

# ==========================================
# 3. DATA LOADING (Train: 3200 | Val: 800 | Test: 4000)
# ==========================================
def load_datasets(data_dir):
    train_dir = os.path.join(data_dir, "train")
    val_dir = os.path.join(data_dir, "val")
    test_dir = os.path.join(data_dir, "test")

    if os.path.exists(train_dir) and os.path.exists(val_dir) and os.path.exists(test_dir):
        print(f"Loading pre-split data from '{data_dir}'...")
        train_ds = tf.keras.utils.image_dataset_from_directory(
            train_dir, image_size=(IMG_SIZE, IMG_SIZE), batch_size=BATCH_SIZE, shuffle=True, seed=SEED
        )
        val_ds = tf.keras.utils.image_dataset_from_directory(
            val_dir, image_size=(IMG_SIZE, IMG_SIZE), batch_size=BATCH_SIZE, shuffle=False
        )
        test_ds = tf.keras.utils.image_dataset_from_directory(
            test_dir, image_size=(IMG_SIZE, IMG_SIZE), batch_size=BATCH_SIZE, shuffle=False
        )
        class_names = train_ds.class_names
    else:
        print(f"Partitioning single folder '{data_dir}' into 40% Train / 10% Val / 50% Test...")
        full_ds = tf.keras.utils.image_dataset_from_directory(
            data_dir, image_size=(IMG_SIZE, IMG_SIZE), batch_size=BATCH_SIZE, shuffle=True, seed=SEED
        )
        class_names = full_ds.class_names
        total_batches = len(full_ds)
        
        train_batches = int(0.40 * total_batches)  # 3,200 images
        val_batches = int(0.10 * total_batches)    # 800 images
        
        train_ds = full_ds.take(train_batches)
        remaining = full_ds.skip(train_batches)
        val_ds = remaining.take(val_batches)
        test_ds = remaining.skip(val_batches)      # 4,000 images

    # Optimize data pipelines
    AUTOTUNE = tf.data.AUTOTUNE
    train_ds = train_ds.prefetch(buffer_size=AUTOTUNE)
    val_ds = val_ds.prefetch(buffer_size=AUTOTUNE)
    test_ds = test_ds.prefetch(buffer_size=AUTOTUNE)

    return train_ds, val_ds, test_ds, class_names

# ==========================================
# 4. MODEL BUILDER
# ==========================================
def build_model(mode=MODEL_MODE):
    inputs = layers.Input(shape=(IMG_SIZE, IMG_SIZE, 3), name="input_image")

    # EfficientNetB0 backbone (name="backbone" removed to prevent 403 download error)
    backbone = EfficientNetB0(
        include_top=False,
        weights="imagenet",
        input_shape=(IMG_SIZE, IMG_SIZE, 3),
        pooling="avg"
    )
    backbone.trainable = False  # Start frozen for Phase 1

    features = backbone(inputs)  # 1280 features

    if mode == "baseline":
        # Pure classical CNN head
        x = layers.Dense(256, activation="relu", name="classical_dense")(features)
        x = layers.BatchNormalization()(x)
        x = layers.Dropout(0.3, name="classical_dropout")(x)
        outputs = layers.Dense(NUM_CLASSES, activation="softmax", name="output_softmax")(x)

    elif mode == "quantum":
        # Quantum bottleneck only
        x_q = layers.Dense(N_QUBITS, activation="tanh", name="quantum_projection")(features)
        qlayer = qml.qnn.KerasLayer(quantum_circuit, weight_shapes, output_dim=N_QUBITS, name="quantum_circuit")(x_q)
        outputs = layers.Dense(NUM_CLASSES, activation="softmax", name="output_softmax")(qlayer)

    elif mode == "hybrid":
        # Classical branch
        c_branch = layers.Dense(256, activation="relu", name="classical_dense")(features)
        c_branch = layers.BatchNormalization()(c_branch)
        c_branch = layers.Dropout(0.3, name="classical_dropout")(c_branch)

        # Quantum branch
        q_in = layers.Dense(N_QUBITS, activation="tanh", name="quantum_projection")(features)
        q_branch = qml.qnn.KerasLayer(quantum_circuit, weight_shapes, output_dim=N_QUBITS, name="quantum_circuit")(q_in)

        # Concatenate classical + quantum paths
        combined = layers.Concatenate(name="concatenate")([c_branch, q_branch])
        outputs = layers.Dense(NUM_CLASSES, activation="softmax", name="output_softmax")(combined)

    else:
        raise ValueError(f"Unknown MODEL_MODE: {mode}")

    model = models.Model(inputs=inputs, outputs=outputs, name=f"affectnet_{mode}")
    return model, backbone

# ==========================================
# 5. TRAINING & EVALUATION PIPELINE
# ==========================================
def main():
    print(f"\n==========================================")
    print(f"  MODEL MODE: {MODEL_MODE.upper()}")
    print(f"==========================================\n")

    train_ds, val_ds, test_ds, class_names = load_datasets(DATA_DIR)
    
    # Save class names
    with open(os.path.join(OUTPUT_DIR, "class_names.json"), "w") as f:
        json.dump(class_names, f)

    model, backbone = build_model(mode=MODEL_MODE)
    model.summary()

    # Track metrics across both phases
    all_history = {"accuracy": [], "val_accuracy": [], "loss": [], "val_loss": [], "lr": []}

    # Callbacks
    cb_phase1 = [
        callbacks.EarlyStopping(monitor="val_accuracy", patience=5, restore_best_weights=True, verbose=1),
        callbacks.ReduceLROnPlateau(monitor="val_loss", factor=0.5, patience=2, min_lr=1e-6, verbose=1)
    ]

    # --- Phase 1: Train Head Only ---
    print("\n>>> Phase 1: Training Classification Head Only...")
    model.compile(
        optimizer=optimizers.Adam(learning_rate=PHASE1_LR),
        loss="sparse_categorical_crossentropy",
        metrics=["accuracy"]
    )
    
    h1 = model.fit(
        train_ds,
        validation_data=val_ds,
        epochs=PHASE1_EPOCHS,
        callbacks=cb_phase1
    )

    for k in ["accuracy", "val_accuracy", "loss", "val_loss"]:
        all_history[k].extend(h1.history[k])

    # --- Phase 2: Fine-Tuning Backbone ---
    print("\n>>> Phase 2: Fine-Tuning EfficientNetB0 Backbone...")
    backbone.trainable = True

    cb_phase2 = [
        callbacks.EarlyStopping(monitor="val_accuracy", patience=5, restore_best_weights=True, verbose=1),
        callbacks.ReduceLROnPlateau(monitor="val_loss", factor=0.5, patience=2, min_lr=1e-7, verbose=1)
    ]

    model.compile(
        optimizer=optimizers.Adam(learning_rate=PHASE2_LR),
        loss="sparse_categorical_crossentropy",
        metrics=["accuracy"]
    )

    h2 = model.fit(
        train_ds,
        validation_data=val_ds,
        epochs=PHASE2_EPOCHS,
        callbacks=cb_phase2
    )

    for k in ["accuracy", "val_accuracy", "loss", "val_loss"]:
        all_history[k].extend(h2.history[k])

    # Save training log to CSV
    log_df = pd.DataFrame(all_history)
    log_df.to_csv(os.path.join(OUTPUT_DIR, "training_log.csv"), index_label="epoch")

    # Plot and save training curves
    plt.figure(figsize=(12, 5))
    plt.subplot(1, 2, 1)
    plt.plot(all_history["accuracy"], label="Train Accuracy")
    plt.plot(all_history["val_accuracy"], label="Val Accuracy")
    plt.title("Accuracy vs Epochs")
    plt.xlabel("Epoch")
    plt.ylabel("Accuracy")
    plt.legend()

    plt.subplot(1, 2, 2)
    plt.plot(all_history["loss"], label="Train Loss")
    plt.plot(all_history["val_loss"], label="Val Loss")
    plt.title("Loss vs Epochs")
    plt.xlabel("Epoch")
    plt.ylabel("Loss")
    plt.legend()
    plt.tight_layout()
    plt.savefig(os.path.join(OUTPUT_DIR, "training_curves.png"))
    plt.close()

    # --- Test Set Evaluation (4,000 images) ---
    print("\n>>> Running Final Evaluation on Test Set...")
    y_true, y_pred = [], []

    for images, labels in test_ds:
        preds = model.predict(images, verbose=0)
        y_true.extend(labels.numpy())
        y_pred.extend(np.argmax(preds, axis=1))

    y_true = np.array(y_true)
    y_pred = np.array(y_pred)

    test_acc = np.mean(y_true == y_pred)
    print(f"\n==========================================")
    print(f"Final Test Accuracy: {test_acc * 100:.2f}%")
    print(f"==========================================\n")

    report = classification_report(y_true, y_pred, target_names=class_names, digits=4)
    print(report)

    # Save report
    with open(os.path.join(OUTPUT_DIR, "classification_report.txt"), "w") as f:
        f.write(report)
        f.write(f"\nFinal Test Accuracy: {test_acc * 100:.2f}%\n")

    # Confusion matrix
    cm = confusion_matrix(y_true, y_pred)
    plt.figure(figsize=(8, 6))
    plt.imshow(cm, interpolation="nearest", cmap=plt.cm.Blues)
    plt.title(f"Confusion Matrix ({MODEL_MODE})")
    plt.colorbar()
    tick_marks = np.arange(len(class_names))
    plt.xticks(tick_marks, class_names, rotation=45)
    plt.yticks(tick_marks, class_names)
    plt.xlabel("Predicted Label")
    plt.ylabel("True Label")
    plt.tight_layout()
    plt.savefig(os.path.join(OUTPUT_DIR, "confusion_matrix.png"))
    plt.close()

    # Save best model
    save_path = os.path.join(MODEL_SAVE_DIR, f"qcnn_transfer_{MODEL_MODE}_best.keras")
    model.save(save_path)
    print(f"Best model saved to: {save_path}")
    print(f"All evaluation plots and metrics saved to: '{OUTPUT_DIR}'")

if __name__ == "__main__":
    main()