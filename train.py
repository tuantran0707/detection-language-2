"""Train MLP phân loại cử chỉ từ landmark, xuất TFLite cho Raspberry Pi.

Sử dụng:
    python train.py
Output:
    model/gesture_model.tflite
    model/labels.txt
    model/confusion_matrix.png
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import classification_report, confusion_matrix
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder

import config


def load_dataset() -> tuple[np.ndarray, np.ndarray, list[str]]:
    if not config.CSV_PATH.exists():
        raise FileNotFoundError(
            f"Không thấy {config.CSV_PATH}. Chạy collect_data.py trước."
        )
    df = pd.read_csv(config.CSV_PATH)
    print(f"[i] Tải {len(df)} mẫu, phân bố nhãn:")
    print(df["label"].value_counts().to_string())

    X = df.drop(columns=["label"]).to_numpy(dtype=np.float32)
    y_raw = df["label"].to_numpy()

    le = LabelEncoder()
    le.fit(config.GESTURES)  # giữ thứ tự nhất quán với config
    y = le.transform(y_raw).astype(np.int32)
    return X, y, list(le.classes_)


def build_model(input_dim: int, num_classes: int):
    import tensorflow as tf
    from tensorflow.keras import layers, models

    model = models.Sequential([
        layers.Input(shape=(input_dim,)),
        layers.Dense(128, activation="relu"),
        layers.Dropout(0.3),
        layers.Dense(64, activation="relu"),
        layers.Dropout(0.2),
        layers.Dense(32, activation="relu"),
        layers.Dense(num_classes, activation="softmax"),
    ])
    model.compile(
        optimizer=tf.keras.optimizers.Adam(1e-3),
        loss="sparse_categorical_crossentropy",
        metrics=["accuracy"],
    )
    return model


def export_tflite(model, out_path: Path) -> None:
    import tensorflow as tf

    converter = tf.lite.TFLiteConverter.from_keras_model(model)
    converter.optimizations = [tf.lite.Optimize.DEFAULT]  # quantize → ~4x nhỏ hơn
    tflite_bytes = converter.convert()
    out_path.write_bytes(tflite_bytes)
    print(f"[✓] Đã xuất TFLite: {out_path} ({len(tflite_bytes)/1024:.1f} KB)")


def plot_confusion(cm: np.ndarray, labels: list[str], out_path: Path) -> None:
    try:
        import matplotlib.pyplot as plt
    except ImportError:
        return
    fig, ax = plt.subplots(figsize=(6, 5))
    im = ax.imshow(cm, cmap="Blues")
    ax.set_xticks(range(len(labels)))
    ax.set_yticks(range(len(labels)))
    ax.set_xticklabels(labels, rotation=45, ha="right")
    ax.set_yticklabels(labels)
    ax.set_xlabel("Predicted")
    ax.set_ylabel("True")
    ax.set_title("Confusion Matrix")
    for i in range(cm.shape[0]):
        for j in range(cm.shape[1]):
            ax.text(j, i, str(cm[i, j]), ha="center", va="center",
                    color="white" if cm[i, j] > cm.max() / 2 else "black",
                    fontsize=9)
    fig.colorbar(im)
    fig.tight_layout()
    fig.savefig(out_path, dpi=120)
    print(f"[✓] Lưu confusion matrix: {out_path}")


def main() -> int:
    np.random.seed(config.RANDOM_SEED)
    X, y, labels = load_dataset()

    # split: train / val / test
    X_tv, X_test, y_tv, y_test = train_test_split(
        X, y,
        test_size=config.TRAIN_TEST_SPLIT,
        stratify=y,
        random_state=config.RANDOM_SEED,
    )
    val_size = config.TRAIN_VAL_SPLIT / (1.0 - config.TRAIN_TEST_SPLIT)
    X_tr, X_val, y_tr, y_val = train_test_split(
        X_tv, y_tv,
        test_size=val_size,
        stratify=y_tv,
        random_state=config.RANDOM_SEED,
    )
    print(f"[i] Train={len(X_tr)}  Val={len(X_val)}  Test={len(X_test)}")

    import tensorflow as tf
    tf.random.set_seed(config.RANDOM_SEED)
    model = build_model(X.shape[1], len(labels))
    model.summary()

    early = tf.keras.callbacks.EarlyStopping(
        monitor="val_accuracy", patience=15, restore_best_weights=True
    )
    model.fit(
        X_tr, y_tr,
        validation_data=(X_val, y_val),
        epochs=config.TRAIN_EPOCHS,
        batch_size=config.TRAIN_BATCH,
        callbacks=[early],
        verbose=2,
    )

    # Đánh giá
    loss, acc = model.evaluate(X_test, y_test, verbose=0)
    print(f"\n[★] Test accuracy: {acc*100:.2f}%  loss={loss:.4f}")

    y_pred = np.argmax(model.predict(X_test, verbose=0), axis=1)
    print("\n" + classification_report(
        y_test, y_pred, target_names=labels, zero_division=0
    ))
    cm = confusion_matrix(y_test, y_pred, labels=list(range(len(labels))))
    plot_confusion(cm, labels, config.MODEL_DIR / "confusion_matrix.png")

    # Xuất artefact
    export_tflite(model, config.TFLITE_PATH)
    config.LABELS_PATH.write_text("\n".join(labels), encoding="utf-8")
    print(f"[✓] Lưu labels: {config.LABELS_PATH}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
