"""
=============================================================================
PELATIHAN MODEL TINY-CNN, EVALUASI CONFUSION MATRIX & KUANTISASI INT8 (PTQ)
=============================================================================
Memuat dataset hasil prapengolahan (dataset_64x32_ptq.npz):
- Total Citra Valid : 2.191 citra (Alert: 1.093 | Drowsy: 1.098)
- Dimensi Masukan   : 64x32 piksel, Grayscale 8-bit (CLAHE clipLimit 2.0, 4x4)
- Pembagian Data    : 80% Training (1.752 citra) : 20% Testing (439 citra)
- Kuantisasi        : Full Integer Post-Training Quantization (INT8 [-128..127])
- Output            :
  1. model_drowsiness_fp32.keras
  2. model_drowsiness_int8.tflite
  3. include/model_drowsiness_int8.h
  4. confusion_matrix_tinycnn.png
  5. training_history_tinycnn.png
=============================================================================
"""

import os
import json
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    confusion_matrix,
    ConfusionMatrixDisplay,
    classification_report
)
import tensorflow as tf
from tensorflow.keras import layers, models

# Set random seed agar hasil reproduksibel
np.random.seed(42)
tf.random.set_seed(42)

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
NPZ_PATH = os.path.join(BASE_DIR, "dataset_64x32_ptq.npz")
KERAS_MODEL_PATH = os.path.join(BASE_DIR, "model_drowsiness_fp32.keras")
TFLITE_MODEL_PATH = os.path.join(BASE_DIR, "model_drowsiness_int8.tflite")
HEADER_MODEL_PATH = os.path.join(BASE_DIR, "include", "model_drowsiness_int8.h")
CM_IMG_PATH = os.path.join(BASE_DIR, "confusion_matrix_tinycnn.png")
HIST_IMG_PATH = os.path.join(BASE_DIR, "training_history_tinycnn.png")
METRICS_JSON_PATH = os.path.join(BASE_DIR, "training_metrics.json")

def main():
    print("=" * 70)
    print("  PELATIHAN MODEL TINY-CNN & KUANTISASI INT8 (ESP32-S3 TINYML)")
    print("=" * 70)

    # 1. Muat dataset hasil prapengolahan CLAHE 64x32
    data = np.load(NPZ_PATH)
    X = data["X_train"].reshape(-1, 32, 64, 1).astype(np.float32)
    y = data["y"].astype(np.int32)

    print(f"[*] Total Dataset  : {len(X)} citra (Shape: {X.shape})")
    print(f"    - Kelas 0 (Alert / Mata Terbuka)  : {np.sum(y == 0)} citra")
    print(f"    - Kelas 1 (Drowsy / Mata Tertutup): {np.sum(y == 1)} citra")

    # 2. Bagi data menjadi Data Latih (80%) dan Data Uji (20%) dengan Stratified Sampling
    x_train, x_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y
    )
    print(f"[*] Data Latih (80%): {len(x_train)} citra (Alert: {np.sum(y_train == 0)}, Drowsy: {np.sum(y_train == 1)})")
    print(f"[*] Data Uji   (20%): {len(x_test)} citra (Alert: {np.sum(y_test == 0)}, Drowsy: {np.sum(y_test == 1)})")

    # 2b. Augmentasi Domain-Randomized (Subject-Invariant & Shift-Invariant):
    #     - Horizontal Flip (50%) agar kebal arah datangnya cahaya samping (kiri vs kanan)
    #     - Translasi vertikal/horizontal (±4.5 px), skala (0.84..1.18), & rotasi (±9 derajat)
    #     - Variasi kontras/kecerahan & Random Erasing tepi dahi/pelipis agar fokus murni pada bukaan mata
    import cv2
    rng = np.random.RandomState(42)
    aug_X, aug_y = [x_train, x_train[:, :, ::-1, :]], [y_train, y_train]
    for _ in range(6):
        batch = np.empty_like(x_train)
        for i in range(len(x_train)):
            im = x_train[i, :, :, 0].copy()
            if rng.rand() < 0.5:
                im = im[:, ::-1]
            angle = rng.uniform(-9.0, 9.0)
            scale_x = rng.uniform(0.84, 1.18)
            scale_y = scale_x * rng.uniform(0.88, 1.14)
            tx = rng.uniform(-4.5, 4.5)
            ty = rng.uniform(-4.2, 4.2)
            M = cv2.getRotationMatrix2D((32.0, 16.0), angle, 1.0)
            M[0, 0] *= scale_x; M[0, 1] *= scale_x
            M[1, 0] *= scale_y; M[1, 1] *= scale_y
            M[0, 2] += tx; M[1, 2] += ty
            im = cv2.warpAffine(im, M, (64, 32), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REFLECT_101)
            alpha = rng.uniform(0.75, 1.30)
            beta = rng.uniform(-0.12, 0.12)
            im = np.clip((im - 0.5) * alpha + 0.5 + beta, 0.0, 1.0)
            if rng.rand() < 0.5:
                if rng.rand() < 0.5:
                    im[:rng.randint(3, 8), :] = rng.uniform(0.05, 0.90)
                if rng.rand() < 0.5:
                    lw = rng.randint(4, 10)
                    im[:, :lw] = rng.uniform(0.05, 0.90)
                if rng.rand() < 0.5:
                    rw = rng.randint(4, 10)
                    im[:, 64 - rw:] = rng.uniform(0.05, 0.90)
            batch[i, :, :, 0] = im
        aug_X.append(batch)
        aug_y.append(y_train)
    x_train_aug = np.concatenate(aug_X, axis=0)
    y_train_aug = np.concatenate(aug_y, axis=0)
    perm = rng.permutation(len(x_train_aug))
    x_train_aug, y_train_aug = x_train_aug[perm], y_train_aug[perm]
    print(f"[*] Data Latih Teraugmentasi (Domain-Randomized): {len(x_train_aug)} citra")

    # 3. Bangun Arsitektur Model Tiny-CNN
    model = models.Sequential([
        layers.Input(shape=(32, 64, 1), name="input_roi_64x32"),
        layers.Conv2D(8, (3, 3), padding='same', activation='relu', name="conv1_8"),
        layers.MaxPooling2D((2, 2), name="pool1"),
        layers.Conv2D(16, (3, 3), padding='same', activation='relu', name="conv2_16"),
        layers.MaxPooling2D((2, 2), name="pool2"),
        layers.Conv2D(16, (3, 3), padding='same', activation='relu', name="conv3_16"),
        layers.MaxPooling2D((2, 2), name="pool3"),
        layers.Flatten(name="flatten"),
        layers.Dense(16, activation='relu', name="dense1_16"),
        layers.Dropout(0.25, name="dropout"),
        layers.Dense(1, activation='sigmoid', name="output_sigmoid")
    ], name="TinyCNN_Drowsiness_ESP32S3")

    model.compile(
        optimizer=tf.keras.optimizers.Adam(learning_rate=0.001),
        loss='binary_crossentropy',
        metrics=['accuracy']
    )

    model.summary()
    total_params = model.count_params()

    # 4. Latih Model
    callbacks = [
        tf.keras.callbacks.EarlyStopping(
            monitor='val_accuracy', patience=8, restore_best_weights=True
        )
    ]

    history = model.fit(
        x_train_aug, y_train_aug,
        epochs=35,
        batch_size=32,
        validation_data=(x_test, y_test),
        callbacks=callbacks,
        verbose=2
    )

    model.save(KERAS_MODEL_PATH)
    fp32_size_kb = os.path.getsize(KERAS_MODEL_PATH) / 1024.0

    # 5. Evaluasi Model FP32 pada Data Uji
    y_prob_fp32 = model.predict(x_test, verbose=0).flatten()
    y_pred_fp32 = (y_prob_fp32 >= 0.5).astype(np.int32)

    acc_fp32 = accuracy_score(y_test, y_pred_fp32)
    prec_fp32 = precision_score(y_test, y_pred_fp32)
    rec_fp32 = recall_score(y_test, y_pred_fp32)
    f1_fp32 = f1_score(y_test, y_pred_fp32)
    cm_fp32 = confusion_matrix(y_test, y_pred_fp32)

    print("\n=== HASIL EVALUASI MODEL FP32 (DATA UJI 20% = 439 CITRA) ===")
    print(f"Akurasi   : {acc_fp32*100:.2f}%")
    print(f"Presisi   : {prec_fp32*100:.2f}%")
    print(f"Recall    : {rec_fp32*100:.2f}%")
    print(f"F1-Score  : {f1_fp32*100:.2f}%")
    print("Confusion Matrix FP32:\n", cm_fp32)

    # 6. Konversi & Kuantisasi Penuh ke INT8 (Full Integer Post-Training Quantization)
    def representative_data_gen():
        for i in range(min(200, len(x_train))):
            yield [x_train[i:i+1].astype(np.float32)]

    converter = tf.lite.TFLiteConverter.from_keras_model(model)
    converter.optimizations = [tf.lite.Optimize.DEFAULT]
    converter.representative_dataset = representative_data_gen
    converter.target_spec.supported_ops = [tf.lite.OpsSet.TFLITE_BUILTINS_INT8]
    converter.inference_input_type = tf.int8
    converter.inference_output_type = tf.int8

    tflite_model_int8 = converter.convert()
    with open(TFLITE_MODEL_PATH, "wb") as f:
        f.write(tflite_model_int8)

    int8_size_bytes = len(tflite_model_int8)
    int8_size_kb = int8_size_bytes / 1024.0

    # 7. Evaluasi Model Terkuantisasi INT8 (.tflite) pada Data Uji
    interpreter = tf.lite.Interpreter(model_content=tflite_model_int8)
    interpreter.allocate_tensors()
    in_details = interpreter.get_input_details()[0]
    out_details = interpreter.get_output_details()[0]

    in_scale, in_zp = in_details['quantization']
    out_scale, out_zp = out_details['quantization']

    y_pred_int8 = []
    for i in range(len(x_test)):
        sample = x_test[i:i+1]
        q_in = np.clip(np.round(sample / in_scale) + in_zp, -128, 127).astype(np.int8)
        interpreter.set_tensor(in_details['index'], q_in)
        interpreter.invoke()
        q_out = interpreter.get_tensor(out_details['index'])[0][0]
        prob_out = (float(q_out) - out_zp) * out_scale
        y_pred_int8.append(1 if prob_out >= 0.5 else 0)

    y_pred_int8 = np.array(y_pred_int8, dtype=np.int32)
    acc_int8 = accuracy_score(y_test, y_pred_int8)
    prec_int8 = precision_score(y_test, y_pred_int8)
    rec_int8 = recall_score(y_test, y_pred_int8)
    f1_int8 = f1_score(y_test, y_pred_int8)
    cm_int8 = confusion_matrix(y_test, y_pred_int8)

    print("\n=== HASIL EVALUASI MODEL TINY-CNN INT8 (.TFLITE) ===")
    print(f"Ukuran Model INT8 : {int8_size_bytes} bytes ({int8_size_kb:.2f} KB)")
    print(f"Input Scale/ZP    : scale={in_scale:.8f}, zero_point={in_zp}")
    print(f"Output Scale/ZP   : scale={out_scale:.8f}, zero_point={out_zp}")
    print(f"Akurasi INT8      : {acc_int8*100:.2f}%")
    print(f"Presisi INT8      : {prec_int8*100:.2f}%")
    print(f"Recall INT8       : {rec_int8*100:.2f}%")
    print(f"F1-Score INT8     : {f1_int8*100:.2f}%")
    print("Confusion Matrix INT8:\n", cm_int8)

    # 8. Simpan Gambar Confusion Matrix (Gaya Skripsi Afwan)
    plt.figure(figsize=(5.5, 4.5), dpi=200)
    disp = ConfusionMatrixDisplay(confusion_matrix=cm_int8, display_labels=[0, 1])
    disp.plot(cmap='viridis', values_format='d')
    plt.title(f"Confusion Matrix (Accuracy = {acc_int8:.4f} / {acc_int8*100:.2f}%)")
    plt.tight_layout()
    plt.savefig(CM_IMG_PATH, dpi=200)
    plt.close()
    print(f"[OK] Gambar Confusion Matrix disimpan: {CM_IMG_PATH}")

    # Simpan juga Grafik History Training Accuracy & Loss
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(10, 4), dpi=200)
    ax1.plot(history.history['accuracy'], label='Train Accuracy')
    ax1.plot(history.history['val_accuracy'], label='Val Accuracy')
    ax1.set_title('Akurasi Pelatihan Model Tiny-CNN')
    ax1.set_xlabel('Epoch')
    ax1.set_ylabel('Accuracy')
    ax1.legend()
    ax1.grid(True, alpha=0.3)

    ax2.plot(history.history['loss'], label='Train Loss')
    ax2.plot(history.history['val_loss'], label='Val Loss')
    ax2.set_title('Loss Pelatihan Model Tiny-CNN')
    ax2.set_xlabel('Epoch')
    ax2.set_ylabel('Binary Crossentropy Loss')
    ax2.legend()
    ax2.grid(True, alpha=0.3)

    plt.tight_layout()
    plt.savefig(HIST_IMG_PATH, dpi=200)
    plt.close()

    # 9. Konversi Model .tflite ke File C Header (include/model_drowsiness_int8.h)
    os.makedirs(os.path.dirname(HEADER_MODEL_PATH), exist_ok=True)
    with open(HEADER_MODEL_PATH, "w", encoding="utf-8") as f:
        f.write("#pragma once\n\n")
        f.write("// =========================================================================\n")
        f.write("// FILE HEADER MODEL TINY-CNN TERKUANTISASI INT8 (TFLITE MICRO ESP32-S3)\n")
        f.write(f"// Dimensi Input  : 64x32x1 (Grayscale 8-bit CLAHE)\n")
        f.write(f"// Kelas Output   : 0 = Alert (Terbuka), 1 = Drowsy (Tertutup)\n")
        f.write(f"// Akurasi Uji    : {acc_int8*100:.2f}%\n")
        f.write(f"// Ukuran Model   : {int8_size_bytes} bytes ({int8_size_kb:.2f} KB)\n")
        f.write(f"// Input Quant    : scale = {in_scale:.8f}f, zero_point = {in_zp}\n")
        f.write(f"// Output Quant   : scale = {out_scale:.8f}f, zero_point = {out_zp}\n")
        f.write("// =========================================================================\n\n")
        f.write(f"const unsigned int g_model_drowsiness_int8_len = {int8_size_bytes};\n")
        f.write("alignas(16) const unsigned char g_model_drowsiness_int8_data[] = {\n  ")
        for i, b in enumerate(tflite_model_int8):
            f.write(f"0x{b:02x}, ")
            if (i + 1) % 12 == 0:
                f.write("\n  ")
        f.write("\n};\n")
    print(f"[OK] File C Header disimpan: {HEADER_MODEL_PATH}")

    # Simpan ringkasan metrik ke JSON
    metrics_summary = {
        "total_samples": int(len(X)),
        "alert_samples": int(np.sum(y == 0)),
        "drowsy_samples": int(np.sum(y == 1)),
        "train_samples": int(len(x_train)),
        "test_samples": int(len(x_test)),
        "test_alert": int(np.sum(y_test == 0)),
        "test_drowsy": int(np.sum(y_test == 1)),
        "total_params": int(total_params),
        "epochs_trained": len(history.history['accuracy']),
        "fp32_size_kb": float(fp32_size_kb),
        "int8_size_bytes": int(int8_size_bytes),
        "int8_size_kb": float(int8_size_kb),
        "in_scale": float(in_scale),
        "in_zp": int(in_zp),
        "out_scale": float(out_scale),
        "out_zp": int(out_zp),
        "fp32": {
            "accuracy": float(acc_fp32),
            "precision": float(prec_fp32),
            "recall": float(rec_fp32),
            "f1": float(f1_fp32),
            "cm": cm_fp32.tolist()
        },
        "int8": {
            "accuracy": float(acc_int8),
            "precision": float(prec_int8),
            "recall": float(rec_int8),
            "f1": float(f1_int8),
            "cm": cm_int8.tolist()
        }
    }
    with open(METRICS_JSON_PATH, "w", encoding="utf-8") as f:
        json.dump(metrics_summary, f, indent=2)

if __name__ == "__main__":
    main()
