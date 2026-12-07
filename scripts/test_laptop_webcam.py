"""
=============================================================================
SISTEM DETEKSI KELELAHAN PENGEMUDI (DRIVER FATIGUE & MICROSLEEP DETECTION)
PENGUJIAN MODEL PADA LAPTOP MENGGUNAKAN WEBCAM & OPENCV
=============================================================================
Spesifikasi Pipeline:
1. Face & Eye Landmark Detection : YuNet ONNX Multi-Tier Tracking (Deep Learning)
2. Eye Crop ROI                  : 64x32 piksel (Bilateral Eyes + Nose Bridge)
3. Prapemrosesan Citra           : CLAHE (clipLimit=2.0, tileGridSize=(4, 4))
4. Model Inferensi               : 
   - Model Default : model_drowsiness_int8.tflite (Full INT8 Quantized, ultra-cepat)
   - Model Alternatif : model_drowsiness_fp32.keras (Float32 Baseline)
5. Finite State Machine (FSM)    :
   - STATE_AWAKE      : Mata terbuka (Siaga)
   - STATE_BLINKING   : Mata tertutup < 1,5 detik (Kedipan normal)
   - STATE_MICROSLEEP : Mata tertutup >= 1,5 detik (BAHAYA! Alarm Buzzer Aktif)
6. Sound Alert                   : Emulasi Buzzer ESP32-S3 via Windows winsound (non-blocking)
=============================================================================
"""

import os
import sys
import time
import argparse
import threading
import numpy as np
import cv2

# Pastikan output teks terminal kompatibel
if hasattr(sys.stdout, 'reconfigure'):
    sys.stdout.reconfigure(encoding='utf-8')

# Audio Alert (Windows Buzzer Emulation)
try:
    import winsound
    HAS_WINSOUND = True
except ImportError:
    HAS_WINSOUND = False

# Suppress TensorFlow logging verbosity
os.environ['TF_CPP_MIN_LOG_LEVEL'] = '2'
os.environ['TF_ENABLE_ONEDNN_OPTS'] = '0'

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
YUNET_PATH = os.path.join(BASE_DIR, "yunet.onnx")
TFLITE_PATH = os.path.join(BASE_DIR, "model_drowsiness_int8.tflite")
KERAS_PATH = os.path.join(BASE_DIR, "model_drowsiness_fp32.keras")
SCREENSHOTS_DIR = os.path.join(BASE_DIR, "test_screenshots")

TARGET_W = 64
TARGET_H = 32

class AudioBuzzer:
    """Pemutar nada buzzer emulasi ESP32-S3 (non-blocking)"""
    def __init__(self, enabled=True):
        self.enabled = enabled and HAS_WINSOUND
        self.is_playing = False
        self.lock = threading.Lock()

    def beep(self, freq=2500, duration_ms=250):
        if not self.enabled:
            return
        with self.lock:
            if self.is_playing:
                return
            self.is_playing = True

        def _run():
            try:
                winsound.Beep(freq, duration_ms)
            except Exception:
                pass
            finally:
                with self.lock:
                    self.is_playing = False

        threading.Thread(target=_run, daemon=True).start()

    def toggle(self):
        self.enabled = not self.enabled
        return self.enabled


class DrowsinessDetector:
    """Engine inferensi pendeteksi kantuk (INT8 TFLite / FP32 Keras)"""
    def __init__(self, mode="int8"):
        self.mode = mode.lower()
        self.tflite_interpreter = None
        self.keras_model = None
        self.in_scale = 1.0 / 255.0
        self.in_zp = -128
        self.out_scale = 1.0 / 256.0
        self.out_zp = -128

        self._load_models()

    def _load_models(self):
        import tensorflow as tf
        # Load TFLite Model
        if os.path.exists(TFLITE_PATH):
            try:
                self.tflite_interpreter = tf.lite.Interpreter(model_path=TFLITE_PATH)
                self.tflite_interpreter.allocate_tensors()
                in_details = self.tflite_interpreter.get_input_details()[0]
                out_details = self.tflite_interpreter.get_output_details()[0]
                self.in_idx = in_details['index']
                self.out_idx = out_details['index']
                self.in_scale, self.in_zp = in_details['quantization']
                self.out_scale, self.out_zp = out_details['quantization']
                print(f"[OK] TFLite INT8 Model loaded: {TFLITE_PATH}")
            except Exception as e:
                print(f"[!] Gagal memuat TFLite: {e}")

        # Load Keras FP32 Model if available
        if os.path.exists(KERAS_PATH):
            try:
                self.keras_model = tf.keras.models.load_model(KERAS_PATH, compile=False)
                print(f"[OK] Keras FP32 Model loaded: {KERAS_PATH}")
            except Exception as e:
                print(f"[!] Info: Keras FP32 belum dimuat: {e}")

    def switch_mode(self):
        if self.mode == "int8" and self.keras_model is not None:
            self.mode = "fp32"
        else:
            self.mode = "int8"
        return self.mode

    def predict(self, clahe_roi_64x32):
        """
        Input: clahe_roi_64x32 (32, 64) uint8 [0..255]
        Output: prob (float 0.0 .. 1.0), latency_ms (float)
        """
        t0 = time.perf_counter()

        if self.mode == "int8" and self.tflite_interpreter is not None:
            # Full Integer Quantization INT8 [-128..127]
            q_in = (clahe_roi_64x32.astype(np.int16) - 128).astype(np.int8).reshape(1, 32, 64, 1)
            self.tflite_interpreter.set_tensor(self.in_idx, q_in)
            self.tflite_interpreter.invoke()
            q_out = self.tflite_interpreter.get_tensor(self.out_idx)[0][0]
            prob = (float(q_out) - self.out_zp) * self.out_scale
        else:
            # Fallback / FP32 Keras
            fp_in = (clahe_roi_64x32.astype(np.float32) / 255.0).reshape(1, 32, 64, 1)
            if self.keras_model is not None:
                prob = float(self.keras_model(fp_in, training=False)[0][0])
            else:
                prob = 0.0

        latency_ms = (time.perf_counter() - t0) * 1000.0
        prob = float(np.clip(prob, 0.0, 1.0))
        return prob, latency_ms


class FaceEyeTracker:
    """Pelacak wajah & pemotong area kedua mata (Multi-Tier)"""
    def __init__(self, score_thresh=0.25):
        self.yunet = None
        self.haar_face = None
        self.haar_eye = None
        self.clahe_proc = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(4, 4))
        self.current_frame_size = (0, 0)

        # Inisialisasi YuNet ONNX
        if os.path.exists(YUNET_PATH):
            try:
                self.yunet = cv2.FaceDetectorYN.create(
                    YUNET_PATH, "", (320, 240), score_threshold=score_thresh
                )
                print(f"[OK] YuNet Face & Landmark Tracker aktif: {YUNET_PATH}")
            except Exception as e:
                print(f"[!] Gagal inisialisasi YuNet: {e}")

        # Inisialisasi Haar Cascade (Fallback)
        try:
            self.haar_face = cv2.CascadeClassifier(cv2.data.haarcascades + 'haarcascade_frontalface_default.xml')
            self.haar_eye = cv2.CascadeClassifier(cv2.data.haarcascades + 'haarcascade_eye.xml')
        except Exception:
            pass

    def detect_and_crop(self, bgr_frame, gray_frame):
        """
        Mendeteksi wajah dan mengekstrak ROI mata 64x32 identik dengan firmware ESP32-S3.
        Returns:
            raw_roi (32, 64) uint8 or None,
            clahe_roi (32, 64) uint8 or None,
            meta dict (bbox, landmarks, track_tier, latency_ms)
        """
        t0 = time.perf_counter()
        h, w = gray_frame.shape

        meta = {
            "tier": 0,
            "face_box": None,
            "eye_landmarks": None,
            "crop_box": None,
            "detect_ms": 0.0
        }

        # --- TIER 1: YuNet Deep Learning Detector ---
        if self.yunet is not None:
            if (w, h) != self.current_frame_size:
                self.yunet.setInputSize((w, h))
                self.current_frame_size = (w, h)

            _, faces = self.yunet.detect(bgr_frame)

            # Jika pencahayaan redup, coba boost CLAHE untuk re-detect
            if faces is None or len(faces) == 0:
                clahe_temp = cv2.createCLAHE(clipLimit=2.5, tileGridSize=(8, 8))
                enhanced_bgr = cv2.cvtColor(clahe_temp.apply(gray_frame), cv2.COLOR_GRAY2BGR)
                _, faces = self.yunet.detect(enhanced_bgr)

            if faces is not None and len(faces) > 0:
                # Pilih wajah dengan confidence tertinggi
                best_face = sorted(faces, key=lambda f: f[14], reverse=True)[0]
                fx, fy, fw, fh = int(best_face[0]), int(best_face[1]), int(best_face[2]), int(best_face[3])
                re_x, re_y = float(best_face[4]), float(best_face[5])
                le_x, le_y = float(best_face[6]), float(best_face[7])

                meta["tier"] = 1
                meta["face_box"] = (fx, fy, fw, fh)
                meta["eye_landmarks"] = ((int(re_x), int(re_y)), (int(le_x), int(le_y)))

                mid_x = (re_x + le_x) / 2.0
                mid_y = (re_y + le_y) / 2.0
                ipd = np.sqrt((le_x - re_x)**2 + (le_y - re_y)**2)
                box_w = max(64, int(ipd * 2.3))
                box_w = min(w, box_w)
                box_h = int(box_w * 0.5)

                x1 = max(0, int(round(mid_x - box_w / 2.0)))
                y1 = max(0, int(round(mid_y - box_h / 2.0)))
                x2 = min(w, x1 + box_w)
                y2 = min(h, y1 + box_h)
                if x2 - x1 < box_w:
                    x1 = max(0, x2 - box_w)
                if y2 - y1 < box_h:
                    y1 = max(0, y2 - box_h)

                meta["crop_box"] = (x1, y1, x2 - x1, y2 - y1)
                crop = gray_frame[y1:y2, x1:x2]
                if crop.size > 0:
                    raw_roi = cv2.resize(crop, (TARGET_W, TARGET_H), interpolation=cv2.INTER_AREA)
                    clahe_roi = self.clahe_proc.apply(raw_roi)
                    meta["detect_ms"] = (time.perf_counter() - t0) * 1000.0
                    return raw_roi, clahe_roi, meta

        # --- TIER 2: Haar Cascade Fallback ---
        if self.haar_face is not None:
            faces = self.haar_face.detectMultiScale(gray_frame, scaleFactor=1.1, minNeighbors=3, minSize=(60, 60))
            if len(faces) > 0:
                faces = sorted(faces, key=lambda f: f[2] * f[3], reverse=True)
                fx, fy, fw, fh = faces[0]
                meta["tier"] = 2
                meta["face_box"] = (fx, fy, fw, fh)

                search_y1 = fy + int(fh * 0.15)
                search_y2 = fy + int(fh * 0.65)
                face_eye_roi = gray_frame[search_y1:search_y2, fx:fx+fw]
                eyes = self.haar_eye.detectMultiScale(face_eye_roi, scaleFactor=1.1, minNeighbors=3, minSize=(14, 14)) if self.haar_eye else ()

                if len(eyes) >= 2:
                    eyes = sorted(eyes, key=lambda e: e[0])
                    e1_x = fx + eyes[0][0] + eyes[0][2] // 2
                    e1_y = search_y1 + eyes[0][1] + eyes[0][3] // 2
                    e2_x = fx + eyes[-1][0] + eyes[-1][2] // 2
                    e2_y = search_y1 + eyes[-1][1] + eyes[-1][3] // 2
                    mid_x, mid_y = (e1_x + e2_x) // 2, (e1_y + e2_y) // 2
                    box_w = max(64, int(abs(e2_x - e1_x) * 2.2))
                    box_h = int(box_w * 0.5)
                else:
                    mid_x = fx + fw // 2
                    mid_y = fy + int(fh * 0.42)
                    box_w = int(fw * 0.72)
                    box_h = int(box_w * 0.5)

                x1 = max(0, mid_x - box_w // 2)
                y1 = max(0, mid_y - box_h // 2)
                x2 = min(w, x1 + box_w)
                y2 = min(h, y1 + box_h)
                meta["crop_box"] = (x1, y1, x2 - x1, y2 - y1)
                crop = gray_frame[y1:y2, x1:x2]
                if crop.size > 0:
                    raw_roi = cv2.resize(crop, (TARGET_W, TARGET_H), interpolation=cv2.INTER_AREA)
                    clahe_roi = self.clahe_proc.apply(raw_roi)
                    meta["detect_ms"] = (time.perf_counter() - t0) * 1000.0
                    return raw_roi, clahe_roi, meta

        # --- TIER 3: Center Anatomical Fallback ---
        cx = (w - TARGET_W * 2) // 2
        cy = int(h * 0.45) - TARGET_H
        crop = gray_frame[cy:cy + TARGET_H * 2, cx:cx + TARGET_W * 2]
        meta["tier"] = 3
        meta["crop_box"] = (cx, cy, TARGET_W * 2, TARGET_H * 2)
        meta["detect_ms"] = (time.perf_counter() - t0) * 1000.0
        if crop.size > 0:
            raw_roi = cv2.resize(crop, (TARGET_W, TARGET_H), interpolation=cv2.INTER_AREA)
            clahe_roi = self.clahe_proc.apply(raw_roi)
            return raw_roi, clahe_roi, meta

        return None, None, meta


def draw_hud(display_frame, raw_roi, clahe_roi, meta, state, closed_sec, prob,
             fps, infer_ms, detector_mode, buzzer_enabled, microsleep_count,
             threshold, microsleep_thresh_sec):
    """Menggambar tampilan HUD visual informatif di atas video webcam"""
    h_disp, w_disp = display_frame.shape[:2]

    # 1. Gambar Bounding Box Wajah & Mata pada Frame Utama
    if meta.get("crop_box") is not None:
        cx, cy, cw, ch = meta["crop_box"]
        # Warna box: Hijau jika Siaga, Kuning jika Berkedip, Merah jika Microsleep
        if state == "MICROSLEEP":
            box_col = (0, 0, 255) # Merah
            thickness = 3
        elif state == "BLINKING":
            box_col = (0, 215, 255) # Kuning keemasan
            thickness = 2
        else:
            box_col = (0, 255, 0) # Hijau
            thickness = 2

        cv2.rectangle(display_frame, (cx, cy), (cx + cw, cy + ch), box_col, thickness)
        tag = f"Eye ROI ({cw}x{ch})"
        cv2.putText(display_frame, tag, (cx, max(18, cy - 6)),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.45, box_col, 1, cv2.LINE_AA)

    if meta.get("face_box") is not None:
        fx, fy, fw, fh = meta["face_box"]
        cv2.rectangle(display_frame, (fx, fy), (fx + fw, fy + fh), (200, 200, 200), 1)

    if meta.get("eye_landmarks") is not None:
        (re, le) = meta["eye_landmarks"]
        cv2.circle(display_frame, re, 4, (255, 120, 0), -1)
        cv2.circle(display_frame, le, 4, (255, 120, 0), -1)

    # Efek flash merah pada tepi layar jika terjadi microsleep
    if state == "MICROSLEEP" and int(time.time() * 4) % 2 == 0:
        cv2.rectangle(display_frame, (0, 0), (w_disp - 1, h_disp - 1), (0, 0, 255), 8)

    # 2. Buat Side Panel di Sebelah Kanan (Lebar 320 px)
    SIDEBAR_W = 320
    sidebar = np.zeros((h_disp, SIDEBAR_W, 3), dtype=np.uint8)
    sidebar[:] = (24, 24, 28) # Latar gelap modern

    # Header Panel
    cv2.putText(sidebar, "ESP32-S3 TinyML HUD", (15, 30),
                cv2.FONT_HERSHEY_DUPLEX, 0.65, (0, 230, 255), 1, cv2.LINE_AA)
    cv2.putText(sidebar, "Driver Fatigue Detection", (15, 48),
                cv2.FONT_HERSHEY_SIMPLEX, 0.4, (160, 160, 160), 1, cv2.LINE_AA)
    cv2.line(sidebar, (15, 58), (SIDEBAR_W - 15, 58), (55, 55, 60), 1)

    y_pos = 78
    # Section: ROI Previews
    cv2.putText(sidebar, "EYE ROI INSPECTION", (15, y_pos),
                cv2.FONT_HERSHEY_SIMPLEX, 0.45, (200, 200, 200), 1, cv2.LINE_AA)
    y_pos += 12

    # Kotak Raw Crop 64x32 diperbesar jadi 136x68
    zoom_w, zoom_h = 136, 68
    if raw_roi is not None:
        raw_bgr = cv2.cvtColor(raw_roi, cv2.COLOR_GRAY2BGR)
        raw_scaled = cv2.resize(raw_bgr, (zoom_w, zoom_h), interpolation=cv2.INTER_NEAREST)
        sidebar[y_pos:y_pos+zoom_h, 15:15+zoom_w] = raw_scaled
        cv2.rectangle(sidebar, (15, y_pos), (15+zoom_w, y_pos+zoom_h), (80, 80, 80), 1)
        cv2.putText(sidebar, "Raw (64x32)", (15, y_pos + zoom_h + 14),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.38, (140, 140, 140), 1, cv2.LINE_AA)

    # Kotak CLAHE 64x32 diperbesar jadi 136x68
    if clahe_roi is not None:
        clahe_bgr = cv2.cvtColor(clahe_roi, cv2.COLOR_GRAY2BGR)
        clahe_scaled = cv2.resize(clahe_bgr, (zoom_w, zoom_h), interpolation=cv2.INTER_NEAREST)
        sidebar[y_pos:y_pos+zoom_h, 165:165+zoom_w] = clahe_scaled
        cv2.rectangle(sidebar, (165, y_pos), (165+zoom_w, y_pos+zoom_h), (0, 200, 0), 1)
        cv2.putText(sidebar, "CLAHE 2.0 (Input)", (165, y_pos + zoom_h + 14),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.38, (0, 220, 0), 1, cv2.LINE_AA)

    y_pos += zoom_h + 30
    cv2.line(sidebar, (15, y_pos), (SIDEBAR_W - 15, y_pos), (55, 55, 60), 1)
    y_pos += 20

    # Section: FSM State & Alert Status
    cv2.putText(sidebar, "SYSTEM STATE (FSM):", (15, y_pos),
                cv2.FONT_HERSHEY_SIMPLEX, 0.42, (180, 180, 180), 1, cv2.LINE_AA)
    y_pos += 24

    if state == "AWAKE":
        state_txt = "SIAGA (AWAKE)"
        state_col = (0, 255, 0)
        desc = "Mata Terbuka - Normal"
    elif state == "BLINKING":
        state_txt = "KEDIP (BLINK)"
        state_col = (0, 215, 255)
        desc = f"Mata Tertutup ({closed_sec:.2f}s)"
    else: # MICROSLEEP
        state_txt = "MICROSLEEP!"
        state_col = (0, 0, 255)
        desc = f"BAHAYA >= {microsleep_thresh_sec:.1f}s (ALARM ON)"

    cv2.rectangle(sidebar, (15, y_pos - 18), (SIDEBAR_W - 15, y_pos + 18), (state_col[0]//6, state_col[1]//6, state_col[2]//6), -1)
    cv2.rectangle(sidebar, (15, y_pos - 18), (SIDEBAR_W - 15, y_pos + 18), state_col, 2)
    cv2.putText(sidebar, state_txt, (25, y_pos + 6),
                cv2.FONT_HERSHEY_DUPLEX, 0.65, state_col, 1, cv2.LINE_AA)
    y_pos += 30
    cv2.putText(sidebar, desc, (18, y_pos),
                cv2.FONT_HERSHEY_SIMPLEX, 0.38, state_col, 1, cv2.LINE_AA)

    y_pos += 22
    # Progress Bar Penutupan Mata menuju Microsleep
    bar_w = SIDEBAR_W - 30
    bar_h = 10
    fill_ratio = min(1.0, closed_sec / max(0.1, microsleep_thresh_sec))
    fill_w = int(bar_w * fill_ratio)
    cv2.rectangle(sidebar, (15, y_pos), (15 + bar_w, y_pos + bar_h), (40, 40, 45), -1)
    if fill_w > 0:
        bar_col = (0, 255, 0) if fill_ratio < 0.6 else ((0, 215, 255) if fill_ratio < 1.0 else (0, 0, 255))
        cv2.rectangle(sidebar, (15, y_pos), (15 + fill_w, y_pos + bar_h), bar_col, -1)
    cv2.rectangle(sidebar, (15, y_pos), (15 + bar_w, y_pos + bar_h), (80, 80, 85), 1)

    y_pos += 26
    # Section: AI Model Metrics
    cv2.putText(sidebar, f"DROWSY PROBABILITY: {prob*100:.1f}%", (15, y_pos),
                cv2.FONT_HERSHEY_SIMPLEX, 0.42, (200, 200, 200), 1, cv2.LINE_AA)
    y_pos += 10
    # Prob Gauge Bar
    prob_fill = int(bar_w * prob)
    pcol = (0, 255, 0) if prob < 0.4 else ((0, 215, 255) if prob < threshold else (0, 0, 255))
    cv2.rectangle(sidebar, (15, y_pos), (15 + bar_w, y_pos + 8), (40, 40, 45), -1)
    cv2.rectangle(sidebar, (15, y_pos), (15 + prob_fill, y_pos + 8), pcol, -1)
    cv2.line(sidebar, (15 + int(bar_w * threshold), y_pos - 2), (15 + int(bar_w * threshold), y_pos + 10), (255, 255, 255), 1)

    y_pos += 26
    cv2.line(sidebar, (15, y_pos), (SIDEBAR_W - 15, y_pos), (55, 55, 60), 1)
    y_pos += 20

    # Section: Performance & Stats
    lines = [
        ("Engine Model", f"{detector_mode.upper()} ({'INT8' if detector_mode=='int8' else 'FP32'})"),
        ("Infer Latency", f"{infer_ms:.2f} ms"),
        ("Detect Latency", f"{meta.get('detect_ms', 0):.1f} ms"),
        ("Live FPS", f"{fps:.1f} FPS"),
        ("Microsleep Count", f"{microsleep_count} kali"),
        ("Sound Buzzer", f"{'AKTIF (Beep)' if buzzer_enabled else 'MUTED'}")
    ]
    for lbl, val in lines:
        cv2.putText(sidebar, lbl + ":", (15, y_pos),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.38, (150, 150, 150), 1, cv2.LINE_AA)
        cv2.putText(sidebar, val, (155, y_pos),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.38, (230, 230, 230), 1, cv2.LINE_AA)
        y_pos += 18

    # Section: Controls / Petunjuk Tombol
    y_pos = h_disp - 95
    cv2.line(sidebar, (15, y_pos), (SIDEBAR_W - 15, y_pos), (55, 55, 60), 1)
    y_pos += 18
    cv2.putText(sidebar, "KONTROL PINTASAN KEYBOARD:", (15, y_pos),
                cv2.FONT_HERSHEY_SIMPLEX, 0.38, (0, 230, 255), 1, cv2.LINE_AA)
    y_pos += 16
    cv2.putText(sidebar, "[M] Ganti Model (INT8 / FP32)", (15, y_pos),
                cv2.FONT_HERSHEY_SIMPLEX, 0.34, (180, 180, 180), 1, cv2.LINE_AA)
    y_pos += 14
    cv2.putText(sidebar, "[B] Mute / Unmute Buzzer", (15, y_pos),
                cv2.FONT_HERSHEY_SIMPLEX, 0.34, (180, 180, 180), 1, cv2.LINE_AA)
    y_pos += 14
    cv2.putText(sidebar, "[R] Reset Counter  |  [S] Screenshot", (15, y_pos),
                cv2.FONT_HERSHEY_SIMPLEX, 0.34, (180, 180, 180), 1, cv2.LINE_AA)
    y_pos += 14
    cv2.putText(sidebar, "[Q] / [ESC] Keluar Program", (15, y_pos),
                cv2.FONT_HERSHEY_SIMPLEX, 0.34, (180, 180, 180), 1, cv2.LINE_AA)

    # Gabungkan frame kamera dengan sidebar
    combined = np.hstack([display_frame, sidebar])
    return combined


def test_on_dataset(detector, max_samples=30):
    """Menguji model langsung terhadap dataset_64x32_ptq.npz tanpa kamera"""
    npz_path = os.path.join(BASE_DIR, "dataset_64x32_ptq.npz")
    if not os.path.exists(npz_path):
        print(f"[-] File dataset {npz_path} tidak ditemukan.")
        return

    print("=" * 65)
    print(f"  PENGUJIAN MODEL {detector.mode.upper()} PADA DATASET OFFLINE")
    print("=" * 65)
    data = np.load(npz_path)
    X = data["X_train"].reshape(-1, 32, 64)
    y = data["y"]

    total = min(max_samples, len(X))
    indices = np.random.choice(len(X), total, replace=False)

    correct = 0
    times = []
    print(f"[*] Menjalankan inferensi pada {total} sampel acak...")

    for i, idx in enumerate(indices):
        sample_img = (X[idx] * 255.0).astype(np.uint8)
        label = int(y[idx])
        prob, latency = detector.predict(sample_img)
        pred = 1 if prob >= 0.5 else 0
        is_corr = (pred == label)
        if is_corr:
            correct += 1
        times.append(latency)

        lbl_str = "Drowsy (1)" if label == 1 else "Alert  (0)"
        pred_str = "Drowsy (1)" if pred == 1 else "Alert  (0)"
        status = "[CORRECT]" if is_corr else "[WRONG]"
        print(f"  Sampel #{i+1:02d} | Label: {lbl_str} | Pred: {pred_str} (Prob: {prob:.4f}) | {latency:.2f}ms | {status}")

    acc = (correct / total) * 100.0
    avg_t = np.mean(times)
    print("-" * 65)
    print(f"Akurasi Pengujian : {correct}/{total} ({acc:.2f}%)")
    print(f"Rata-rata Inferensi: {avg_t:.2f} ms / frame ({1000.0/max(avg_t, 0.01):.1f} FPS teoretis)")
    print("=" * 65)


def run_laptop_webcam_test(source=0, threshold=0.5, microsleep_thresh=1.5,
                           initial_model="int8", enable_sound=True):
    """Main loop pengujian real-time dengan kamera laptop"""
    print("\n" + "=" * 70)
    print("  MEMULAI APLIKASI DETEKSI KELELAHAN PENGEMUDI (LAPTOP TEST)")
    print("  Model Tiny-CNN Kuantisasi INT8 & YuNet Facial Landmark Tracker")
    print("=" * 70)

    # Inisialisasi Detektor AI
    print("[*] Memuat model detektor...")
    detector = DrowsinessDetector(mode=initial_model)

    # Inisialisasi Tracker Wajah & Mata
    print("[*] Menginisialisasi pelacak mata...")
    tracker = FaceEyeTracker()

    # Inisialisasi Emulasi Buzzer Audio
    buzzer = AudioBuzzer(enabled=enable_sound)
    if buzzer.enabled:
        print("[*] Emulasi Buzzer Audio Windows: AKTIF")
    else:
        print("[*] Audio Buzzer: NON-AKTIF")

    # Buka Sumber Kamera
    print(f"[*] Membuka video source ({source})...")
    cap = cv2.VideoCapture(source)
    if not cap.isOpened():
        print(f"[!] Gagal membuka kamera dengan indeks {source}.")
        print("[i] Mencoba membuka kamera alternatif index 1...")
        cap = cv2.VideoCapture(1)
        if not cap.isOpened():
            print("[-] Tidak ada webcam yang terdeteksi.")
            print("[i] Menjalankan pengujian offline pada sampel dataset...")
            test_on_dataset(detector)
            return

    # Set resolusi kamera standar 640x480
    cap.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)

    actual_w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    actual_h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    print(f"[✓] Kamera terhubung! Resolusi Input: {actual_w}x{actual_h}")
    print("[✓] Jendela GUI OpenCV sedang dibuka. Tekan 'q' pada jendela untuk keluar.\n")

    # State Machine Variables
    state = "AWAKE"
    closed_start_time = None
    closed_duration = 0.0
    microsleep_count = 0
    in_microsleep_event = False

    fps_history = []
    prev_frame_time = time.perf_counter()

    cv2.namedWindow("ESP32-S3 Fatigue Detection HUD (Laptop Testing)", cv2.WINDOW_AUTOSIZE)

    try:
        while True:
            ret, frame = cap.read()
            if not ret:
                print("[-] Stream kamera terputus atau frame kosong.")
                break

            now = time.perf_counter()
            dt = now - prev_frame_time
            prev_frame_time = now
            fps = 1.0 / dt if dt > 0 else 30.0
            fps_history.append(fps)
            if len(fps_history) > 15:
                fps_history.pop(0)
            avg_fps = float(np.mean(fps_history))

            # Flip horizontal (mirror selfie camera agar natural)
            frame = cv2.flip(frame, 1)
            gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)

            # 1. Deteksi Wajah & Potong ROI Mata 64x32
            raw_roi, clahe_roi, meta = tracker.detect_and_crop(frame, gray)

            # 2. Inferensi Model AI
            if clahe_roi is not None:
                prob, infer_ms = detector.predict(clahe_roi)
            else:
                prob, infer_ms = 0.0, 0.0

            # 3. Logika Finite State Machine (FSM) Microsleep (>= 1.5 detik)
            is_eye_closed = (prob >= threshold)

            if is_eye_closed:
                if closed_start_time is None:
                    closed_start_time = time.time()
                closed_duration = time.time() - closed_start_time

                if closed_duration >= microsleep_thresh:
                    state = "MICROSLEEP"
                    buzzer.beep(freq=2500, duration_ms=250)
                    if not in_microsleep_event:
                        microsleep_count += 1
                        in_microsleep_event = True
                else:
                    state = "BLINKING"
            else:
                closed_start_time = None
                closed_duration = 0.0
                state = "AWAKE"
                in_microsleep_event = False

            # 4. Gambar Tampilan HUD Lengkap
            hud_view = draw_hud(
                display_frame=frame,
                raw_roi=raw_roi,
                clahe_roi=clahe_roi,
                meta=meta,
                state=state,
                closed_sec=closed_duration,
                prob=prob,
                fps=avg_fps,
                infer_ms=infer_ms,
                detector_mode=detector.mode,
                buzzer_enabled=buzzer.enabled,
                microsleep_count=microsleep_count,
                threshold=threshold,
                microsleep_thresh_sec=microsleep_thresh
            )

            cv2.imshow("ESP32-S3 Fatigue Detection HUD (Laptop Testing)", hud_view)

            # Tangani Tombol Keyboard
            key = cv2.waitKey(1) & 0xFF
            if key in [ord('q'), ord('Q'), 27]: # 'q' atau ESC
                print("[*] Menghentikan pengujian...")
                break
            elif key in [ord('m'), ord('M')]:
                new_mode = detector.switch_mode()
                print(f"[i] Mode model diubah ke: {new_mode.upper()}")
            elif key in [ord('b'), ord('B')]:
                b_stat = buzzer.toggle()
                print(f"[i] Audio Buzzer: {'AKTIF' if b_stat else 'MUTED'}")
            elif key in [ord('r'), ord('R')]:
                microsleep_count = 0
                closed_start_time = None
                closed_duration = 0.0
                state = "AWAKE"
                print("[i] Statistik dan counter di-reset.")
            elif key in [ord('s'), ord('S')]:
                os.makedirs(SCREENSHOTS_DIR, exist_ok=True)
                fn = os.path.join(SCREENSHOTS_DIR, f"screenshot_{int(time.time())}.png")
                cv2.imwrite(fn, hud_view)
                print(f"[✓] Screenshot disimpan: {fn}")

    finally:
        cap.release()
        cv2.destroyAllWindows()
        print("[✓] Pengujian selesai.")


def main():
    parser = argparse.ArgumentParser(description="Pengujian Model Fatigue Detection pada Laptop")
    parser.add_argument("--source", default="0", help="Indeks kamera (0/1) atau path file video/gambar")
    parser.add_argument("--threshold", type=float, default=0.5, help="Ambang probabilitas kantuk (default: 0.5)")
    parser.add_argument("--microsleep", type=float, default=1.5, help="Durasi microsleep dalam detik (default: 1.5)")
    parser.add_argument("--model", choices=["int8", "fp32"], default="int8", help="Model inferensi: int8 atau fp32")
    parser.add_argument("--no-sound", action="store_true", help="Nonaktifkan suara buzzer alarm")
    parser.add_argument("--test-dataset", action="store_true", help="Jalankan pengujian offline pada sampel dataset NPZ")

    args = parser.parse_args()

    # Konversi source ke integer jika berupa angka (indeks webcam)
    source_val = args.source
    if str(source_val).isdigit():
        source_val = int(source_val)

    if args.test_dataset:
        detector = DrowsinessDetector(mode=args.model)
        test_on_dataset(detector)
    else:
        run_laptop_webcam_test(
            source=source_val,
            threshold=args.threshold,
            microsleep_thresh=args.microsleep,
            initial_model=args.model,
            enable_sound=not args.no_sound
        )

if __name__ == "__main__":
    main()
