"""
=============================================================================
PIPELINE PRAPEMROSESAN, VISUALISASI & EKSPOR INT8 (SKRIPSI SPECIFICATION)
=============================================================================
Spesifikasi Teknis:
1. Input Tensor:
   - Format Kanal: Grayscale murni (1-kanal / 8-bit uint8 [0..255])
   - Dimensi ROI: 64x32 piksel (Kedua mata + jembatan hidung) / 32x32 piksel
2. Pipeline Wajib:
   - Pemotongan ROI (Cropping): Area mata 64x32 dipotong terlebih dahulu
   - Aplikasi CLAHE: clipLimit: 2.0, tileGridSize: (4, 4) pada ROI
   - Normalisasi: Penskalaan nilai piksel ke [0.0, 1.0] float32
3. Format Ekspor Akhir:
   - Matriks terkuantisasi INT8 [-128..127] untuk Full Integer Post-Training
     Quantization (PTQ) TensorFlow Lite for Microcontrollers (TFLite Micro).
4. Output Visual:
   - 'dataset_preview.png' : Grid komparasi visual kualitas tinggi
   - 'view_preprocessed.html' : Dashboard inspeksi interaktif di browser
   - './dataset_processed/' : Folder citra hasil pemrosesan 64x32
=============================================================================
"""

import os
import sys
import glob
import numpy as np
from PIL import Image, ImageDraw, ImageFont
import shutil

# Pastikan output konsol kompatibel dengan Windows
if hasattr(sys.stdout, 'reconfigure'):
    sys.stdout.reconfigure(encoding='utf-8')

DATASET_DIR = "./dataset"
PROCESSED_DIR = "./dataset_processed"
OUTPUT_NPZ = "./dataset_64x32_ptq.npz"
HEADER_OUTPUT = "./include/sample_test_input.h"
PREVIEW_IMG = "./dataset_preview.png"
HTML_VIEWER = "./view_preprocessed.html"

TARGET_W = 64
TARGET_H = 32

def apply_clahe_np(img, clip_limit=2.0, grid_size=(4, 4)):
    """
    Algoritma CLAHE matematika murni (identik dengan implementasi C++ di ESP32 & cv2.createCLAHE).
    - clipLimit = 2.0
    - tileGridSize = (4, 4)
    """
    h, w = img.shape
    gx, gy = grid_size
    tw, th = w // gx, h // gy
    n_pix = tw * th
    clip_thresh = max(1, int(clip_limit * n_pix / 256.0 + 0.5))

    cdfs = np.zeros((gy, gx, 256), dtype=np.uint8)
    for r in range(gy):
        for c in range(gx):
            tile = img[r*th:(r+1)*th, c*tw:(c+1)*tw]
            hist, _ = np.histogram(tile, bins=256, range=(0, 256))
            excess = np.sum(np.maximum(0, hist - clip_thresh))
            clipped = np.minimum(hist, clip_thresh)
            clipped += excess // 256
            clipped[:excess % 256] += 1
            cdf = np.cumsum(clipped)
            cdfs[r, c] = np.clip(np.round(cdf * 255.0 / n_pix), 0, 255).astype(np.uint8)

    out = np.zeros_like(img)
    for y in range(h):
        for x in range(w):
            fx = (x / tw) - 0.5
            fy = (y / th) - 0.5
            x1, y1 = int(np.floor(fx)), int(np.floor(fy))
            x2, y2 = x1 + 1, y1 + 1
            wx2, wy2 = fx - x1, fy - y1
            wx1, wy1 = 1.0 - wx2, 1.0 - wy2
            cx1 = np.clip(x1, 0, gx - 1)
            cx2 = np.clip(x2, 0, gx - 1)
            cy1 = np.clip(y1, 0, gy - 1)
            cy2 = np.clip(y2, 0, gy - 1)
            p = img[y, x]
            v11, v12 = cdfs[cy1, cx1, p], cdfs[cy2, cx1, p]
            v21, v22 = cdfs[cy1, cx2, p], cdfs[cy2, cx2, p]
            val = wy1 * (wx1 * v11 + wx2 * v21) + wy2 * (wx1 * v12 + wx2 * v22)
            out[y, x] = int(np.clip(np.round(val), 0, 255))
    return out

# Inisialisasi Detektor: YuNet (Deep Learning Landmark Tracker) & Fallback Haar Cascade
YUNET_MODEL = "./yunet.onnx"
YUNET_DETECTOR = None
FACE_CASCADE = None
EYE_CASCADE = None
OPENCV_AVAILABLE = False

try:
    import cv2
    FACE_CASCADE = cv2.CascadeClassifier(cv2.data.haarcascades + 'haarcascade_frontalface_default.xml')
    EYE_CASCADE = cv2.CascadeClassifier(cv2.data.haarcascades + 'haarcascade_eye.xml')
    if os.path.exists(YUNET_MODEL):
        YUNET_DETECTOR = cv2.FaceDetectorYN.create(YUNET_MODEL, "", (320, 240), score_threshold=0.25)
    OPENCV_AVAILABLE = True
except Exception:
    OPENCV_AVAILABLE = False

def detect_and_crop_eyes_dynamic(gray_img):
    """
    Mendeteksi posisi kedua mata secara dinamis menggunakan arsitektur multi-tier:
    1. Tier 1 (Utama): Deep Learning YuNet Landmark Tracker (akurasi >98%, tahan kepala
       menunduk/nodding, rambut berponi, kacamata, dan rotasi kepala saat mengantuk).
    2. Tier 2 (Fallback): Haar Cascade Frontal Face + Eye Cascade.
    3. Tier 3 (Anatomical Eye Fallback): Estimasi posisi mata berdasarkan proporsi anatomi.
    """
    h_orig, w_orig = gray_img.shape
    if (w_orig, h_orig) == (TARGET_W, TARGET_H):
        return gray_img # Sudah berukuran 64x32

    # Filter citra pitch-black (IR mati saat pengambilan data, tidak ada kontur wajah)
    if np.mean(gray_img) < 20 and np.max(gray_img) < 70:
        return None

    if not OPENCV_AVAILABLE:
        cx, cy = (w_orig - TARGET_W) // 2, int(h_orig * 0.48) - TARGET_H // 2
        return gray_img[cy:cy+TARGET_H, cx:cx+TARGET_W]

    # --- TIER 1: YUNET DEEP LEARNING DETECTOR (Kuat terhadap Nodding & Poni) ---
    if YUNET_DETECTOR is not None:
        try:
            bgr_img = cv2.cvtColor(gray_img, cv2.COLOR_GRAY2BGR)
            YUNET_DETECTOR.setInputSize((w_orig, h_orig))
            _, faces = YUNET_DETECTOR.detect(bgr_img)
            
            # Jika belum terdeteksi (kondisi pencahayaan sangat redup/IR), coba tingkatkan kontras dengan CLAHE
            if faces is None or len(faces) == 0:
                clahe_temp = cv2.createCLAHE(clipLimit=2.5, tileGridSize=(8, 8))
                enhanced_gray = clahe_temp.apply(gray_img)
                enhanced_bgr = cv2.cvtColor(enhanced_gray, cv2.COLOR_GRAY2BGR)
                _, faces = YUNET_DETECTOR.detect(enhanced_bgr)

            if faces is not None and len(faces) > 0:
                # Ambil wajah dengan confidence skor tertinggi
                faces = sorted(faces, key=lambda f: f[14], reverse=True)
                f = faces[0]
                re_x, re_y = float(f[4]), float(f[5])
                le_x, le_y = float(f[6]), float(f[7])
                
                mid_x = (re_x + le_x) / 2.0
                mid_y = (re_y + le_y) / 2.0
                ipd = np.sqrt((le_x - re_x)**2 + (le_y - re_y)**2)
                
                box_w = max(64, int(ipd * 2.3))
                box_w = min(w_orig, box_w)
                box_h = int(box_w * 0.5) # Rasio 2:1 (64:32)
                
                x1 = int(round(mid_x - box_w / 2.0))
                y1 = int(round(mid_y - box_h / 2.0))
                
                x1 = max(0, x1)
                y1 = max(0, y1)
                x2 = min(w_orig, x1 + box_w)
                y2 = min(h_orig, y1 + box_h)
                if x2 - x1 < box_w:
                    x1 = max(0, x2 - box_w)
                if y2 - y1 < box_h:
                    y1 = max(0, y2 - box_h)
                    
                cropped = gray_img[y1:y2, x1:x2]
                return cv2.resize(cropped, (TARGET_W, TARGET_H), interpolation=cv2.INTER_AREA)
        except Exception:
            pass

    # --- TIER 2: HAAR CASCADE (FALLBACK JIKA YUNET MISS) ---
    if FACE_CASCADE is not None:
        faces = FACE_CASCADE.detectMultiScale(gray_img, scaleFactor=1.1, minNeighbors=3, minSize=(50, 50))
        if len(faces) > 0:
            faces = sorted(faces, key=lambda f: f[2] * f[3], reverse=True)
            fx, fy, fw, fh = faces[0]

            eye_search_y1 = fy + int(fh * 0.15)
            eye_search_y2 = fy + int(fh * 0.65)
            face_eye_roi = gray_img[eye_search_y1:eye_search_y2, fx:fx+fw]
            eyes = EYE_CASCADE.detectMultiScale(face_eye_roi, scaleFactor=1.1, minNeighbors=3, minSize=(12, 12)) if EYE_CASCADE else ()

            if len(eyes) >= 2:
                eyes = sorted(eyes, key=lambda e: e[0])
                e1_x = fx + eyes[0][0] + eyes[0][2] // 2
                e1_y = eye_search_y1 + eyes[0][1] + eyes[0][3] // 2
                e2_x = fx + eyes[-1][0] + eyes[-1][2] // 2
                e2_y = eye_search_y1 + eyes[-1][1] + eyes[-1][3] // 2
                mid_x, mid_y = (e1_x + e2_x) // 2, (e1_y + e2_y) // 2
                box_w = max(64, int(abs(e2_x - e1_x) * 2.2))
                box_h = int(box_w * 0.5)
            elif len(eyes) == 1:
                mid_x, mid_y = fx + fw // 2, eye_search_y1 + eyes[0][1] + eyes[0][3] // 2
                box_w = int(fw * 0.75)
                box_h = int(box_w * 0.5)
            else:
                mid_x = fx + fw // 2
                mid_y = fy + int(fh * 0.42)
                box_w = int(fw * 0.72)
                box_h = int(box_w * 0.5)

            crop_x1 = max(0, mid_x - box_w // 2)
            crop_y1 = max(0, mid_y - box_h // 2)
            crop_x2 = min(w_orig, crop_x1 + box_w)
            crop_y2 = min(h_orig, crop_y1 + box_h)
            cropped = gray_img[crop_y1:crop_y2, crop_x1:crop_x2]
            return cv2.resize(cropped, (TARGET_W, TARGET_H), interpolation=cv2.INTER_AREA)

    # --- TIER 3: ANATOMICAL FALLBACK (Level Mata Pengemudi) ---
    crop_x1 = (w_orig - TARGET_W) // 2
    crop_y1 = int(h_orig * 0.48) - TARGET_H // 2
    crop_x2 = crop_x1 + TARGET_W
    crop_y2 = crop_y1 + TARGET_H
    cropped = gray_img[crop_y1:crop_y2, crop_x1:crop_x2]
    return cv2.resize(cropped, (TARGET_W, TARGET_H), interpolation=cv2.INTER_AREA)

def process_dataset():
    print("=" * 65)
    print("  ESP32-S3 DATASET PREPROCESSING & INT8 PTQ PIPELINE")
    print("  Fitur: Multi-Tier Deep Landmark Tracking (YuNet + Fallback)")
    print("  Format: Grayscale 8-bit | ROI: 64x32 | CLAHE 2.0 (4x4) | INT8")
    print("=" * 65)

    os.makedirs(os.path.join(PROCESSED_DIR, "alert"), exist_ok=True)
    os.makedirs(os.path.join(PROCESSED_DIR, "drowsy"), exist_ok=True)

    raw_crops = []
    clahe_images = []
    labels = []
    filenames = []

    classes = [("alert", 0), ("drowsy", 1)]

    total_found = 0
    for class_name, class_id in classes:
        folder = os.path.join(DATASET_DIR, class_name)
        if not os.path.exists(folder):
            continue
        files = sorted(glob.glob(os.path.join(folder, "*.jpg")) + glob.glob(os.path.join(folder, "*.png")))
        total_found += len(files)
        print(f"[*] Kelas '{class_name}': Ditemukan {len(files)} citra.")

        skipped_dark = 0
        for fpath in files:
            try:
                # 1. Buka citra sebagai 1-kanal Grayscale murni (uint8)
                orig_img = Image.open(fpath).convert('L')
                orig_arr = np.array(orig_img, dtype=np.uint8)

                # 2. Pemotongan ROI Dinamis: Melacak kedua mata ke mana pun pengemudi bergeser
                crop_arr = detect_and_crop_eyes_dynamic(orig_arr)
                if crop_arr is None:
                    skipped_dark += 1
                    continue

                # 3. Aplikasi CLAHE pada matriks ROI yang sudah terpusat di mata
                clahe_arr = apply_clahe_np(crop_arr, clip_limit=2.0, grid_size=(4, 4))

                # Simpan ke folder hasil proses
                fname = os.path.basename(fpath)
                out_path = os.path.join(PROCESSED_DIR, class_name, fname)
                Image.fromarray(clahe_arr).save(out_path, quality=100)

                raw_crops.append(crop_arr)
                clahe_images.append(clahe_arr)
                labels.append(class_id)
                filenames.append(fname)
            except Exception as e:
                print(f"  [!] Gagal memproses {fpath}: {e}")

        if skipped_dark > 0:
            print(f"  [i] Sebanyak {skipped_dark} citra dilewati karena pitch-black (IR nonaktif).")

    if not raw_crops:
        print("[-] Tidak ada data gambar yang valid.")
        return

    X_raw = np.array(raw_crops, dtype=np.uint8)
    X_clahe = np.array(clahe_images, dtype=np.uint8)
    y = np.array(labels, dtype=np.int64)

    print(f"\n[✓] Berhasil memproses {len(X_clahe)} citra:")
    print(f"    - Dimensi ROI: {TARGET_W}x{TARGET_H} (Mutlak Seragam)")
    print(f"    - Distribusi: Alert = {np.sum(y == 0)} | Drowsy = {np.sum(y == 1)}")
    print(f"    - Folder Tersimpan: {os.path.abspath(PROCESSED_DIR)}")

    # 4. Normalisasi Float32 [0.0 .. 1.0]
    X_float32 = X_clahe.astype(np.float32) / 255.0

    # 5. Skema Kalibrasi Full Integer Quantization (PTQ) ke INT8 [-128 .. 127]
    rmin, rmax = 0.0, 1.0
    qmin, qmax = -128, 127
    scale = (rmax - rmin) / (qmax - qmin)
    zero_point = int(np.round(qmin - rmin / scale)) # -128

    X_int8 = np.clip(np.round(X_float32 / scale) + zero_point, qmin, qmax).astype(np.int8)

    # 6. Simpan File NPZ
    np.savez_compressed(OUTPUT_NPZ,
                        X_raw=X_raw,
                        X_clahe=X_clahe,
                        X_train=X_float32,
                        X_int8=X_int8,
                        y=y,
                        scale=scale,
                        zero_point=zero_point)
    print(f"[✓] NPZ Dataset diekspor: {os.path.abspath(OUTPUT_NPZ)}")

    # 7. Simpan C-Header Input Sample
    os.makedirs(os.path.dirname(HEADER_OUTPUT), exist_ok=True)
    sample_flat = X_int8[0].flatten()
    sample_label = "ALERT" if y[0] == 0 else "DROWSY"
    with open(HEADER_OUTPUT, "w") as f:
        f.write("#pragma once\n")
        f.write(f"// Sample Tensor Input INT8 untuk Pengujian Inferensi ESP32-S3\n")
        f.write(f"// Dimensi: {TARGET_W}x{TARGET_H} | Label Sebenarnya: {sample_label}\n")
        f.write(f"const int INPUT_TENSOR_WIDTH = {TARGET_W};\n")
        f.write(f"const int INPUT_TENSOR_HEIGHT = {TARGET_H};\n")
        f.write(f"const float INPUT_TENSOR_SCALE = {scale:.8f}f;\n")
        f.write(f"const int INPUT_TENSOR_ZERO_POINT = {zero_point};\n\n")
        f.write(f"const int8_t SAMPLE_TEST_TENSOR[{TARGET_W * TARGET_H}] = {{\n  ")
        for i, val in enumerate(sample_flat):
            f.write(f"{val:4d},")
            if (i + 1) % 16 == 0:
                f.write("\n  ")
        f.write("\n};\n")
    print(f"[✓] C-Header Test dibuat: {os.path.abspath(HEADER_OUTPUT)}")

    # 8. Buat Gambar Visual Preview Komparasi
    generate_comparison_grid(X_raw, X_clahe, X_int8, y, filenames, scale, zero_point)

    # 9. Buat Visual HTML Dashboard
    generate_html_dashboard(X_raw, X_clahe, X_int8, y, filenames, scale, zero_point)

def generate_comparison_grid(X_raw, X_clahe, X_int8, y, filenames, scale, zero_point):
    """Membuat gambar perbandingan grid resolusi tinggi yang diperbesar 5x untuk inspeksi mata manusia."""
    num_samples = min(6, len(X_raw))
    # Ambil sampel dari alert dan drowsy jika ada
    alert_indices = np.where(y == 0)[0][:3]
    drowsy_indices = np.where(y == 1)[0][:3]
    indices = list(alert_indices) + list(drowsy_indices)
    if len(indices) < num_samples:
        indices = list(range(num_samples))

    zoom = 5
    cell_w = TARGET_W * zoom # 320
    cell_h = TARGET_H * zoom # 160
    header_h = 75
    padding = 20

    img_w = padding * 4 + cell_w * 3
    img_h = header_h + padding + len(indices) * (cell_h + 35)

    comp = Image.new('RGB', (img_w, img_h), color=(15, 23, 42)) # Slate 900
    draw = ImageDraw.Draw(comp)

    # Header Title
    draw.text((padding, 12), "ESP32-S3 DATASET PREPROCESSING VISUAL INSPECTION", fill=(56, 189, 248))
    draw.text((padding, 34), f"Format: Grayscale 8-bit | ROI: {TARGET_W}x{TARGET_H} | CLAHE (clipLimit 2.0, tileGrid 4x4) | INT8 [-128..127]", fill=(148, 163, 184))

    # Column Headers
    col1_x = padding
    col2_x = padding * 2 + cell_w
    col3_x = padding * 3 + cell_w * 2
    col_y = 56

    draw.text((col1_x, col_y), "[1] Raw Grayscale ROI", fill=(148, 163, 184))
    draw.text((col2_x, col_y), "[2] CLAHE (Equalized)", fill=(52, 211, 153))
    draw.text((col3_x, col_y), "[3] INT8 PTQ Reconstructed", fill=(192, 132, 252))

    y_offset = header_h + 10
    for idx in indices:
        lbl = "MATA TERBUKA (ALERT)" if y[idx] == 0 else "MATA TERTUTUP (DROWSY)"
        color_badge = (16, 185, 129) if y[idx] == 0 else (239, 68, 68)

        # Label badge
        draw.text((padding, y_offset - 16), f"Sampel #{idx+1}: {filenames[idx]} - {lbl}", fill=color_badge)

        # 1. Raw ROI (Scaled Nearest Neighbor for sharp pixels)
        img_raw = Image.fromarray(X_raw[idx]).resize((cell_w, cell_h), Image.Resampling.NEAREST)
        comp.paste(img_raw.convert('RGB'), (col1_x, y_offset))

        # 2. CLAHE ROI
        img_clahe = Image.fromarray(X_clahe[idx]).resize((cell_w, cell_h), Image.Resampling.NEAREST)
        comp.paste(img_clahe.convert('RGB'), (col2_x, y_offset))

        # 3. INT8 Reconstructed (Dequantize back to 0..255 untuk visualisasi)
        dequant = np.clip(np.round(((X_int8[idx].astype(np.float32) - zero_point) * scale) * 255.0), 0, 255).astype(np.uint8)
        img_int8 = Image.fromarray(dequant).resize((cell_w, cell_h), Image.Resampling.NEAREST)
        comp.paste(img_int8.convert('RGB'), (col3_x, y_offset))

        y_offset += cell_h + 35

    comp.save(PREVIEW_IMG)
    print(f"[✓] Gambar Komparasi Visual dibuat: {os.path.abspath(PREVIEW_IMG)}")

    # Salin ke brain artifact folder jika ada
    brain_dir = r"C:\Users\Legion\.gemini\antigravity-ide\brain\a85d2a90-f1a6-4c5c-9fe4-532b3717c94a"
    if os.path.exists(brain_dir):
        shutil.copy(PREVIEW_IMG, os.path.join(brain_dir, "dataset_preview.png"))

def generate_html_dashboard(X_raw, X_clahe, X_int8, y, filenames, scale, zero_point):
    """Membuat dashboard visual interaktif HTML mandiri yang dapat dibuka di browser."""
    html_cards = []

    for i in range(min(24, len(X_raw))):
        fn = filenames[i]
        lbl = "Mata Terbuka (Alert)" if y[i] == 0 else "Mata Tertutup (Drowsy)"
        badge_cls = "badge-alert" if y[i] == 0 else "badge-drowsy"

        # Simpan thumbnail sementara atau gunakan file yang sudah tersimpan
        cls_dir = "alert" if y[i] == 0 else "drowsy"
        proc_path = f"dataset_processed/{cls_dir}/{fn}"

        # Hitung statistik kontras
        mean_raw = float(np.mean(X_raw[i]))
        mean_clahe = float(np.mean(X_clahe[i]))
        std_raw = float(np.std(X_raw[i]))
        std_clahe = float(np.std(X_clahe[i]))

        card = f"""
        <div class="card">
            <div class="card-header">
                <span class="fname">{fn}</span>
                <span class="badge {badge_cls}">{lbl}</span>
            </div>
            <div class="img-compare">
                <div class="img-box">
                    <span class="lbl">Raw 64x32</span>
                    <img src="{proc_path}" class="pixel-zoom" title="CLAHE Result">
                </div>
            </div>
            <div class="stats-row">
                <span>Mean: <b>{mean_clahe:.1f}</b> (Raw: {mean_raw:.1f})</span>
                <span>Kontras (Std): <b>{std_clahe:.1f}</b> (+{std_clahe - std_raw:+.1f})</span>
            </div>
        </div>
        """
        html_cards.append(card)

    html_content = f"""<!DOCTYPE html>
<html lang="id">
<head>
<meta charset="UTF-8">
<meta name="viewport" content="width=device-width, initial-scale=1.0">
<title>Dataset Preprocessing Inspection - 64x32 CLAHE INT8</title>
<style>
:root {{ --bg: #090d16; --card: #131d31; --border: rgba(255,255,255,0.08); --text: #f1f5f9; --alert: #10b981; --drowsy: #ef4444; }}
* {{ box-sizing: border-box; margin: 0; padding: 0; }}
body {{ font-family: -apple-system, BlinkMacSystemFont, 'Segoe UI', Roboto, sans-serif; background: var(--bg); color: var(--text); padding: 1.5rem; }}
.container {{ max-width: 1200px; margin: 0 auto; display: flex; flex-direction: column; gap: 1.5rem; }}
header {{ text-align: center; border-bottom: 1px solid var(--border); padding-bottom: 1rem; }}
header h1 {{ font-size: 1.8rem; background: linear-gradient(135deg, #38bdf8, #c084fc); -webkit-background-clip: text; -webkit-text-fill-color: transparent; }}
header p {{ color: #94a3b8; font-size: 0.9rem; margin-top: 4px; }}
.spec-box {{ background: rgba(56, 189, 248, 0.06); border: 1px solid rgba(56, 189, 248, 0.25); border-radius: 12px; padding: 1rem; display: grid; grid-template-columns: repeat(auto-fit, minmax(220px, 1fr)); gap: 1rem; font-size: 0.85rem; }}
.spec-item b {{ color: #38bdf8; display: block; margin-bottom: 2px; }}
.grid {{ display: grid; grid-template-columns: repeat(auto-fill, minmax(260px, 1fr)); gap: 1.25rem; }}
.card {{ background: var(--card); border: 1px solid var(--border); border-radius: 12px; padding: 1rem; display: flex; flex-direction: column; gap: 0.75rem; box-shadow: 0 4px 15px rgba(0,0,0,0.4); }}
.card-header {{ display: flex; justify-content: space-between; align-items: center; font-size: 0.8rem; }}
.fname {{ font-weight: 700; color: #cbd5e1; }}
.badge {{ font-size: 0.7rem; font-weight: 700; padding: 3px 8px; border-radius: 999px; }}
.badge-alert {{ background: rgba(16, 185, 129, 0.2); color: #34d399; border: 1px solid #10b981; }}
.badge-drowsy {{ background: rgba(239, 68, 68, 0.2); color: #f87171; border: 1px solid #ef4444; }}
.img-compare {{ display: flex; justify-content: center; }}
.img-box {{ display: flex; flex-direction: column; align-items: center; gap: 4px; width: 100%; }}
.img-box .lbl {{ font-size: 0.7rem; color: #94a3b8; font-weight: 600; text-transform: uppercase; }}
.pixel-zoom {{ width: 100%; aspect-ratio: 2/1; image-rendering: pixelated; image-rendering: crisp-edges; border-radius: 8px; border: 1px solid rgba(255,255,255,0.15); background: #000; }}
.stats-row {{ display: flex; justify-content: space-between; font-size: 0.75rem; color: #94a3b8; border-top: 1px solid rgba(255,255,255,0.05); padding-top: 6px; }}
.stats-row b {{ color: #f1f5f9; }}
.preview-banner {{ width: 100%; border-radius: 12px; border: 1px solid var(--border); overflow: hidden; margin-bottom: 1rem; }}
.preview-banner img {{ width: 100%; display: block; }}
</style>
</head>
<body>
<div class="container">
    <header>
        <h1>Dataset Preprocessing Inspection Dashboard</h1>
        <p>Driver Fatigue Detection &bull; Pure Grayscale 8-bit &bull; ROI Crop 64x32 &bull; CLAHE (clipLimit 2.0, tileGrid 4x4) &bull; INT8 PTQ</p>
    </header>
    <div class="spec-box">
        <div class="spec-item"><b>Kanal & Format:</b> Grayscale murni 1-kanal (uint8, 0-255)</div>
        <div class="spec-item"><b>Dimensi Input:</b> {TARGET_W} &times; {TARGET_H} piksel (Mutlak Seragam)</div>
        <div class="spec-item"><b>Prapemrosesan:</b> Crop Mata $\rightarrow$ CLAHE (2.0, 4x4)</div>
        <div class="spec-item"><b>Kuantisasi Ekspor:</b> INT8 (Scale: {scale:.6f}, Zero Point: {zero_point})</div>
    </div>
    <div class="preview-banner">
        <img src="dataset_preview.png" alt="Visual Comparison Grid">
    </div>
    <div class="grid">
        {"".join(html_cards)}
    </div>
</div>
</body>
</html>"""

    with open(HTML_VIEWER, "w", encoding="utf-8") as f:
        f.write(html_content)
    print(f"[✓] Dashboard HTML Interaktif dibuat: {os.path.abspath(HTML_VIEWER)}")

if __name__ == "__main__":
    process_dataset()
