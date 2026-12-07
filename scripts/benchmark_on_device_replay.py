"""
=============================================================================
BENCHMARK ON-DEVICE DATASET REPLAY & GENERATOR DATA BAB 6 (ESP32-S3)
=============================================================================
Menjalankan pengujian langsung di mikrokontroler ESP32-S3 melalui USB Serial:
  - Bab 6.1 : Rekap Alokasi Memori (Flash, SRAM Statis, Buffer Aktivasi, Heap)
  - Bab 6.2 : Latensi Inferensi per Frame (10 sampel representatif x 10 iterasi,
              presisi mikrodetik micros() -> milidetik 2 desimal)
  - Bab 6.3 : Akurasi Klasifikasi Open vs Closed pada 300 citra dataset_uji
              (Pagi, Siang-Sore, Malam) secara apple-to-apple FP32 vs INT8
  - Bab 6.4 : (Opsional --capture-fps) Rekam 10 sampel FPS real-time kamera

Cara Pakai (otomatis flash FP32 -> uji -> flash INT8 -> uji -> buat grafik & tabel):
  python benchmark_on_device_replay.py --auto

Atau uji firmware yang sedang terpasang di ESP32-S3 saja (tanpa flash ulang):
  python benchmark_on_device_replay.py --port COM11

Atau hanya prapengolahan dataset_uji (tanpa colok ESP32-S3):
  python benchmark_on_device_replay.py --prepare-only
=============================================================================
"""

import os
import re
import sys
import csv
import json
import glob
import time
import argparse
import subprocess
import numpy as np
from PIL import Image

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    confusion_matrix,
    ConfusionMatrixDisplay,
)

import serial
import serial.tools.list_ports

if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8")

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
DATASET_UJI_DIR = os.path.join(BASE_DIR, "dataset_uji")
OUT_DIR = os.path.join(BASE_DIR, "hasil_bab6")
CACHE_NPZ = os.path.join(OUT_DIR, "dataset_uji_64x32.npz")

# Pastikan modul preprocess_dataset membaca yunet.onnx dari BASE_DIR
os.chdir(BASE_DIR)
sys.path.insert(0, BASE_DIR)
import preprocess_dataset as pp


def find_pio_executable():
    candidates = [
        os.path.expanduser(r"~\.platformio\penv\Scripts\pio.exe"),
        "pio",
    ]
    for c in candidates:
        if os.path.isfile(c):
            return c
    return "pio"


def detect_serial_port(preferred=None):
    ports = list(serial.tools.list_ports.comports())
    if preferred:
        for p in ports:
            if p.device.upper() == preferred.upper():
                return p.device
        return preferred
    # Prioritaskan ESP32-S3 USB JTAG/Serial atau CH340/CP210x
    for p in ports:
        desc = f"{p.description} {p.hwid}".lower()
        if any(k in desc for k in ["esp32", "usb jtag", "serial debug", "cp210", "ch340", "ch910", "usb serial"]):
            return p.device
    if ports:
        return ports[0].device
    return None


def prepare_dataset_uji(force=False):
    os.makedirs(OUT_DIR, exist_ok=True)
    if os.path.exists(CACHE_NPZ) and not force:
        d = np.load(CACHE_NPZ, allow_pickle=True)
        print(f"[*] Memuat cache dataset_uji terproses: {CACHE_NPZ} ({len(d['y'])} citra)")
        return (
            d["X_raw"],
            d["X_clahe"],
            d["y"],
            d["conditions"].tolist(),
            d["filenames"].tolist(),
        )

    print("=" * 70)
    print("  PRAPENGOLAHAN DATASET UJI 3 KONDISI (PAGI, SIANG-SORE, MALAM)")
    print("=" * 70)

    cond_Candidates = [
        ("pagi", "Pagi"),
        ("siang_sore", "Siang-Sore"),
        ("siang", "Siang-Sore"),
        ("malam", "Malam"),
    ]

    X_raw, X_clahe, y, conditions, filenames = [], [], [], [], []
    seen_cond_labels = set()

    for folder_name, cond_label in cond_Candidates:
        cond_path = os.path.join(DATASET_UJI_DIR, folder_name)
        if not os.path.isdir(cond_path) or cond_label in seen_cond_labels:
            continue
        seen_cond_labels.add(cond_label)

        for cls_name, cls_id in [("alert", 0), ("drowsy", 1)]:
            cls_dir = os.path.join(cond_path, cls_name)
            if not os.path.isdir(cls_dir):
                continue
            files = sorted(
                glob.glob(os.path.join(cls_dir, "*.jpg"))
                + glob.glob(os.path.join(cls_dir, "*.jpeg"))
                + glob.glob(os.path.join(cls_dir, "*.png"))
            )
            print(f"  - {cond_label:10s} | {cls_name:6s} : {len(files)} citra")
            for fpath in files:
                arr = np.array(Image.open(fpath).convert("L"), dtype=np.uint8)
                crop = pp.detect_and_crop_eyes_dynamic(arr)
                if crop is None:
                    # Fallback tengah jika sangat gelap agar jumlah sampel tetap utuh
                    h, w = arr.shape
                    cx, cy = (w - 64) // 2, int(h * 0.48) - 16
                    crop = arr[cy : cy + 32, cx : cx + 64]
                clahe = pp.apply_clahe_np(crop, clip_limit=2.0, grid_size=(4, 4))
                X_raw.append(crop)
                X_clahe.append(clahe)
                y.append(cls_id)
                conditions.append(cond_label)
                filenames.append(f"{folder_name}/{cls_name}/{os.path.basename(fpath)}")

    X_raw = np.array(X_raw, dtype=np.uint8)
    X_clahe = np.array(X_clahe, dtype=np.uint8)
    y = np.array(y, dtype=np.int32)

    np.savez_compressed(
        CACHE_NPZ,
        X_raw=X_raw,
        X_clahe=X_clahe,
        y=y,
        conditions=np.array(conditions, dtype=object),
        filenames=np.array(filenames, dtype=object),
    )
    print(f"[OK] Total {len(y)} citra uji berhasil diproses & disimpan ke {CACHE_NPZ}\n")
    return X_raw, X_clahe, y, conditions, filenames


def select_10_representative_indices(y, conditions):
    """
    Memilih 10 sampel citra uji secara deterministik & seimbang (5 Open + 5 Closed)
    mewakili Pagi, Siang-Sore, dan Malam untuk Tabel 6.2 (Latensi Inferensi).
    """
    plan = [
        ("Pagi", 0, 2),
        ("Siang-Sore", 0, 2),
        ("Malam", 0, 1),
        ("Pagi", 1, 2),
        ("Siang-Sore", 1, 2),
        ("Malam", 1, 1),
    ]
    selected = []
    for cond_label, cls_id, count in plan:
        matches = [
            i for i, (c, lbl) in enumerate(zip(conditions, y))
            if c == cond_label and lbl == cls_id
        ]
        # Ambil indeks merata di awal/tengah
        step = max(1, len(matches) // (count + 1))
        for k in range(count):
            idx = matches[min(len(matches) - 1, (k + 1) * step)]
            selected.append(idx)
    return selected[:10]


def parse_Flash_Sram_From_Build(output_text):
    ram_match = re.search(
        r"RAM:\s*\[[^\]]*\]\s*([\d\.]+)%\s*\(used\s*(\d+)\s*bytes\s*from\s*(\d+)\s*bytes\)",
        output_text,
    )
    flash_match = re.search(
        r"Flash:\s*\[[^\]]*\]\s*([\d\.]+)%\s*\(used\s*(\d+)\s*bytes\s*from\s*(\d+)\s*bytes\)",
        output_text,
    )
    info = {}
    if ram_match:
        info["ram_pct"] = float(ram_match.group(1))
        info["ram_used"] = int(ram_match.group(2))
        info["ram_total"] = int(ram_match.group(3))
    if flash_match:
        info["flash_pct"] = float(flash_match.group(1))
        info["flash_used"] = int(flash_match.group(2))
        info["flash_total"] = int(flash_match.group(3))
    return info


def build_or_upload_env(env_name, upload=False, port=None):
    pio_exe = find_pio_executable()
    cmd = [pio_exe, "run", "-e", env_name]
    if upload:
        cmd += ["-t", "upload"]
        if port:
            cmd += ["--upload-port", port]
    action_str = "BUILD & UPLOAD" if upload else "BUILD"
    print(f"[*] Menjalankan PlatformIO {action_str} untuk [{env_name}]...")
    proc = subprocess.run(cmd, cwd=BASE_DIR, capture_output=True, text=True)
    full_out = (proc.stdout or "") + "\n" + (proc.stderr or "")
    if proc.returncode != 0:
        print(full_out[-2500:])
        raise RuntimeError(f"Gagal {action_str} environment {env_name}")
    mem_info = parse_Flash_Sram_From_Build(full_out)
    if mem_info:
        print(
            f"[OK] {env_name} -> Flash: {mem_info.get('flash_used')} B ({mem_info.get('flash_pct')}%) | "
            f"SRAM Statis: {mem_info.get('ram_used')} B ({mem_info.get('ram_pct')}%)"
        )
    return mem_info


def read_line_until_prefix(ser, prefix, timeout=5.0):
    t0 = time.time()
    while time.time() - t0 < timeout:
        raw = ser.readline()
        if not raw:
            continue
        line = raw.decode("utf-8", errors="ignore").strip()
        if line.startswith(prefix):
            return line
        if line.startswith("@ERR"):
            raise RuntimeError(f"ESP32-S3 mengembalikan error: {line}")
    raise TimeoutError(f"Timeout menunggu respons '{prefix}' dari ESP32-S3")


def send_raw_frame(ser, cmd_bytes, payload_bytes):
    ser.write(cmd_bytes)
    ser.flush()
    read_line_until_prefix(ser, "@GO", timeout=3.0)
    mv = memoryview(payload_bytes)
    for off in range(0, len(mv), 512):
        ser.write(mv[off : off + 512])
        ser.flush()
        if off + 512 < len(mv):
            ack = ser.read(1)
            if ack != b".":
                raise RuntimeError(f"Sinkronisasi paket serial terputus pada offset {off}: {ack!r}")


def run_serial_replay(port, X_raw, y, conditions, filenames, lat10_indices, capture_fps_after=True, baud=115200):
    print(f"[*] Menghubungkan ke ESP32-S3 pada port {port} ({baud} bps)...")
    fps_rows = []
    with serial.Serial(port, baud, timeout=1.5, write_timeout=3.0) as ser:
        ready_line = None
        for _ in range(10):
            ser.reset_input_buffer()
            ser.write(b"\n@BENCH_START\n")
            ser.flush()
            try:
                ready_line = read_line_until_prefix(ser, "@READY", timeout=1.5)
                break
            except TimeoutError:
                continue
        if not ready_line:
            raise TimeoutError("Timeout menunggu respons '@READY' dari ESP32-S3")
        print(f"[ESP32-S3] {ready_line}")

        kv = dict(re.findall(r"(\w+)=([^\s]+)", ready_line))
        model_tag = kv.get("MODEL", "UNKNOWN").upper()

        # Warm-up 3x agar instruksi cache (ICache) Xtensa LX7 hangat & konsisten
        for _ in range(3):
            send_raw_frame(ser, b"@RAW 1\n", X_raw[0].tobytes())
            read_line_until_prefix(ser, "@RES", timeout=5.0)

        # 1. Pengujian Bab 6.2: 10 Sampel Representatif x 10 Iterasi (Presisi Tinggi)
        print(f"[*] Mengukur Latensi Inferensi {model_tag} pada 10 sampel uji (masing-masing 10x iterasi)...")
        lat10_records = []
        for s_no, idx in enumerate(lat10_indices, start=1):
            send_raw_frame(ser, b"@RAW 10\n", X_raw[idx].tobytes())
            res_line = read_line_until_prefix(ser, "@RES", timeout=5.0)
            rkv = dict(re.findall(r"(\w+)=([^\s]+)", res_line))
            infer_us = float(rkv["INFER_US"])
            clahe_us = float(rkv["CLAHE_US"])
            lat10_records.append({
                "sample_no": s_no,
                "dataset_idx": int(idx),
                "filename": filenames[idx],
                "condition": conditions[idx],
                "ground_truth": int(y[idx]),
                "prob": float(rkv["PROB"]),
                "pred": int(rkv["PRED"]),
                "clahe_us": clahe_us,
                "infer_us": infer_us,
                "infer_ms": infer_us / 1000.0,
                "min_us": int(rkv["MIN_US"]),
                "max_us": int(rkv["MAX_US"]),
            })

        # 2. Pengujian Bab 6.3: Replay Seluruh 300 Citra dataset_uji di ESP32-S3
        total_n = len(X_raw)
        print(f"[*] Menjalankan On-Device Dataset Replay ({total_n} citra) pada model {model_tag}...")
        t_start = time.time()
        all_records = []
        for idx in range(total_n):
            send_raw_frame(ser, b"@RAW 1\n", X_raw[idx].tobytes())
            res_line = read_line_until_prefix(ser, "@RES", timeout=5.0)
            rkv = dict(re.findall(r"(\w+)=([^\s]+)", res_line))
            infer_us = float(rkv["INFER_US"])
            clahe_us = float(rkv["CLAHE_US"])
            all_records.append({
                "idx": idx,
                "filename": filenames[idx],
                "condition": conditions[idx],
                "ground_truth": int(y[idx]),
                "prob": float(rkv["PROB"]),
                "pred": int(rkv["PRED"]),
                "clahe_us": clahe_us,
                "infer_us": infer_us,
                "infer_ms": infer_us / 1000.0,
            })
            if (idx + 1) % 50 == 0 or (idx + 1) == total_n:
                print(f"    Progres: {idx + 1}/{total_n} citra selesai...")

        elapsed = time.time() - t_start
        ser.write(b"@BENCH_END\n")
        ser.flush()
        try:
            read_line_until_prefix(ser, "@END", timeout=2.0)
        except Exception:
            pass

        if capture_fps_after:
            pat = re.compile(
                r"CLAHE:\s*([\d\.]+)\s*ms\s*\|\s*Infer:\s*([\d\.]+)\s*ms\s*\|\s*Total:\s*([\d\.]+)\s*ms\s*\(([\d\.]+)\s*FPS\)"
            )
            print(f"[*] Merekam 10 sampel FPS kamera real-time ({model_tag})...")
            zero_cnt = 0
            t_fps0 = time.time()
            while len(fps_rows) < 10 and (time.time() - t_fps0) < 12.0:
                raw_l = ser.readline().decode("utf-8", errors="ignore").strip()
                m = pat.search(raw_l)
                if not m:
                    continue
                clahe_ms, infer_ms, total_ms, fps_val = [float(x) for x in m.groups()]
                if total_ms <= 0.01 or fps_val <= 0.01:
                    zero_cnt += 1
                    if zero_cnt >= 3:
                        print(f"[i] Kamera tidak aktif pada {model_tag}, lewati rekam FPS.")
                        break
                    continue
                # Abaikan sampel transisi pertama setelah keluar benchmarkMode agar EMA FPS stabil
                if len(fps_rows) == 0 and zero_cnt == 0:
                    zero_cnt = -1
                    continue
                fps_rows.append({
                    "sample_no": len(fps_rows) + 1,
                    "clahe_ms": clahe_ms,
                    "infer_ms": infer_ms,
                    "total_ms": total_ms,
                    "fps": fps_val,
                })
                print(
                    f"    [{model_tag} FPS {len(fps_rows)}/10] CLAHE={clahe_ms:.2f} ms | "
                    f"Infer={infer_ms:.2f} ms | Total={total_ms:.2f} ms | {fps_val:.1f} FPS"
                )

    if fps_rows:
        csv_p = os.path.join(OUT_DIR, f"tabel_fps_realtime_{model_tag.lower()}.csv")
        with open(csv_p, "w", newline="", encoding="utf-8") as f:
            w = csv.writer(f)
            w.writerow(["Sampel_Ke", "Waktu_ROI_CLAHE_ms", "Waktu_Inferensi_ms", "Waktu_Total_Frame_ms", "FPS"])
            for r in fps_rows:
                w.writerow([r["sample_no"], f"{r['clahe_ms']:.2f}", f"{r['infer_ms']:.2f}", f"{r['total_ms']:.2f}", f"{r['fps']:.1f}"])
        json_p = os.path.join(OUT_DIR, f"fps_realtime_{model_tag.lower()}.json")
        with open(json_p, "w", encoding="utf-8") as f:
            json.dump(fps_rows, f, indent=2)

    y_true = np.array([r["ground_truth"] for r in all_records], dtype=np.int32)
    y_pred = np.array([r["pred"] for r in all_records], dtype=np.int32)
    acc = float(accuracy_score(y_true, y_pred)) * 100.0
    mean_ms = float(np.mean([r["infer_ms"] for r in lat10_records]))
    print(f"[SELESAI {model_tag}] Durasi Replay: {elapsed:.2f}s | Akurasi Total: {acc:.2f}% | Rata-rata Latensi: {mean_ms:.3f} ms\n")

    payload = {
        "model": model_tag,
        "device_info": {k: int(v) if v.isdigit() else v for k, v in kv.items()},
        "lat10_records": lat10_records,
        "all_records": all_records,
    }
    out_json = os.path.join(OUT_DIR, f"replay_{model_tag.lower()}.json")
    with open(out_json, "w", encoding="utf-8") as f:
        json.dump(payload, f, indent=2)
    return payload


def compute_metrics_dict(y_true, y_pred):
    cm = confusion_matrix(y_true, y_pred, labels=[0, 1])
    tn, fp, fn, tp = [int(x) for x in cm.ravel()]
    return {
        "tn": tn,
        "fp": fp,
        "fn": fn,
        "tp": tp,
        "accuracy": float(accuracy_score(y_true, y_pred)) * 100.0,
        "precision": float(precision_score(y_true, y_pred, zero_division=0)) * 100.0,
        "recall": float(recall_score(y_true, y_pred, zero_division=0)) * 100.0,
        "f1": float(f1_score(y_true, y_pred, zero_division=0)) * 100.0,
    }


def generate_bab6_outputs(build_stats=None):
    fp32_path = os.path.join(OUT_DIR, "replay_fp32.json")
    int8_path = os.path.join(OUT_DIR, "replay_int8.json")
    if not (os.path.exists(fp32_path) and os.path.exists(int8_path)):
        print("[i] Menunggu kedua file hasil (replay_fp32.json & replay_int8.json) tersedia untuk membuat laporan perbandingan penuh.")
        return

    with open(fp32_path, encoding="utf-8") as f:
        fp32 = json.load(f)
    with open(int8_path, encoding="utf-8") as f:
        int8 = json.load(f)

    # 1. Simpan CSV Tabel 6.2 (10 Sampel Latensi Inferensi)
    csv_lat_path = os.path.join(OUT_DIR, "tabel_6_2_latensi_10_sampel.csv")
    lat32 = fp32["lat10_records"]
    lat8 = int8["lat10_records"]
    with open(csv_lat_path, "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["Sampel_Ke", "Kondisi", "Kelas_Aktual", "Nama_File", "Latensi_FP32_ms", "Latensi_INT8_ms", "Selisih_ms"])
        for r32, r8 in zip(lat32, lat8):
            lbl_str = "Open (0)" if r32["ground_truth"] == 0 else "Closed (1)"
            diff_ms = r32["infer_ms"] - r8["infer_ms"]
            w.writerow([
                r32["sample_no"],
                r32["condition"],
                lbl_str,
                r32["filename"],
                f"{r32['infer_ms']:.3f}",
                f"{r8['infer_ms']:.3f}",
                f"{diff_ms:.3f}",
            ])

    # 2. Simpan CSV Detail 300 Citra Uji (Bab 6.3)
    csv_acc_path = os.path.join(OUT_DIR, "detail_300_citra_replay.csv")
    with open(csv_acc_path, "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow([
            "No", "Kondisi", "Nama_File", "Ground_Truth",
            "Prob_FP32", "Pred_FP32", "Infer_FP32_ms",
            "Prob_INT8", "Pred_INT8", "Infer_INT8_ms",
        ])
        for i, (r32, r8) in enumerate(zip(fp32["all_records"], int8["all_records"]), start=1):
            w.writerow([
                i, r32["condition"], r32["filename"], r32["ground_truth"],
                f"{r32['prob']:.4f}", r32["pred"], f"{r32['infer_ms']:.3f}",
                f"{r8['prob']:.4f}", r8["pred"], f"{r8['infer_ms']:.3f}",
            ])

    # 3. Hitung Statistik Latensi & Akurasi
    ms32 = np.array([r["infer_ms"] for r in lat32], dtype=np.float64)
    ms8 = np.array([r["infer_ms"] for r in lat8], dtype=np.float64)
    speedup = float(np.mean(ms32) / np.mean(ms8))
    lat_red_pct = float((np.mean(ms32) - np.mean(ms8)) / np.mean(ms32) * 100.0)

    y_true = np.array([r["ground_truth"] for r in fp32["all_records"]], dtype=np.int32)
    y_p32 = np.array([r["pred"] for r in fp32["all_records"]], dtype=np.int32)
    y_p8 = np.array([r["pred"] for r in int8["all_records"]], dtype=np.int32)
    conds = [r["condition"] for r in fp32["all_records"]]

    m32 = compute_metrics_dict(y_true, y_p32)
    m8 = compute_metrics_dict(y_true, y_p8)

    # 4. Plot Gambar 6.2: Perbandingan Latensi Inferensi 10 Sampel
    fig, ax = plt.subplots(figsize=(8.0, 4.2), dpi=220)
    x = np.arange(1, len(ms32) + 1)
    width = 0.36
    ax.bar(x - width / 2, ms32, width, label=f"FP32 (Rata-rata: {np.mean(ms32):.2f} ms)", color="#ef4444")
    ax.bar(x + width / 2, ms8, width, label=f"INT8 (Rata-rata: {np.mean(ms8):.2f} ms)", color="#10b981")
    ax.set_xlabel("Sampel Citra Uji ke-")
    ax.set_ylabel("Latensi Inferensi per Frame (ms)")
    ax.set_title(f"Perbandingan Latensi Inferensi FP32 vs INT8 pada ESP32-S3 (Speedup {speedup:.2f}x)")
    ax.set_xticks(x)
    ax.grid(axis="y", linestyle="--", alpha=0.35)
    ax.legend()
    plt.tight_layout()
    lat_img = os.path.join(OUT_DIR, "gambar_6_2_latensi_fp32_vs_int8.png")
    plt.savefig(lat_img, dpi=220)
    plt.close()

    # 5. Plot Gambar 6.3: Confusion Matrix Berdampingan FP32 vs INT8
    fig, axes = plt.subplots(1, 2, figsize=(9.5, 4.2), dpi=220)
    cm32 = np.array([[m32["tn"], m32["fp"]], [m32["fn"], m32["tp"]]])
    cm8 = np.array([[m8["tn"], m8["fp"]], [m8["fn"], m8["tp"]]])

    ConfusionMatrixDisplay(cm32, display_labels=["Open (0)", "Closed (1)"]).plot(
        ax=axes[0], cmap="Blues", values_format="d", colorbar=False
    )
    axes[0].set_title(f"(a) Model FP32 (Akurasi = {m32['accuracy']:.2f}%)")

    ConfusionMatrixDisplay(cm8, display_labels=["Open (0)", "Closed (1)"]).plot(
        ax=axes[1], cmap="Greens", values_format="d", colorbar=False
    )
    axes[1].set_title(f"(b) Model INT8 (Akurasi = {m8['accuracy']:.2f}%)")

    plt.tight_layout()
    cm_img = os.path.join(OUT_DIR, "gambar_6_3_confusion_matrix_fp32_vs_int8.png")
    plt.savefig(cm_img, dpi=220)
    plt.close()

    # 6. Tulis Ringkasan Tabel Markdown Siap Salin ke Bab 6
    md_path = os.path.join(OUT_DIR, "ringkasan_tabel_bab6.md")
    with open(md_path, "w", encoding="utf-8") as f:
        f.write("# Ringkasan Hasil Pengujian On-Device ESP32-S3 (Siap Salin ke Bab 6)\n\n")

        if build_stats and ("detector_fp32" in build_stats and "detector" in build_stats):
            b32 = build_stats["detector_fp32"]
            b8 = build_stats["detector"]
            f.write("## 6.1 Alokasi Memori (Flash dan SRAM)\n\n")
            f.write("| Parameter Memori | Model FP32 | Model INT8 | Selisih | Reduksi (%) |\n")
            f.write("| :--- | :-: | :-: | :-: | :-: |\n")
            f.write(f"| Ukuran File Model `.tflite` (bytes) | 53.084 | 19.864 | 33.220 | {(53084-19864)/53084*100:.2f}% |\n")
            f.write(f"| Total Flash Firmware (bytes) | {b32.get('flash_used','-')} | {b8.get('flash_used','-')} | {b32.get('flash_used',0)-b8.get('flash_used',0)} | {(b32.get('flash_used',1)-b8.get('flash_used',1))/max(1,b32.get('flash_used',1))*100:.2f}% |\n")
            f.write(f"| Total SRAM Statis Firmware (bytes) | {b32.get('ram_used','-')} | {b8.get('ram_used','-')} | {b32.get('ram_used',0)-b8.get('ram_used',0)} | {(b32.get('ram_used',1)-b8.get('ram_used',1))/max(1,b32.get('ram_used',1))*100:.2f}% |\n")
            act32 = fp32["device_info"].get("ACTIVATION_BYTES", 36224)
            act8 = int8["device_info"].get("ACTIVATION_BYTES", 30080)
            f.write(f"| Tensor Arena TFLite Micro Terpakai (bytes) | {act32} | {act8} | {act32 - act8} | {(act32-act8)/act32*100:.2f}% |\n")
            f.write(f"| Free Internal Heap Runtime (bytes) | {fp32['device_info'].get('FREE_HEAP','-')} | {int8['device_info'].get('FREE_HEAP','-')} | — | — |\n\n")

        f.write("## 6.2 Latensi Inferensi Per Frame (10 Sampel Uji x 10 Iterasi)\n\n")
        f.write("| Sampel ke- | Kondisi | Kelas Aktual | Latensi FP32 (ms) | Latensi INT8 (ms) | Selisih (ms) |\n")
        f.write("| :-: | :-: | :-: | :-: | :-: | :-: |\n")
        for r32, r8 in zip(lat32, lat8):
            lbl_s = "Open" if r32["ground_truth"] == 0 else "Closed"
            f.write(
                f"| {r32['sample_no']} | {r32['condition']} | {lbl_s} | "
                f"{r32['infer_ms']:.2f} | {r8['infer_ms']:.2f} | {r32['infer_ms']-r8['infer_ms']:.2f} |\n"
            )
        f.write(
            f"\n- **Rata-rata FP32:** {np.mean(ms32):.2f} ms (Min: {np.min(ms32):.2f} ms, Maks: {np.max(ms32):.2f} ms, Std: {np.std(ms32):.2f} ms)\n"
            f"- **Rata-rata INT8:** {np.mean(ms8):.2f} ms (Min: {np.min(ms8):.2f} ms, Maks: {np.max(ms8):.2f} ms, Std: {np.std(ms8):.2f} ms)\n"
            f"- **Reduksi Latensi:** {lat_red_pct:.2f}% | **Speedup:** {speedup:.2f}x lebih cepat\n\n"
        )

        f.write("## 6.3 Akurasi Klasifikasi Status Mata (300 Citra On-Device Dataset Replay)\n\n")
        f.write("| Metrik Evaluasi | Model FP32 | Model INT8 | Selisih (Δ) |\n")
        f.write("| :--- | :-: | :-: | :-: |\n")
        f.write(f"| True Positive (TP - Closed benar) | {m32['tp']} | {m8['tp']} | {m32['tp']-m8['tp']} |\n")
        f.write(f"| True Negative (TN - Open benar) | {m32['tn']} | {m8['tn']} | {m32['tn']-m8['tn']} |\n")
        f.write(f"| False Positive (FP) | {m32['fp']} | {m8['fp']} | {m32['fp']-m8['fp']} |\n")
        f.write(f"| False Negative (FN) | {m32['fn']} | {m8['fn']} | {m32['fn']-m8['fn']} |\n")
        f.write(f"| **Akurasi (%)** | **{m32['accuracy']:.2f}%** | **{m8['accuracy']:.2f}%** | **{m32['accuracy']-m8['accuracy']:.2f}%** |\n")
        f.write(f"| **Presisi (%)** | {m32['precision']:.2f}% | {m8['precision']:.2f}% | {m32['precision']-m8['precision']:.2f}% |\n")
        f.write(f"| **Recall (%)** | {m32['recall']:.2f}% | {m8['recall']:.2f}% | {m32['recall']-m8['recall']:.2f}% |\n")
        f.write(f"| **F1-Score (%)** | {m32['f1']:.2f}% | {m8['f1']:.2f}% | {m32['f1']-m8['f1']:.2f}% |\n\n")

        f.write("### Rincian per Kondisi Pencahayaan (Tabel 6.5)\n\n")
        f.write("| Kondisi | Sampel (Open/Closed) | Benar FP32 | Akurasi FP32 (%) | Benar INT8 | Akurasi INT8 (%) | Selisih (Δ) |\n")
        f.write("| :--- | :-: | :-: | :-: | :-: | :-: | :-: |\n")
        for cname in ["Pagi", "Siang-Sore", "Malam"]:
            idxs = [i for i, c in enumerate(conds) if c == cname]
            if not idxs:
                continue
            yt_c = y_true[idxs]
            yp32_c = y_p32[idxs]
            yp8_c = y_p8[idxs]
            n_open = int(np.sum(yt_c == 0))
            n_closed = int(np.sum(yt_c == 1))
            ok32 = int(np.sum(yt_c == yp32_c))
            ok8 = int(np.sum(yt_c == yp8_c))
            a32 = ok32 / len(idxs) * 100.0
            a8 = ok8 / len(idxs) * 100.0
            f.write(
                f"| {cname} | {n_open} / {n_closed} | {ok32}/{len(idxs)} | {a32:.2f}% | "
                f"{ok8}/{len(idxs)} | {a8:.2f}% | {a32 - a8:.2f}% |\n"
            )

        fps32_json = os.path.join(OUT_DIR, "fps_realtime_fp32.json")
        fps8_json = os.path.join(OUT_DIR, "fps_realtime_int8.json")
        if os.path.exists(fps32_json) and os.path.exists(fps8_json):
            with open(fps32_json, encoding="utf-8") as jf32:
                f32_rows = json.load(jf32)
            with open(fps8_json, encoding="utf-8") as jf8:
                f8_rows = json.load(jf8)

            f.write("\n## 6.4 Laju Pemrosesan Frame Per Detik (FPS) Real-Time (Kamera OV7670 Aktif)\n\n")
            f.write("### Tabel 6.6 Rincian Waktu Pipeline Per Frame dan FPS Real-Time (Model INT8)\n\n")
            f.write("| Sampel ke- | Waktu ROI + CLAHE (ms) | Waktu Inferensi INT8 (ms) | Waktu Total Siklus Frame (ms) | Laju Pemrosesan (FPS) |\n")
            f.write("| :-: | :-: | :-: | :-: | :-: |\n")
            for r in f8_rows:
                f.write(f"| {r['sample_no']} | {r['clahe_ms']:.2f} | {r['infer_ms']:.2f} | {r['total_ms']:.2f} | {r['fps']:.1f} |\n")

            c8_mean = float(np.mean([r["clahe_ms"] for r in f8_rows]))
            i8_mean = float(np.mean([r["infer_ms"] for r in f8_rows]))
            t8_mean = float(np.mean([r["total_ms"] for r in f8_rows]))
            fps8_arr = np.array([r["fps"] for r in f8_rows], dtype=np.float64)
            t32_mean = float(np.mean([r["total_ms"] for r in f32_rows]))
            fps32_arr = np.array([r["fps"] for r in f32_rows], dtype=np.float64)

            f.write(f"| **Rata-Rata** | **{c8_mean:.2f}** | **{i8_mean:.2f}** | **{t8_mean:.2f}** | **{np.mean(fps8_arr):.2f}** |\n\n")

            f.write("### Tabel 6.7 Ringkasan Perbandingan Waktu Siklus Total dan FPS Real-Time (FP32 vs INT8)\n\n")
            f.write("| Konfigurasi Sistem | Rata-Rata Waktu Total / Frame (ms) | FPS Minimum | FPS Maksimum | Rata-Rata FPS |\n")
            f.write("| :--- | :-: | :-: | :-: | :-: |\n")
            f.write(f"| Sistem dengan Model FP32 | {t32_mean:.2f} | {np.min(fps32_arr):.1f} | {np.max(fps32_arr):.1f} | {np.mean(fps32_arr):.2f} |\n")
            f.write(f"| Sistem dengan Model INT8 | {t8_mean:.2f} | {np.min(fps8_arr):.1f} | {np.max(fps8_arr):.1f} | {np.mean(fps8_arr):.2f} |\n")

            fig_fps, ax_fps = plt.subplots(figsize=(8.0, 4.0), dpi=220)
            xs = np.arange(1, len(fps8_arr) + 1)
            ax_fps.plot(xs, fps8_arr, marker="o", linewidth=2.2, color="#10b981", label=f"Sistem INT8 (Rata-rata: {np.mean(fps8_arr):.2f} FPS)")
            ax_fps.plot(xs, fps32_arr, marker="s", linewidth=2.2, color="#ef4444", label=f"Sistem FP32 (Rata-rata: {np.mean(fps32_arr):.2f} FPS)")
            ax_fps.set_xlabel("Sampel Pengamatan ke-")
            ax_fps.set_ylabel("Throughput (Frames Per Second / FPS)")
            ax_fps.set_title("Perbandingan Laju Pemrosesan FPS Real-Time Sistem pada ESP32-S3")
            ax_fps.set_xticks(xs)
            ax_fps.grid(True, linestyle="--", alpha=0.35)
            ax_fps.legend()
            plt.tight_layout()
            fps_img = os.path.join(OUT_DIR, "gambar_6_4_fps_realtime_fp32_vs_int8.png")
            plt.savefig(fps_img, dpi=220)
            plt.close()

    print(f"[OK] Grafik & tabel Bab 6 berhasil disimpan di folder: {OUT_DIR}")
    print(f"     - {md_path}")
    print(f"     - {lat_img}")
    print(f"     - {cm_img}")


def try_capture_live_fps_quick(port, model_tag, n_samples=10, baud=115200):
    pat = re.compile(
        r"CLAHE:\s*([\d\.]+)\s*ms\s*\|\s*Infer:\s*([\d\.]+)\s*ms\s*\|\s*Total:\s*([\d\.]+)\s*ms\s*\(([\d\.]+)\s*FPS\)"
    )
    rows = []
    zero_count = 0
    t0 = time.time()
    print(f"[*] Mengecek telemetri FPS kamera real-time ({model_tag})...")
    with serial.Serial(port, baud, timeout=1.0) as ser:
        while len(rows) < n_samples and (time.time() - t0) < 10.0:
            line = ser.readline().decode("utf-8", errors="ignore").strip()
            m = pat.search(line)
            if not m:
                continue
            clahe_ms, infer_ms, total_ms, fps_val = [float(x) for x in m.groups()]
            if total_ms <= 0.01 or fps_val <= 0.01:
                zero_count += 1
                if zero_count >= 3:
                    print(f"[i] Kamera OV7670 tidak aktif saat ini pada {model_tag} (mode board saja), lewati rekam FPS live.")
                    return None
                continue
            rows.append({
                "sample_no": len(rows) + 1,
                "clahe_ms": clahe_ms,
                "infer_ms": infer_ms,
                "total_ms": total_ms,
                "fps": fps_val,
            })
            print(f"    [{model_tag} FPS {len(rows)}/{n_samples}] CLAHE={clahe_ms:.2f} ms | Infer={infer_ms:.2f} ms | Total={total_ms:.2f} ms | {fps_val:.1f} FPS")

    if rows:
        csv_p = os.path.join(OUT_DIR, f"tabel_fps_realtime_{model_tag.lower()}.csv")
        with open(csv_p, "w", newline="", encoding="utf-8") as f:
            w = csv.writer(f)
            w.writerow(["Sampel_Ke", "Waktu_ROI_CLAHE_ms", "Waktu_Inferensi_ms", "Waktu_Total_Frame_ms", "FPS"])
            for r in rows:
                w.writerow([r["sample_no"], f"{r['clahe_ms']:.2f}", f"{r['infer_ms']:.2f}", f"{r['total_ms']:.2f}", f"{r['fps']:.1f}"])
        json_p = os.path.join(OUT_DIR, f"fps_realtime_{model_tag.lower()}.json")
        with open(json_p, "w", encoding="utf-8") as f:
            json.dump(rows, f, indent=2)
        print(f"[OK] 10 sampel FPS real-time ({model_tag}) disimpan ke {csv_p}\n")
    return rows


def capture_realtime_fps(port, n_samples=10, baud=115200):
    os.makedirs(OUT_DIR, exist_ok=True)
    csv_fps = os.path.join(OUT_DIR, "tabel_6_6_fps_realtime.csv")
    pat = re.compile(
        r"CLAHE:\s*([\d\.]+)\s*ms\s*\|\s*Infer:\s*([\d\.]+)\s*ms\s*\|\s*Total:\s*([\d\.]+)\s*ms\s*\(([\d\.]+)\s*FPS\)"
    )
    rows = []
    print(f"[*] Merekam {n_samples} sampel FPS real-time dari {port}...")
    with serial.Serial(port, baud, timeout=2.0) as ser:
        while len(rows) < n_samples:
            line = ser.readline().decode("utf-8", errors="ignore").strip()
            m = pat.search(line)
            if m:
                clahe_ms, infer_ms, total_ms, fps_val = [float(x) for x in m.groups()]
                rows.append((len(rows) + 1, clahe_ms, infer_ms, total_ms, fps_val))
                print(f"  [{len(rows)}/{n_samples}] CLAHE={clahe_ms:.2f} ms | Infer={infer_ms:.2f} ms | Total={total_ms:.2f} ms | FPS={fps_val:.1f}")

    with open(csv_fps, "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["Sampel_Ke", "Waktu_ROI_CLAHE_ms", "Waktu_Inferensi_ms", "Waktu_Total_Frame_ms", "FPS"])
        for r in rows:
            w.writerow([r[0], f"{r[1]:.2f}", f"{r[2]:.2f}", f"{r[3]:.2f}", f"{r[4]:.1f}"])
    print(f"[OK] Data FPS real-time tersimpan di: {csv_fps}")


def main():
    parser = argparse.ArgumentParser(description="On-Device Dataset Replay & Generator Bab 6 ESP32-S3")
    parser.add_argument("--port", type=str, default=None, help="Port serial ESP32-S3 (misal COM11)")
    parser.add_argument("--auto", action="store_true", help="Otomatis build+upload FP32 -> uji -> build+upload INT8 -> uji -> buat laporan")
    parser.add_argument("--prepare-only", action="store_true", help="Hanya prapengolahan dataset_uji ke cache 64x32")
    parser.add_argument("--force-prepare", action="store_true", help="Paksa ulang prapengolahan dataset_uji")
    parser.add_argument("--capture-fps", type=int, default=0, help="Rekam N sampel FPS real-time (misal --capture-fps 10)")
    args = parser.parse_args()

    X_raw, X_clahe, y, conditions, filenames = prepare_dataset_uji(force=args.force_prepare)
    lat10_indices = select_10_representative_indices(y, conditions)

    if args.prepare_only:
        print("[*] Sampel 10 citra representatif untuk Bab 6.2:")
        for k, idx in enumerate(lat10_indices, start=1):
            lbl = "Open" if y[idx] == 0 else "Closed"
            print(f"    {k:2d}. [{conditions[idx]:10s} | {lbl:6s}] {filenames[idx]}")
        return

    port = detect_serial_port(args.port)
    if not port:
        print("[!] ESP32-S3 belum terdeteksi di port USB/COM.")
        print("    Colokkan ESP32-S3 lalu jalankan ulang perintah:")
        print("    python benchmark_on_device_replay.py --auto")
        return

    if args.capture_fps > 0:
        capture_realtime_fps(port, n_samples=args.capture_fps)
        return

    build_stats = {}
    build_stats_file = os.path.join(OUT_DIR, "build_memory_stats.json")
    if os.path.exists(build_stats_file):
        with open(build_stats_file, encoding="utf-8") as f:
            build_stats = json.load(f)

    if args.auto:
        # 1. Flash & Uji FP32
        build_stats["detector_fp32"] = build_or_upload_env("detector_fp32", upload=True, port=port)
        time.sleep(2.0)
        port = detect_serial_port(args.port) or port
        run_serial_replay(port, X_raw, y, conditions, filenames, lat10_indices)

        # 2. Flash & Uji INT8 (sekaligus meninggalkan firmware utama INT8 terpasang di ESP32-S3)
        build_stats["detector"] = build_or_upload_env("detector", upload=True, port=port)
        time.sleep(2.0)
        port = detect_serial_port(args.port) or port
        run_serial_replay(port, X_raw, y, conditions, filenames, lat10_indices)

        with open(build_stats_file, "w", encoding="utf-8") as f:
            json.dump(build_stats, f, indent=2)
    else:
        run_serial_replay(port, X_raw, y, conditions, filenames, lat10_indices)

    generate_bab6_outputs(build_stats=build_stats)


if __name__ == "__main__":
    main()
