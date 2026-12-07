"""
Script Sinkronisasi / Download Otomatis Dataset dari ESP32-S3 ke Laptop via Wi-Fi.
Tidak memerlukan card reader atau converter MicroSD fisik!

Cara Penggunaan:
1. Hubungkan laptop ke Wi-Fi 'ESP32S3-Dataset-Cam' (Password: 12345678).
2. Jalankan script ini di terminal:
   python sync_dataset.py
"""

import os
import urllib.request
import json
import time

import sys

# Default IP (Bisa diisi IP router misal http://192.168.1.xxx atau hotspot http://192.168.4.1)
DEFAULT_IP = "http://192.168.4.1"
if len(sys.argv) > 1:
    arg_ip = sys.argv[1].strip()
    if not arg_ip.startswith("http://"):
        arg_ip = f"http://{arg_ip}"
    ESP32_IP = arg_ip
else:
    ESP32_IP = DEFAULT_IP

OUTPUT_DIR = "./dataset"

def download_class_data(label):
    url_list = f"{ESP32_IP}/list?label={label}"
    save_folder = os.path.join(OUTPUT_DIR, label)
    os.makedirs(save_folder, exist_ok=True)

    print(f"\n[+] Memeriksa data kelas '{label}'...")
    try:
        req = urllib.request.Request(url_list, headers={'User-Agent': 'Mozilla/5.0'})
        with urllib.request.urlopen(req, timeout=5) as response:
            data = response.read().decode('utf-8')
            files = json.loads(data)
    except Exception as e:
        print(f"[-] Gagal mengambil daftar file untuk '{label}': {e}")
        return

    if not files:
        print(f"[*] Belum ada foto di kelas '{label}'.")
        return

    print(f"[*] Ditemukan {len(files)} foto di kelas '{label}'. Memulai unduhan...")
    downloaded = 0
    skipped = 0

    for idx, fn in enumerate(files, 1):
        target_path = os.path.join(save_folder, fn)
        if os.path.exists(target_path):
            skipped += 1
            continue

        file_url = f"{ESP32_IP}/view?file=/dataset/{label}/{fn}"
        try:
            urllib.request.urlretrieve(file_url, target_path)
            downloaded += 1
            print(f"  [{idx}/{len(files)}] Terunduh: {fn}")
        except Exception as e:
            print(f"  [{idx}/{len(files)}] Gagal mengunduh {fn}: {e}")

    print(f"[✓] Selesai '{label}': {downloaded} foto baru diunduh, {skipped} sudah ada sebelumnya.")

def main():
    print("=" * 55)
    print("  ESP32-S3 WIRELESS DATASET SYNCHRONIZER")
    print("  Download dataset MicroSD langsung ke Laptop")
    print("=" * 55)

    print(f"Menghubungi ESP32-S3 di {ESP32_IP}...")
    try:
        with urllib.request.urlopen(f"{ESP32_IP}/status", timeout=4) as resp:
            status = json.loads(resp.read().decode('utf-8'))
            print(f"[✓] Terhubung ke ESP32!")
            print(f"    Total Alert: {status.get('alert_count', 0)}")
            print(f"    Total Drowsy: {status.get('drowsy_count', 0)}")
            print(f"    Free Space SD: {status.get('sd_free_mb', 0)} MB")
    except Exception as e:
        print(f"[-] Tidak dapat terhubung ke ESP32 ({e}).")
        print("    Pastikan laptop sudah terhubung ke Wi-Fi 'ESP32S3-Dataset-Cam'.")
        return

    download_class_data("alert")
    download_class_data("drowsy")

    print("\n" + "=" * 55)
    print(f"Semua dataset tersimpan di folder: {os.path.abspath(OUTPUT_DIR)}")
    print("=" * 55)

if __name__ == "__main__":
    main()
