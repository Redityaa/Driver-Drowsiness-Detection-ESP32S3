# Sistem Deteksi Kelelahan Pengemudi Real-Time Berbasis Active Near-Infrared Edge Vision Menggunakan Mikrokontroler ESP32-S3

> **Real-Time Driver Drowsiness Detection System Under Varying Lighting Conditions Based on Active Near-Infrared Edge Vision Using ESP32-S3 Microcontroller**

Repositori ini memuat kode sumber lengkap (*firmware* perangkat tertanam C++/Arduino PlatformIO, skrip pelatihan & kuantisasi model *Tiny-CNN* Python/TensorFlow, berkas model `.tflite`, serta instrumen pengujian perangkat keras) untuk penelitian skripsi pada Program Studi Teknik Komputer, Fakultas Ilmu Komputer, Universitas Brawijaya.

---

## Informasi Penelitian

| Atribut | Keterangan |
| :--- | :--- |
| **Penulis** | Reditya Imanuel Yuwono |
| **NIM** | 235150301111007 |
| **Program Studi** | S1 Teknik Komputer, Departemen Teknik Informatika |
| **Fakultas / Universitas** | Fakultas Ilmu Komputer (FILKOM), Universitas Brawijaya |
| **Dosen Pembimbing** | Agung Setia Budi, S.T., M.T., M.Eng., Ph.D. |
| **Tahun** | 2026 |

---

## Arsitektur & Alur Kerja Sistem

Sistem beroperasi secara mandiri (*standalone on-device*) pada mikrokontroler **ESP32-S3 N16R8** (Dual-Core Xtensa LX7 240 MHz, 16 MB Flash, 8 MB OPI PSRAM) melalui tahapan *pipeline* berikut:

1. **Akuisisi Citra & Iluminasi Adaptif *Active Near-Infrared* (850 nm):**
   - Modul kamera **OV7670** (tanpa *IR-cut filter*) mengakuisisi citra *grayscale* 8-bit beresolusi QVGA (`320 × 240` piksel).
   - Sensor **LDR** membaca intensitas cahaya kabin; ketika kondisi gelap terdeteksi (`ADC > 1800` / `< 5 lux`), mikrokontroler mengaktifkan sinyal PWM ke modul *driver* MOSFET **LR7843** untuk menyalakan emitor LED Inframerah **OSRAM SFH 4715AS (850 nm)** secara otomatis tanpa menyilaukan mata pengemudi.
2. **Pelacakan & Pemotongan *Region of Interest* (ROI) Mata:**
   - Memotong area kedua mata menjadi matriks ROI berdimensi **`64 × 32` piksel** (`2.048 bytes`).
3. **Prapengolahan Kontras Lokal *On-Device* (CLAHE):**
   - Menerapkan algoritma *Contrast Limited Adaptive Histogram Equalization* (**CLAHE**) dengan ukuran *tile grid* **`4 × 4`** dan *clip limit* **`2.0`** langsung pada SRAM mikrokontroler (~`2,59 ms`) guna meredam *thermal noise* dan mempertegas kontras lipatan kelopak mata lintas variasi pencahayaan.
4. **Inferensi *TinyML* Terkuantisasi Penuh INT8 (TFLite Micro + ESP-NN):**
   - Mengeksekusi model **Tiny-CNN** (`11.793` parameter) yang telah dikompresi dengan teknik *Post-Training Full Integer Quantization* (**PTQ INT8**) di atas *runtime* **TensorFlow Lite for Microcontrollers (`ESP_TF`)** dengan akselerasi instruksi vektor SIMD 128-bit **Espressif `ESP-NN`** untuk mengklasifikasikan status mata terbuka (*Open*) atau tertutup (*Closed*).
5. **Filter Temporal *Finite State Machine* (FSM ≥ 1,5 Detik) & Intervensi Fisik:**
   - Membedakan kedipan biologis normal (`0,1–0,4` detik -> `STATE_BLINKING`) dari indikasi *microsleep* (`≥ 1.500 ms` -> `STATE_MICROSLEEP`).
   - Menampilkan telemetri *real-time* pada layar **OLED 0,96 inci SSD1306 (`128 × 64`)** dan mengaktifkan peringatan suara kontinu melalui **Active Buzzer** saat *microsleep* tervalidasi.

---

## Ringkasan Hasil Pengujian Perangkat Keras (ESP32-S3 N16R8)

| Parameter Evaluasi | Model Baseline (FP32) | Model Terkuantisasi (INT8 + ESP-NN) | Efisiensi / Peningkatan |
| :--- | :---: | :---: | :---: |
| **Ukuran Berkas Model (`.tflite`)** | 53.084 B (51,84 KB) | **19.864 B (19,40 KB)** | **-62,58%** |
| **Pemakaian Aktual *Tensor Arena* SRAM** | 84.024 B (82,05 KB) | **24.044 B (23,48 KB)** | **-71,38% (3,49× lebih hemat)** |
| **Total Alokasi SRAM Statis Firmware** | 158.208 B (48,28%) | **98.816 B (30,16%)** | **-37,54%** |
| **Sisa *Free Internal Heap* saat *Runtime*** | 28.752 B (28,08 KB) | **88.144 B (86,08 KB)** | **3,07× lebih lapang** |
| **Latensi Inferensi Murni per *Frame*** | 594,95 ± 0,01 ms | **17,77 ± 0,02 ms** | **-97,01% (*Speedup* 33,49×)** |
| **Akurasi Klasifikasi (300 Citra Uji Baru)** | 95,67% | **95,67%** | **ΔAkurasi = 0,00%** |
| **Akurasi per Kondisi (Pagi / Siang–Sore / Malam)** | 95,00% / 98,00% / 94,00% | **94,00% / 98,00% / 95,00%** | **Konsisten ≥ 94,00%** |
| **Kecepatan Siklus *Real-Time* Terintegrasi** | 1,50 FPS (648,25 ms) | **11,10 FPS (65,70 ms)** | **7,40× lebih cepat** |
| **Validasi FSM (`≥ 1,5 s`, 20 Percobaan)** | — | **Akurasi 100,00% (FAR 0,00%)** | **Rata-rata *trigger* 1.584,30 ms** |

---

## Struktur Direktori Repositori

```text
.
├── platformio.ini                         # Konfigurasi build PlatformIO (env:detector INT8, env:detector_fp32, env:collector)
├── include/
│   ├── camera_pins.h                      # Pemetaan pin kamera paralel DVP pada ESP32-S3
│   ├── model_drowsiness_int8.h            # Array C FlatBuffer model Tiny-CNN terkuantisasi INT8 (19.864 bytes)
│   ├── model_drowsiness_fp32.h            # Array C FlatBuffer model Tiny-CNN baseline FP32 (53.084 bytes)
│   ├── tinycnn_inference_engine.h         # Engine prapengolahan CLAHE 4x4, pelacak ROI mata, & TFLite Micro INT8 (ESP-NN)
│   ├── tinycnn_inference_engine_fp32.h    # Engine TFLite Micro FP32 untuk perbandingan kinerja apple-to-apple
│   └── sample_test_input.h                # Sampel matriks uji verifikasi inferensi perangkat keras
├── src/
│   ├── main.cpp                           # Firmware utama deteksi kelelahan real-time (Tiny-CNN INT8 + CLAHE + FSM + OLED)
│   ├── main_fp32.cpp                      # Firmware pembanding model baseline FP32 pada ESP32-S3
│   ├── collector.cpp                      # Firmware akuisisi dataset citra wajah ke kartu MicroSD & Web Dashboard
│   ├── gallery_server.cpp                 # Antarmuka pratinjau galeri dataset MicroSD melalui Wi-Fi
│   ├── stream_server.cpp                  # Utilitas pengujian streaming kamera
│   ├── camera_test.cpp                    # Utilitas diagnostik antarmuka sensor kamera OV7670
│   └── ir_test.cpp                        # Utilitas diagnostik pembacaan ADC LDR & modulasi PWM LED IR 850 nm
├── models/
│   ├── model_drowsiness_fp32.keras        # Model terlatih Keras FP32 sebelum konversi
│   ├── model_drowsiness_fp32.tflite       # Model TFLite FP32 (51,84 KB)
│   ├── model_drowsiness_int8.tflite       # Model TFLite Full Integer Quantization INT8 (19,40 KB)
│   └── yunet.onnx                         # Detektor landmark wajah/mata bantu untuk ekstraksi dataset di PC
└── scripts/
    ├── preprocess_dataset.py              # Ekstraksi ROI mata 64x32 & prapengolahan CLAHE dataset latih/uji
    ├── train_tiny_cnn.py                  # Pelatihan arsitektur Tiny-CNN, kuantisasi PTQ INT8, & ekspor header C (.h)
    ├── benchmark_on_device_replay.py      # Instrumen pengujian latensi & On-Device Dataset Replay 300 citra via USB Serial
    ├── record_fsm_bab6_5.py               # Instrumen perekaman log pengujian waktu pemicuan FSM & active buzzer
    ├── sync_dataset.py                    # Pengunduh otomatis dataset citra dari MicroSD ESP32-S3 ke PC
    └── test_laptop_webcam.py              # Simulator pengujian model TFLite INT8/FP32 & FSM di PC
```

---

## Pemetaan Pin Perangkat Keras (ESP32-S3 N16R8)

| Komponen / Sinyal | Pin GPIO ESP32-S3 | Fungsi |
| :--- | :---: | :--- |
| **Kamera OV7670 `XCLK` / `PCLK`** | `GPIO 15` / `GPIO 13` | Detak jam master kamera (8 MHz) & detak piksel |
| **Kamera OV7670 `SIOD` / `SIOC`** | `GPIO 4` / `GPIO 5` | Antarmuka konfigurasi SCCB (`SDA` / `SCL`) |
| **Kamera OV7670 `VSYNC` / `HREF`** | `GPIO 6` / `GPIO 7` | Sinkronisasi bingkai vertikal & baris horizontal |
| **Kamera OV7670 `D0–D7` (`Y2–Y9`)** | `GPIO 16, 17, 11, 9, 8, 10, 12, 18` | Bus data paralel citra 8-bit |
| **Sensor Cahaya LDR (`AO`)** | `GPIO 1` (`ADC1_CH0`) | Pembacaan analog intensitas cahaya kabin |
| **Driver MOSFET LR7843 (`PWM`)** | `GPIO 48` | Kendali PWM emitor LED IR OSRAM SFH 4715AS (850 nm) |
| **Layar OLED 0,96" SSD1306 (`SDA` / `SCL`)** | `GPIO 47` / `GPIO 42` | Komunikasi I2C tampilan telemetri sistem |
| **Rangkaian Active Buzzer** | `GPIO 41` | Pemicu basis transistor NPN BC547 untuk alarm suara |

---

## Cara Kompilasi & Penggunaan

### 1. Pelatihan Model & Kuantisasi PTQ INT8 (Python)
Pastikan Python 3.10+ beserta pustaka utama terpasang:
```bash
pip install tensorflow numpy opencv-python pillow scikit-learn matplotlib pyserial
```
Jalankan prapengolahan ROI `64 × 32` + CLAHE dan pelatihan disertai ekspor model `.tflite` serta *header* C (`.h`):
```bash
python scripts/preprocess_dataset.py
python scripts/train_tiny_cnn.py
```

### 2. Kompilasi & Unggah Firmware ke ESP32-S3 (PlatformIO)
1. Buka direktori repositori ini menggunakan **Visual Studio Code** dengan ekstensi **PlatformIO IDE**.
2. Sesuaikan nama jaringan Wi-Fi opsional (`YOUR_WIFI_SSID` / `YOUR_WIFI_PASSWORD`) pada `src/main.cpp` apabila ingin memantau antarmuka *Web HUD* selain melalui *SoftAP* bawaan (`ESP32S3-Drowsiness-AI`).
3. Kompilasi dan unggah *firmware* utama terkuantisasi **INT8 + ESP-NN** (`env:detector`):
   ```bash
   pio run -e detector -t upload
   pio device monitor -b 115200
   ```
4. Untuk mengunggah *firmware* pembanding **FP32** (`env:detector_fp32`):
   ```bash
   pio run -e detector_fp32 -t upload
   ```

### 3. Reproduksi Pengujian Perangkat Keras (*On-Device Benchmark*)
- **Pengujian Latensi & *On-Device Dataset Replay* (FP32 vs INT8):**
  ```bash
  python scripts/benchmark_on_device_replay.py --port COM11 --mode int8
  ```
- **Perekaman Validasi *Finite State Machine* (FSM ≥ 1,5 Detik):**
  ```bash
  python scripts/record_fsm_bab6_5.py --port COM11
  ```

---

## Lisensi & Sitasi

Kode program ini dikembangkan untuk keperluan akademik Tugas Akhir / Skripsi di **Fakultas Ilmu Komputer, Universitas Brawijaya (2026)**. Silakan mencantumkan sitasi pada penulis apabila memanfaatkan sebagian atau seluruh kode pada penelitian lanjutan.
