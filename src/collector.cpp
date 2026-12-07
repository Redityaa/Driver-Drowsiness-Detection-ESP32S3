#include "esp_camera.h"
#include "esp_http_server.h"
#include <Adafruit_GFX.h>
#include <Adafruit_SSD1306.h>
#include <Arduino.h>
#include <FS.h>
#include <SD_MMC.h>
#include <WiFi.h>
#include <Wire.h>
#include <dirent.h>

// =========================================================================
// FIRMWARE: ESP32-S3 DROWSINESS DATASET COLLECTOR PRO (WITH LIVE STREAM HUD)
// All-in-One: Wi-Fi Live Stream Web Dashboard + MicroSD + OLED + Buzzer + LDR +
// IR
// =========================================================================

// --- 1. Konfigurasi Wi-Fi (Multi-STA: Hotspot HP A54 + WiFi Rumah & SoftAP
// Cadangan) ---
struct WifiCredential {
  const char *ssid;
  const char *pass;
};

const WifiCredential KNOWN_NETWORKS[] = {
    {"YOUR_HOTSPOT_SSID", "YOUR_HOTSPOT_PASSWORD"},  // Hotspot Tethering HP (Saat di luar rumah)
    {"YOUR_WIFI_SSID", "YOUR_WIFI_PASSWORD"} // Wi-Fi Rumah (Kresna)
};
const size_t NUM_NETWORKS = sizeof(KNOWN_NETWORKS) / sizeof(KNOWN_NETWORKS[0]);

const char *AP_SSID = "ESP32S3-Dataset-Cam";
const char *AP_PASS = "12345678";
char activeStaSSID[33] = "Wi-Fi";

// --- 2. Konfigurasi Pin Perangkat Tambahan ---
const int PIN_BUZZER = 41; // Base Transistor BC547 (via R 1k)
const int PIN_LDR = 1; // Sensor Cahaya LDR (ADC1_CH0 - Bebas bentrok WiFi/DMA)
const int PIN_PWM_IR = 48; // Driver PWM LED IR SFH 4715AS
const int PIN_OLED_SDA =
    47; // I2C SDA OLED SSD1306 (Bebas dari beban LED onboard GPIO 2)
const int PIN_OLED_SCL = 42; // I2C SCL OLED SSD1306

// Konfigurasi PWM LED IR (Hardware LEDC Timer 1 & Channel 1 - Terisolasi dari
// Kamera OV7670)
const int IR_LEDC_CHANNEL =
    1; // Channel 1 (selaras dengan main.cpp)
const int IR_LEDC_TIMER =
    1; // Timer 1
const int PWM_FREQ = 5000;
const int PWM_RES = 8;
volatile int currentIrDuty = 0;  // Nilai PWM saat ini (0 - 255)
volatile bool autoIrMode = true; // Mode Auto IR berbasis LDR aktif default
int ldrThreshold =
    1800; // Batas LDR: Jika > 1800 (Gelap) -> IR Aktif 25% (PWM 64)
volatile int latestLdrVal = 0; // Pembacaan ADC LDR terbaru (4-sample smoothed)

// --- 3. Konfigurasi OLED Display 0.96" SSD1306 (128x64) ---
#define SCREEN_WIDTH 128
#define SCREEN_HEIGHT 64
Adafruit_SSD1306 display(SCREEN_WIDTH, SCREEN_HEIGHT, &Wire, -1);
bool oledReady = false;
volatile bool oledDirty = true;
char oledActionText[24] = "READY";

// --- 4. Konfigurasi Pin Kamera OV7670 (Kabel Jumper Terverifikasi) ---
#define PWDN_GPIO_NUM -1  // Dihubungkan ke GND
#define RESET_GPIO_NUM -1 // Dihubungkan ke 3.3V
#define XCLK_GPIO_NUM 15
#define SIOD_GPIO_NUM 4 // SDA SCCB
#define SIOC_GPIO_NUM 5 // SCL SCCB

#define Y9_GPIO_NUM 18 // D7
#define Y8_GPIO_NUM 12 // D6
#define Y7_GPIO_NUM 10 // D5
#define Y6_GPIO_NUM 8  // D4
#define Y5_GPIO_NUM 9  // D3
#define Y4_GPIO_NUM 11 // D2
#define Y3_GPIO_NUM 17 // D1
#define Y2_GPIO_NUM 16 // D0

#define VSYNC_GPIO_NUM 6
#define HREF_GPIO_NUM 7
#define PCLK_GPIO_NUM 13

// --- 5. Konfigurasi Pin MicroSD Slot (SD_MMC 1-Bit Mode) ---
#define SD_MMC_CLK 39
#define SD_MMC_CMD 38
#define SD_MMC_D0 40

// --- Status Sistem & Counter Dataset ---
int alertCounter = 0;
int drowsyCounter = 0;
bool sdReady = false;
uint32_t sdCardMb = 0;
bool cameraReady = false;
char lastSavedFile[32] = "-";

// --- Variabel Sinkronisasi Capture (Web Stream & Serial) ---
volatile bool captureRequested = false;
char reqLabel[16] = "alert";
volatile int burstRemaining = 0;
volatile bool streamClientActive = false;

// HTTP Servers (Port 80 untuk Dashboard & Kontrol, Port 81 khusus Video Stream)
httpd_handle_t camera_httpd = NULL;
httpd_handle_t stream_httpd = NULL;

#define PART_BOUNDARY "123456789000000000000987654321"
static const char *_STREAM_CONTENT_TYPE =
    "multipart/x-mixed-replace;boundary=" PART_BOUNDARY;
static const char *_STREAM_BOUNDARY = "\r\n--" PART_BOUNDARY "\r\n";
static const char *_STREAM_PART =
    "Content-Type: image/jpeg\r\nContent-Length: %u\r\n\r\n";

// Function Prototypes
void beep(int ms);
void beepShort();
void beepSuccess();
void beepError();
void initBuzzerAndLDR();
void setIrDuty(int duty);
void requestOledUpdate(const char *actionText);
void updateOLED(const char *actionText = NULL);
void refreshOledIfNeeded();
bool initOLED();
bool initCamera();
bool initSDCard();
int getNextFileIndex(const char *dirPath, const char *prefix);
bool saveFrameToSD(camera_fb_t *fb, const char *label, char *savedFileName,
                   size_t maxLen);
bool directCaptureAndSave(const char *label);
void checkLdrAndControlIr();
void initWiFiFast();
void handleBackgroundWiFi();
void startWebServer();
void printHelp();
void printStatus();

// =========================================================================
// HTML WEB DASHBOARD: LIVE STREAM PREVIEW + INTERACTIVE CAPTURE CONTROLS
// =========================================================================
const char INDEX_HTML[] PROGMEM = R"rawliteral(
<!DOCTYPE html>
<html lang="id">
<head>
  <meta charset="UTF-8">
  <meta name="viewport" content="width=device-width, initial-scale=1.0">
  <title>ESP32-S3 Dataset Collector Pro</title>
  <style>
    :root {
      --bg: #080c14;
      --card: #121927;
      --card-alt: #1a2336;
      --border: rgba(255, 255, 255, 0.08);
      --accent: #00f0ff;
      --accent-glow: rgba(0, 240, 255, 0.25);
      --alert: #10b981;
      --alert-glow: rgba(16, 185, 129, 0.3);
      --drowsy: #f43f5e;
      --drowsy-glow: rgba(244, 63, 94, 0.3);
      --burst: #8b5cf6;
      --text: #f3f6fc;
      --text-muted: #8e9bb0;
    }
    * { box-sizing: border-box; margin: 0; padding: 0; font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, sans-serif; }
    body {
      background: var(--bg);
      color: var(--text);
      display: flex;
      flex-direction: column;
      align-items: center;
      min-height: 100vh;
      padding: 1.2rem 1rem;
    }
    .header { text-align: center; margin-bottom: 1rem; }
    .header h1 {
      font-size: 1.5rem;
      font-weight: 800;
      background: linear-gradient(135deg, #00f0ff, #8b5cf6);
      -webkit-background-clip: text;
      -webkit-text-fill-color: transparent;
      margin-bottom: 0.2rem;
    }
    .header p { color: var(--text-muted); font-size: 0.8rem; }
    
    .container {
      max-width: 650px;
      width: 100%;
      display: flex;
      flex-direction: column;
      gap: 1rem;
    }
    
    .card {
      background: var(--card);
      border: 1px solid var(--border);
      border-radius: 16px;
      overflow: hidden;
      box-shadow: 0 16px 36px rgba(0,0,0,0.5);
    }
    
    .stream-viewport {
      position: relative;
      background: #000;
      width: 100%;
      height: 340px;
      display: flex;
      align-items: center;
      justify-content: center;
      overflow: hidden;
    }
    
    .stream-img {
      max-width: 100%;
      max-height: 100%;
      display: block;
      object-fit: contain;
      transition: transform 0.2s ease;
      transform-origin: center center;
    }
    
    /* Target Overlay (Eye Alignment Guide Box) */
    .hud-overlay {
      position: absolute;
      top: 0; left: 0; right: 0; bottom: 0;
      pointer-events: none;
      display: flex;
      align-items: center;
      justify-content: center;
    }
    .eye-guide-box {
      width: 200px;
      height: 90px;
      border: 2px dashed rgba(0, 240, 255, 0.75);
      border-radius: 10px;
      box-shadow: 0 0 16px rgba(0, 240, 255, 0.25);
      position: relative;
    }
    .eye-guide-box::before {
      content: "Posisikan Area Mata Disini";
      position: absolute;
      top: -22px;
      left: 50%;
      transform: translateX(-50%);
      font-size: 0.65rem;
      color: var(--accent);
      background: rgba(0, 0, 0, 0.75);
      padding: 2px 8px;
      border-radius: 4px;
      white-space: nowrap;
      letter-spacing: 0.5px;
    }

    .badge {
      position: absolute;
      top: 10px;
      left: 10px;
      background: rgba(16, 185, 129, 0.2);
      border: 1px solid var(--alert);
      color: #6ee7b7;
      padding: 4px 10px;
      border-radius: 20px;
      font-size: 0.72rem;
      font-weight: 700;
      display: flex;
      align-items: center;
      gap: 6px;
      backdrop-filter: blur(8px);
      z-index: 5;
    }
    .dot {
      width: 7px; height: 7px; border-radius: 50%; background: var(--alert);
      animation: pulse 1.5s infinite;
    }
    @keyframes pulse {
      0%, 100% { opacity: 1; transform: scale(1); }
      50% { opacity: 0.4; transform: scale(0.85); }
    }
    
    /* Stats Bar */
    .stats-bar {
      display: grid;
      grid-template-columns: repeat(3, 1fr);
      padding: 0.85rem;
      border-top: 1px solid var(--border);
      background: rgba(255, 255, 255, 0.02);
      text-align: center;
    }
    .stat-val { font-size: 1.15rem; font-weight: 800; }
    .stat-val.alert { color: var(--alert); }
    .stat-val.drowsy { color: var(--drowsy); }
    .stat-val.total { color: var(--accent); }
    .stat-label { font-size: 0.68rem; color: var(--text-muted); margin-top: 2px; text-transform: uppercase; }

    /* Control Panels */
    .panel {
      padding: 1rem;
      display: flex;
      flex-direction: column;
      gap: 0.8rem;
    }
    .panel-title {
      font-size: 0.88rem;
      font-weight: 700;
      display: flex;
      align-items: center;
      gap: 8px;
    }
    
    /* Tombol Capture Utama */
    .btn-capture-grid {
      display: grid;
      grid-template-columns: 1fr 1fr;
      gap: 10px;
    }
    .btn-capture {
      padding: 14px 10px;
      border-radius: 12px;
      border: none;
      font-size: 0.92rem;
      font-weight: 800;
      color: #fff;
      cursor: pointer;
      display: flex;
      flex-direction: column;
      align-items: center;
      justify-content: center;
      gap: 4px;
      transition: all 0.15s ease;
      box-shadow: 0 4px 12px rgba(0,0,0,0.3);
    }
    .btn-capture:active { transform: scale(0.97); }
    .btn-capture.alert {
      background: linear-gradient(135deg, #059669, #10b981);
      box-shadow: 0 4px 16px var(--alert-glow);
    }
    .btn-capture.drowsy {
      background: linear-gradient(135deg, #e11d48, #f43f5e);
      box-shadow: 0 4px 16px var(--drowsy-glow);
    }
    .btn-capture.burst-alert {
      background: linear-gradient(135deg, #0d9488, #14b8a6);
      font-size: 0.8rem;
      padding: 10px;
    }
    .btn-capture.burst-drowsy {
      background: linear-gradient(135deg, #7c3aed, #8b5cf6);
      font-size: 0.8rem;
      padding: 10px;
    }
    .btn-sub { font-size: 0.7rem; font-weight: 500; opacity: 0.85; }

    /* Baris Tombol Sekunder */
    .btn-row {
      display: flex;
      flex-wrap: wrap;
      gap: 8px;
    }
    .btn-mini {
      background: rgba(255, 255, 255, 0.06);
      border: 1px solid var(--border);
      color: var(--text);
      padding: 6px 12px;
      border-radius: 8px;
      font-size: 0.76rem;
      font-weight: 600;
      cursor: pointer;
      transition: all 0.15s ease;
      flex: 1;
      min-width: 65px;
      text-align: center;
    }
    .btn-mini:hover { background: rgba(255, 255, 255, 0.12); }
    .btn-mini.active {
      background: var(--accent);
      color: #000;
      border-color: var(--accent);
      font-weight: 700;
    }

    .toast {
      background: rgba(0, 240, 255, 0.1);
      border: 1px solid rgba(0, 240, 255, 0.3);
      color: var(--accent);
      padding: 8px 12px;
      border-radius: 8px;
      font-size: 0.78rem;
      text-align: center;
      font-weight: 600;
      transition: opacity 0.3s ease;
    }

    .info-bar {
      display: flex;
      justify-content: space-between;
      font-size: 0.72rem;
      color: var(--text-muted);
      padding: 0 4px;
    }
    .info-bar b { color: var(--text); }
  </style>
</head>
<body>
  <div class="header">
    <h1>ESP32-S3 Dataset Collector Pro</h1>
    <p>Live Stream Monitor + Pengambil Dataset Mata Terbuka & Tertutup</p>
  </div>

  <div class="container">
    <!-- Card Stream -->
    <div class="card">
      <div class="stream-viewport">
        <div class="badge" id="streamBadge"><span class="dot"></span> LIVE QVGA</div>
        <img id="liveStream" class="stream-img" src="" alt="Live Stream">
        <canvas id="claheCanvas" class="stream-img" style="display:none;"></canvas>
        
        <!-- Target Alignment HUD Box -->
        <div class="hud-overlay" id="hudOverlay">
          <div class="eye-guide-box"></div>
        </div>
      </div>

      <!-- Stats Bar Counter -->
      <div class="stats-bar">
        <div>
          <div class="stat-val alert" id="alertCount">0</div>
          <div class="stat-label">Mata Terbuka</div>
        </div>
        <div>
          <div class="stat-val drowsy" id="drowsyCount">0</div>
          <div class="stat-label">Mata Tertutup</div>
        </div>
        <div>
          <div class="stat-val total" id="totalCount">0</div>
          <div class="stat-label">Total Foto SD</div>
        </div>
      </div>
    </div>

    <!-- Panel Tombol Pengambilan Dataset -->
    <div class="card panel">
      <div class="panel-title" style="color:var(--accent);">📸 Ambil Foto Dataset (Simpan ke MicroSD)</div>
      
      <!-- Tombol Capture Tunggal -->
      <div class="btn-capture-grid">
        <button class="btn-capture alert" onclick="triggerCapture('alert')">
          <span>👁️ MATA TERBUKA</span>
          <span class="btn-sub">[1] Ambil 1 Foto Alert</span>
        </button>
        <button class="btn-capture drowsy" onclick="triggerCapture('drowsy')">
          <span>😑 MATA TERTUTUP</span>
          <span class="btn-sub">[2] Ambil 1 Foto Drowsy</span>
        </button>
      </div>

      <!-- Tombol Burst Capture (5x Beruntun) -->
      <div class="btn-capture-grid">
        <button class="btn-capture burst-alert" onclick="triggerBurst('alert')">
          <span>⚡ BURST ALERT (5x)</span>
          <span class="btn-sub">Variasi Gerakan Kepala</span>
        </button>
        <button class="btn-capture burst-drowsy" onclick="triggerBurst('drowsy')">
          <span>⚡ BURST DROWSY (5x)</span>
          <span class="btn-sub">Variasi Kedipan/Tidur</span>
        </button>
      </div>

      <div class="toast" id="toastMsg">Sistem Siap Mengambil Dataset</div>
    </div>

    <!-- Panel Kontrol Orientasi & Tampilan -->
    <div class="card panel">
      <div class="panel-title" style="color:var(--text);">📐 Orientasi Kamera & Filter Kontras</div>
      <div class="btn-row">
        <button class="btn-mini active" id="btnRot0" onclick="setRotation(0)">0°</button>
        <button class="btn-mini" id="btnRot90" onclick="setRotation(90)">90°</button>
        <button class="btn-mini" id="btnRot180" onclick="setRotation(180)">180°</button>
        <button class="btn-mini" id="btnRot270" onclick="setRotation(270)">270°</button>
        <button class="btn-mini" id="btnMirror" onclick="toggleMirror()">⇋ Cermin</button>
        <button class="btn-mini active" id="btnHud" onclick="toggleHud()">🎯 Kotak Pemandu</button>
        <button class="btn-mini" id="btnClahe" onclick="toggleClahe()" style="color:#10b981;font-weight:700;">✨ Filter CLAHE</button>
      </div>
    </div>

    <!-- Panel Kontrol Iluminasi LED IR -->
    <div class="card panel">
      <div class="panel-title" style="color:var(--drowsy);">🔴 Iluminasi LED IR & Status Sensor LDR</div>
      <div class="info-bar">
        <span>Sensor LDR: <b id="ldrText">Memuat...</b></span>
        <span>Mode IR: <b id="irModeText">AUTO LDR</b></span>
      </div>
      <div class="btn-row">
        <button class="btn-mini active" id="btnIrAuto" onclick="setIrMode('auto')">Auto LDR</button>
        <button class="btn-mini" id="btnIr0" onclick="setIrMode('manual', 0)">Mati (0%)</button>
        <button class="btn-mini" id="btnIr64" onclick="setIrMode('manual', 64)">Redup (25%)</button>
        <button class="btn-mini" id="btnIr128" onclick="setIrMode('manual', 128)">Sedang (50%)</button>
        <button class="btn-mini" id="btnIr255" onclick="setIrMode('manual', 255)">Maks (100%)</button>
      </div>
    </div>
  </div>

  <script>
    let currentRot = 0;
    let isMirrored = false;
    let showHud = true;
    let isClaheActive = false;
    let claheAnimId = null;

    const img = document.getElementById('liveStream');
    const canvas = document.getElementById('claheCanvas');
    const ctx = canvas.getContext('2d', { willReadFrequently: true });
    const hud = document.getElementById('hudOverlay');
    const toast = document.getElementById('toastMsg');

    // Aktifkan cross-origin agar canvas getImageData tidak terblokir
    img.crossOrigin = "anonymous";
    img.src = `http://${window.location.hostname}:81/stream`;

    // Polling status berkala (sequential seperti main.cpp) untuk update counter, LDR, & IR
    fetchStatus();

    // --- TOGGLE FITUR LIVE CLAHE PREVIEW ---
    function toggleClahe() {
      isClaheActive = !isClaheActive;
      const b = document.getElementById('btnClahe');
      b.classList.toggle('active', isClaheActive);
      const badge = document.getElementById('streamBadge');

      if (isClaheActive) {
        img.style.display = 'none';
        canvas.style.display = 'block';
        badge.innerHTML = '<span class="dot" style="background:#10b981;"></span> LIVE CLAHE (4x4)';
        toast.textContent = '✨ Filter CLAHE Aktif (Contrast Equalized 4x4)';
        renderClaheLoop();
      } else {
        if (claheAnimId) cancelAnimationFrame(claheAnimId);
        canvas.style.display = 'none';
        img.style.display = 'block';
        badge.innerHTML = '<span class="dot"></span> LIVE QVGA';
        toast.textContent = 'Mode Tampilan Asli (Raw Grayscale)';
      }
    }

    // Loop render canvas untuk real-time CLAHE
    function renderClaheLoop() {
      if (!isClaheActive) return;
      if (img.complete && img.naturalWidth > 0) {
        if (canvas.width !== img.naturalWidth || canvas.height !== img.naturalHeight) {
          canvas.width = img.naturalWidth;
          canvas.height = img.naturalHeight;
        }
        ctx.drawImage(img, 0, 0);
        try {
          const imgData = ctx.getImageData(0, 0, canvas.width, canvas.height);
          applyClaheJS(imgData.data, canvas.width, canvas.height, 2.0, 4, 4);
          ctx.putImageData(imgData, 0, 0);
        } catch (e) {}
      }
      claheAnimId = requestAnimationFrame(renderClaheLoop);
    }

    // Algoritma CLAHE matematika murni (identik dengan cv2.createCLAHE & preprocess_dataset.py)
    function applyClaheJS(data, w, h, clipLimit = 2.0, gx = 4, gy = 4) {
      const tw = Math.floor(w / gx);
      const th = Math.floor(h / gy);
      const nPix = tw * th;
      const clipThresh = Math.max(1, Math.round(clipLimit * nPix / 256.0));
      const cdfs = new Uint8Array(gy * gx * 256);
      const hist = new Int32Array(256);

      for (let r = 0; r < gy; r++) {
        const yStart = r * th;
        for (let c = 0; c < gx; c++) {
          const xStart = c * tw;
          hist.fill(0);
          for (let y = 0; y < th; y++) {
            let idx = ((yStart + y) * w + xStart) * 4;
            for (let x = 0; x < tw; x++) {
              hist[data[idx]]++;
              idx += 4;
            }
          }
          let excess = 0;
          for (let i = 0; i < 256; i++) {
            if (hist[i] > clipThresh) {
              excess += (hist[i] - clipThresh);
              hist[i] = clipThresh;
            }
          }
          const avgInc = Math.floor(excess / 256);
          const remInc = excess % 256;
          for (let i = 0; i < 256; i++) {
            hist[i] += avgInc + (i < remInc ? 1 : 0);
          }
          let sum = 0;
          const cdfOff = (r * gx + c) * 256;
          for (let i = 0; i < 256; i++) {
            sum += hist[i];
            let val = Math.round((sum * 255.0) / nPix);
            cdfs[cdfOff + i] = val > 255 ? 255 : (val < 0 ? 0 : val);
          }
        }
      }

      const invTw = 1.0 / tw;
      const invTh = 1.0 / th;
      let pIdx = 0;
      for (let y = 0; y < h; y++) {
        const fy = (y * invTh) - 0.5;
        const y1 = Math.floor(fy);
        const y2 = y1 + 1;
        const wy2 = fy - y1;
        const wy1 = 1.0 - wy2;
        const cy1 = y1 < 0 ? 0 : (y1 >= gy ? gy - 1 : y1);
        const cy2 = y2 < 0 ? 0 : (y2 >= gy ? gy - 1 : y2);
        const rOff1 = cy1 * gx;
        const rOff2 = cy2 * gx;

        for (let x = 0; x < w; x++) {
          const fx = (x * invTw) - 0.5;
          const x1 = Math.floor(fx);
          const x2 = x1 + 1;
          const wx2 = fx - x1;
          const wx1 = 1.0 - wx2;
          const cx1 = x1 < 0 ? 0 : (x1 >= gx ? gx - 1 : x1);
          const cx2 = x2 < 0 ? 0 : (x2 >= gx ? gx - 1 : x2);

          const p = data[pIdx];
          const v11 = cdfs[(rOff1 + cx1) * 256 + p];
          const v21 = cdfs[(rOff1 + cx2) * 256 + p];
          const v12 = cdfs[(rOff2 + cx1) * 256 + p];
          const v22 = cdfs[(rOff2 + cx2) * 256 + p];

          const val = Math.round(wy1 * (wx1 * v11 + wx2 * v21) + wy2 * (wx1 * v12 + wx2 * v22));
          const res = val > 255 ? 255 : (val < 0 ? 0 : val);

          data[pIdx]     = res;
          data[pIdx + 1] = res;
          data[pIdx + 2] = res;
          pIdx += 4;
        }
      }
    }

    function triggerCapture(label) {
      toast.textContent = `Menyimpan foto ${label.toUpperCase()}...`;
      fetch(`/capture?label=${label}`)
        .then(res => res.json())
        .then(data => {
          if (data.status === 'ok') {
            toast.textContent = `✔ Tersimpan: ${data.file} (${data.label.toUpperCase()})`;
            updateCounters(data);
          } else {
            toast.textContent = `❌ Gagal mengambil foto: ${data.msg || 'Error'}`;
          }
        })
        .catch(err => {
          toast.textContent = `❌ Terputus dari ESP32-S3`;
        });
    }

    function triggerBurst(label) {
      toast.textContent = `Mengambil 5 foto BURST ${label.toUpperCase()}...`;
      fetch(`/burst?label=${label}&count=5`)
        .then(res => res.json())
        .then(data => {
          toast.textContent = `✔ Memulai Burst 5x ${label.toUpperCase()}`;
          setTimeout(fetchStatus, 1000);
        })
        .catch(err => {
          toast.textContent = `❌ Gagal menghubungi ESP32-S3`;
        });
    }

    function syncIrUI(data) {
      if (data.ldr !== undefined) {
        document.getElementById('ldrText').textContent = data.ldr;
      }
      if (data.irMode !== undefined && data.irPct !== undefined) {
        document.getElementById('irModeText').textContent = data.irMode + ` (${data.irPct}%)`;
      }
      if (data.irMode !== undefined) {
        document.querySelectorAll('[id^="btnIr"]').forEach(b => b.classList.remove('active'));
        if (data.irMode === 'AUTO LDR') {
          document.getElementById('btnIrAuto').classList.add('active');
        } else if (data.irDuty !== undefined) {
          const b = document.getElementById('btnIr' + data.irDuty);
          if (b) b.classList.add('active');
        }
      }
    }

    async function fetchStatus() {
      try {
        const res = await fetch('/status', { cache: 'no-store' });
        if (res.ok) {
          const data = await res.json();
          updateCounters(data);
          syncIrUI(data);
        }
      } catch (e) {}
      setTimeout(fetchStatus, 300);
    }

    function updateCounters(data) {
      if (data.alert !== undefined) document.getElementById('alertCount').textContent = data.alert;
      if (data.drowsy !== undefined) document.getElementById('drowsyCount').textContent = data.drowsy;
      if (data.total !== undefined) document.getElementById('totalCount').textContent = data.total;
    }

    function setRotation(deg) {
      currentRot = deg;
      document.querySelectorAll('#btnRot0, #btnRot90, #btnRot180, #btnRot270').forEach(b => b.classList.remove('active'));
      const activeBtn = document.getElementById('btnRot' + deg);
      if (activeBtn) activeBtn.classList.add('active');
      applyTransform();
    }

    function toggleMirror() {
      isMirrored = !isMirrored;
      document.getElementById('btnMirror').classList.toggle('active', isMirrored);
      applyTransform();
    }

    function toggleHud() {
      showHud = !showHud;
      hud.style.display = showHud ? 'flex' : 'none';
      document.getElementById('btnHud').classList.toggle('active', showHud);
    }

    function applyTransform() {
      let t = `rotate(${currentRot}deg)`;
      if (isMirrored) t += ` scaleX(-1)`;
      img.style.transform = t;
      canvas.style.transform = t;
    }

    async function setIrMode(mode, val = 0) {
      document.querySelectorAll('[id^="btnIr"]').forEach(b => b.classList.remove('active'));
      let url = '';
      if (mode === 'auto') {
        document.getElementById('btnIrAuto').classList.add('active');
        url = '/ir?mode=auto';
      } else {
        const b = document.getElementById('btnIr' + val);
        if (b) b.classList.add('active');
        url = `/ir?mode=manual&val=${val}`;
      }
      try {
        const res = await fetch(url, { cache: 'no-store' });
        const data = await res.json();
        syncIrUI(data);
        toast.textContent = mode === 'auto'
          ? '🔴 LED IR: Mode AUTO LDR Aktif'
          : `🔴 LED IR Manual: ${data.irPct}% (PWM ${data.irDuty})`;
      } catch (e) {
        toast.textContent = '❌ Gagal mengatur LED IR (Koneksi ESP32-S3 terputus)';
      }
    }
  </script>
</body>
</html>
)rawliteral";

// =========================================================================
// PENGATURAN SUARA BUZZER (BC547 NPN DRIVER)
// =========================================================================
void beep(int ms) {
  digitalWrite(PIN_BUZZER, HIGH);
  delay(ms);
  digitalWrite(PIN_BUZZER, LOW);
}

void beepShort() { beep(40); }

void beepSuccess() {
  beep(50);
  delay(40);
  beep(60);
}

void beepError() { beep(350); }

// =========================================================================
// INISIALISASI BUZZER, LDR, DAN PWM LED IR (DEDICATED LEDC TIMER & CHANNEL)
// =========================================================================
void setIrDuty(int duty) {
  currentIrDuty = constrain(duty, 0, 255);
#if ESP_ARDUINO_VERSION >= ESP_ARDUINO_VERSION_VAL(3, 0, 0)
  ledcWrite(PIN_PWM_IR, currentIrDuty);
#else
  ledcWrite(IR_LEDC_CHANNEL, currentIrDuty);
#endif
}

void initBuzzerAndLDR() {
  Serial.println(
      "[PERIPHERAL] Menginisialisasi Buzzer, LDR, dan LED IR (LEDC Ch 1)...");

  pinMode(PIN_BUZZER, OUTPUT);
  digitalWrite(PIN_BUZZER, LOW);

  pinMode(PIN_LDR, INPUT);
  analogReadResolution(12);

  pinMode(PIN_PWM_IR, OUTPUT);
#if ESP_ARDUINO_VERSION >= ESP_ARDUINO_VERSION_VAL(3, 0, 0)
  ledcAttach(PIN_PWM_IR, PWM_FREQ, PWM_RES);
#else
  ledcSetup(IR_LEDC_CHANNEL, PWM_FREQ, PWM_RES);
  ledcAttachPin(PIN_PWM_IR, IR_LEDC_CHANNEL);
#endif
  setIrDuty(0);
}

// =========================================================================
// KONTROL OTOMATIS IR BERDASARKAN PEMBACAAN LDR (SELARAS DENGAN main.cpp)
// =========================================================================
void checkLdrAndControlIr() {
  // Selalu baca & rata-ratakan 4 sampel ADC LDR agar Web & OLED selalu real-time
  long ldrSum = 0;
  for (int i = 0; i < 4; i++) {
    ldrSum += analogRead(PIN_LDR);
    delayMicroseconds(50);
  }
  latestLdrVal = ldrSum / 4;

  static unsigned long darkStartTime = 0;
  static unsigned long brightStartTime = 0;
  const unsigned long DEBOUNCE_DELAY_MS = 5000; // 5 detik stabil bebas flicker

  if (!autoIrMode) {
    darkStartTime = 0;
    brightStartTime = 0;
    return;
  }

  // 1. Lingkungan Gelap: Nilai ADC LDR > threshold (Gelap)
  if (latestLdrVal > ldrThreshold) {
    brightStartTime = 0; // Reset timer terang
    if (currentIrDuty == 0) {
      if (darkStartTime == 0) {
        darkStartTime = millis(); // Mulai timer 5 detik kondisi gelap
      } else if (millis() - darkStartTime >= DEBOUNCE_DELAY_MS) {
        darkStartTime = 0;
        setIrDuty(64);
        Serial.printf("[AUTO IR] Gelap Stabil 5 Detik (LDR: %d > %d). LED IR AKTIF (25%% / PWM 64).\n",
                      latestLdrVal, ldrThreshold);
        requestOledUpdate("IR AUTO: ON");
      }
    } else {
      darkStartTime = 0;
    }
  }
  // 2. Lingkungan Terang: Nilai ADC LDR < threshold - histeresis (Terang)
  else if (latestLdrVal < (ldrThreshold - 400)) {
    darkStartTime = 0; // Reset timer gelap
    if (currentIrDuty > 0) {
      if (brightStartTime == 0) {
        brightStartTime = millis(); // Mulai timer 5 detik kondisi terang
      } else if (millis() - brightStartTime >= DEBOUNCE_DELAY_MS) {
        brightStartTime = 0;
        setIrDuty(0);
        Serial.printf("[AUTO IR] Terang Stabil 5 Detik (LDR: %d < %d). LED IR MATI (0%%).\n",
                      latestLdrVal, ldrThreshold - 400);
        requestOledUpdate("IR AUTO: OFF");
      }
    } else {
      brightStartTime = 0;
    }
  }
  // 3. Zona Histeresis (1400 - 1800): Kondisi peralihan, reset timer debounce
  else {
    darkStartTime = 0;
    brightStartTime = 0;
  }
}

// =========================================================================
// INISIALISASI OLED DISPLAY SSD1306 0.96" (I2C SDA:47, SCL:42 @ 400 kHz)
// =========================================================================
bool initOLED() {
  Serial.printf("[OLED] Inisialisasi I2C (SDA: GPIO %d, SCL: GPIO %d)...\n",
                PIN_OLED_SDA, PIN_OLED_SCL);
  Wire.setTimeOut(
      30); // Timeout 30ms: Mencegah I2C hang/macet jika kabel kendor
  Wire.begin(PIN_OLED_SDA, PIN_OLED_SCL,
             400000); // 400 kHz Fast I2C (selaras dengan main.cpp)

  // Ping cepat probe alamat I2C OLED (0x3C atau 0x3D) dalam < 2 ms
  Wire.beginTransmission(0x3C);
  byte error = Wire.endTransmission();
  byte address = 0x3C;
  if (error != 0) {
    Wire.beginTransmission(0x3D);
    error = Wire.endTransmission();
    address = 0x3D;
  }

  if (error != 0) {
    Serial.println(
        "[OLED] PERINGATAN: Layar OLED tidak merespon di alamat 0x3C/0x3D.");
    Serial.println(
        "       Melewati inisialisasi OLED agar booting tidak macet/hang!");
    return false;
  }

  if (!display.begin(SSD1306_SWITCHCAPVCC, address)) {
    Serial.println("[OLED] Gagal inisialisasi buffer SSD1306.");
    return false;
  }
  Wire.setClock(400000);

  display.clearDisplay();
  display.setTextColor(SSD1306_WHITE);
  display.setTextSize(1);
  display.setCursor(6, 12);
  display.println("DATASET COLLECTOR");
  display.setCursor(10, 28);
  display.println("LIVE STREAM PRO");
  display.setCursor(14, 46);
  display.println("Memulai sistem...");
  display.display();

  Serial.printf("[OLED] Layar SSD1306 BERHASIL AKTIF di alamat 0x%02X (400kHz)!\n",
                address);
  return true;
}

// =========================================================================
// UPDATE TAMPILAN OLED DASHBOARD REAL-TIME (THREAD-SAFE & THROTTLED 4 Hz)
// =========================================================================
void requestOledUpdate(const char *actionText) {
  if (actionText != NULL) {
    snprintf(oledActionText, sizeof(oledActionText), "%s", actionText);
  }
  oledDirty = true;
}

void updateOLED(const char *actionText) {
  if (actionText != NULL) {
    snprintf(oledActionText, sizeof(oledActionText), "%s", actionText);
  }
  if (!oledReady)
    return;

  int ldrVal = latestLdrVal;
  int irPct = (currentIrDuty * 100) / 255;

  display.clearDisplay();

  // --- Header Bar ---
  display.setTextSize(1);
  display.setCursor(0, 0);
  display.print("DATASET");

  display.setCursor(50, 0);
  display.print(sdReady ? "[SD]" : "[!SD]");

  display.setCursor(80, 0);
  display.print(cameraReady ? "[CAM]" : "[!CAM]");

  display.drawLine(0, 9, 127, 9, SSD1306_WHITE);

  // --- Baris IP Web Stream ---
  display.setCursor(0, 12);
  if (WiFi.status() == WL_CONNECTED) {
    display.printf("IP: %s", WiFi.localIP().toString().c_str());
  } else {
    display.printf("AP: %s", WiFi.softAPIP().toString().c_str());
  }

  // --- Baris 2: Counter Alert ---
  display.setCursor(0, 23);
  display.printf("[1] Alert : %04d", alertCounter);

  // --- Baris 3: Counter Drowsy & Total ---
  display.setCursor(0, 33);
  display.printf("[2] Drowsy: %04d T:%d", drowsyCounter,
                 alertCounter + drowsyCounter);

  display.drawLine(0, 43, 127, 43, SSD1306_WHITE);

  // --- Baris 4: LDR & IR Status ---
  display.setCursor(0, 46);
  display.printf("LDR:%-4d IR:%d%%%s", ldrVal, irPct,
                 autoIrMode ? "(A)" : "(M)");

  // --- Baris 5: Aksi Terakhir ---
  display.setCursor(0, 56);
  display.printf("> %s", oledActionText);

  display.display();
  oledDirty = false;
}

void refreshOledIfNeeded() {
  if (!oledReady)
    return;
  static unsigned long lastOledUpdateMs = 0;
  unsigned long nowMs = millis();
  if (oledDirty || (nowMs - lastOledUpdateMs >= 250)) {
    lastOledUpdateMs = nowMs;
    updateOLED(NULL);
  }
}

// =========================================================================
// INISIALISASI KAMERA OV7670 (GRAYSCALE 8-BIT QVGA)
// =========================================================================
bool initCamera() {
  Serial.println("[KAMERA] Menginisialisasi sensor kamera OV7670...");

  camera_config_t config;
  config.ledc_channel = LEDC_CHANNEL_0;
  config.ledc_timer = LEDC_TIMER_0;
  config.pin_d0 = Y2_GPIO_NUM;
  config.pin_d1 = Y3_GPIO_NUM;
  config.pin_d2 = Y4_GPIO_NUM;
  config.pin_d3 = Y5_GPIO_NUM;
  config.pin_d4 = Y6_GPIO_NUM;
  config.pin_d5 = Y7_GPIO_NUM;
  config.pin_d6 = Y8_GPIO_NUM;
  config.pin_d7 = Y9_GPIO_NUM;
  config.pin_xclk = XCLK_GPIO_NUM;
  config.pin_pclk = PCLK_GPIO_NUM;
  config.pin_vsync = VSYNC_GPIO_NUM;
  config.pin_href = HREF_GPIO_NUM;
  config.pin_sccb_sda = SIOD_GPIO_NUM;
  config.pin_sccb_scl = SIOC_GPIO_NUM;
  config.pin_pwdn = PWDN_GPIO_NUM;
  config.pin_reset = RESET_GPIO_NUM;

  config.xclk_freq_hz = 8000000;
  config.pixel_format = PIXFORMAT_GRAYSCALE;
  config.frame_size = FRAMESIZE_QVGA;

  // Gunakan DRAM internal untuk buffer kamera QVGA Grayscale (320x240 = 76.8
  // KB). Kecepatan DMA ke internal SRAM instan & bebas dari perebutan bus SPI
  // PSRAM (WiFi & SDMMC), mencegah DMA-OVF yang memicu Stack canary watchpoint
  // pada cam_task.
  config.fb_count = 1;
  config.fb_location = CAMERA_FB_IN_DRAM;
  config.grab_mode = CAMERA_GRAB_WHEN_EMPTY;

  esp_err_t err = esp_camera_init(&config);
  if (err != ESP_OK) {
    Serial.printf("[KAMERA] Mencoba fallback YUV422 (kode: 0x%x)...\n", err);
    config.pixel_format = PIXFORMAT_YUV422;
    err = esp_camera_init(&config);
  }

  if (err != ESP_OK) {
    Serial.printf("[KAMERA] GAGAL inisialisasi! Error: 0x%x\n", err);
    return false;
  }

  sensor_t *s = esp_camera_sensor_get();
  if (s != nullptr) {
    if (s->set_special_effect != NULL)
      s->set_special_effect(s, 0);
    if (s->set_brightness)
      s->set_brightness(s, 0);
    if (s->set_contrast)
      s->set_contrast(s, 0);
    if (s->set_saturation)
      s->set_saturation(s, 0);
    if (s->set_whitebal)
      s->set_whitebal(s, 1);
    if (s->set_awb_gain)
      s->set_awb_gain(s, 1);
    if (s->set_exposure_ctrl)
      s->set_exposure_ctrl(s, 1);
    if (s->set_gain_ctrl)
      s->set_gain_ctrl(s, 1);
    if (s->set_raw_gma)
      s->set_raw_gma(s, 1);
  }

  Serial.println("[KAMERA] Sensor OV7670 SIAP DIGUNAKAN!");
  return true;
}

// =========================================================================
// INISIALISASI MICROSD (SD_MMC 1-BIT MODE INSTAN - CEPAT & AMAN)
// =========================================================================
bool initSDCard() {
  Serial.println("[SD CARD] Menginisialisasi MicroSD...");
  SD_MMC.setPins(SD_MMC_CLK, SD_MMC_CMD, SD_MMC_D0);

  // Coba inisialisasi 1 kali (kecepatan default)
  bool mounted = SD_MMC.begin("/sdcard", true, false, SDMMC_FREQ_DEFAULT, 5);
  if (!mounted) {
    Serial.println("[SD CARD] Mencoba fallback 10 MHz...");
    mounted = SD_MMC.begin("/sdcard", true, false, 10000, 5);
  }

  if (!mounted) {
    Serial.println(
        "[SD CARD] PERINGATAN: MicroSD tidak terbaca atau belum dimasukkan.");
    Serial.println("          Sistem tetap berjalan normal tanpa MicroSD.");
    return false;
  }

  uint8_t cardType = SD_MMC.cardType();
  if (cardType == CARD_NONE) {
    Serial.println("[SD CARD] Tipe MicroSD tidak valid.");
    return false;
  }

  uint32_t cardMb = (uint32_t)(SD_MMC.cardSize() / (1024 * 1024));
  sdCardMb = cardMb;
  Serial.printf("[SD CARD] Berhasil dipasang! Kapasitas: %u MB\n",
                (unsigned int)cardMb);

  if (!SD_MMC.exists("/dataset"))
    SD_MMC.mkdir("/dataset");
  if (!SD_MMC.exists("/dataset/alert"))
    SD_MMC.mkdir("/dataset/alert");
  if (!SD_MMC.exists("/dataset/drowsy"))
    SD_MMC.mkdir("/dataset/drowsy");

  alertCounter = getNextFileIndex("/dataset/alert", "alert_");
  drowsyCounter = getNextFileIndex("/dataset/drowsy", "drowsy_");

  Serial.printf("[SD CARD] Indeks File Awal -> Alert: %d | Drowsy: %d\n",
                alertCounter, drowsyCounter);
  return true;
}

// =========================================================================
// MENCARI NOMOR FILE TERAKHIR (ULTRA-CEPAT VIA POSIX READDIR TANPA FOPEN)
// =========================================================================
int getNextFileIndex(const char *dirPath, const char *prefix) {
  char fullDirPath[64];
  snprintf(fullDirPath, sizeof(fullDirPath), "/sdcard%s", dirPath);
  DIR *dir = opendir(fullDirPath);
  if (!dir)
    return 0;

  int maxIndex = 0;
  size_t prefixLen = strlen(prefix);
  struct dirent *entry;

  while ((entry = readdir(dir)) != NULL) {
    if (entry->d_type == DT_DIR)
      continue;
    const char *name = entry->d_name;
    if (strncmp(name, prefix, prefixLen) == 0) {
      const char *dot = strrchr(name, '.');
      if (dot && strcasecmp(dot, ".jpg") == 0) {
        int idx = atoi(name + prefixLen);
        if (idx > maxIndex)
          maxIndex = idx;
      }
    }
  }
  closedir(dir);
  return maxIndex;
}

// =========================================================================
// SIMPAN FRAME KAMERA LANGSUNG KE MICROSD (DARI BUFFER ATAU STREAM)
// =========================================================================
bool saveFrameToSD(camera_fb_t *fb, const char *label, char *savedFileName,
                   size_t maxLen) {
  if (!sdReady || !fb)
    return false;

  char filePath[64];
  int fileIndex = 0;

  if (strcmp(label, "alert") == 0) {
    alertCounter++;
    fileIndex = alertCounter;
    snprintf(filePath, sizeof(filePath), "/dataset/alert/alert_%04d.jpg",
             fileIndex);
    snprintf(savedFileName, maxLen, "alert_%04d.jpg", fileIndex);
  } else if (strcmp(label, "drowsy") == 0) {
    drowsyCounter++;
    fileIndex = drowsyCounter;
    snprintf(filePath, sizeof(filePath), "/dataset/drowsy/drowsy_%04d.jpg",
             fileIndex);
    snprintf(savedFileName, maxLen, "drowsy_%04d.jpg", fileIndex);
  } else {
    fileIndex = (int)(millis() / 1000);
    snprintf(filePath, sizeof(filePath), "/dataset/%s_%04d.jpg", label,
             fileIndex);
    snprintf(savedFileName, maxLen, "%s_%04d.jpg", label, fileIndex);
  }

  uint8_t *jpg_buf = NULL;
  size_t jpg_len = 0;
  bool isJpg = false;

  if (fb->format == PIXFORMAT_JPEG) {
    jpg_buf = fb->buf;
    jpg_len = fb->len;
    isJpg = true;
  } else {
    bool ok = frame2jpg(fb, 80, &jpg_buf, &jpg_len);
    if (!ok) {
      Serial.println("[ERROR] Gagal konversi frame2jpg!");
      return false;
    }
  }

  File file = SD_MMC.open(filePath, FILE_WRITE);
  if (!file) {
    SD_MMC.mkdir("/dataset");
    SD_MMC.mkdir(strcmp(label, "alert") == 0 ? "/dataset/alert"
                                             : "/dataset/drowsy");
    file = SD_MMC.open(filePath, FILE_WRITE);
  }

  if (!file) {
    if (!isJpg && jpg_buf)
      free(jpg_buf);
    Serial.printf("[ERROR] Gagal membuka file: %s\n", filePath);
    return false;
  }

  size_t bytesWritten = file.write(jpg_buf, jpg_len);
  file.close();

  if (!isJpg && jpg_buf)
    free(jpg_buf);

  if (bytesWritten > 0) {
    snprintf(lastSavedFile, sizeof(lastSavedFile), "%s", savedFileName);
    beepShort();
    const char *tag = (strcmp(label, "alert") == 0) ? "[ALERT / TERBUKA]"
                                                    : "[DROWSY / TERTUTUP]";
    Serial.printf("[SUKSES] %s -> %s (%.1f KB)\n", tag, filePath,
                  bytesWritten / 1024.0f);
    char oledMsg[24];
    snprintf(oledMsg, sizeof(oledMsg), "Saved %s", savedFileName);
    requestOledUpdate(oledMsg);
    return true;
  }
  return false;
}

// =========================================================================
// AMBIL FOTO SECARA MANDIRI (JIKA STREAM BROWSER SEDANG TIDAK DIBUKA)
// =========================================================================
bool directCaptureAndSave(const char *label) {
  if (!sdReady || !cameraReady)
    return false;
  camera_fb_t *fb = esp_camera_fb_get();
  if (!fb)
    return false;
  char dummy[32];
  bool ok = saveFrameToSD(fb, label, dummy, sizeof(dummy));
  esp_camera_fb_return(fb);
  return ok;
}

// =========================================================================
// HTTP HANDLER: STREAMING VIDEO MJPEG REAL-TIME + INTEGRASI CAPTURE
// =========================================================================
static esp_err_t stream_handler(httpd_req_t *req) {
  camera_fb_t *fb = NULL;
  esp_err_t res = ESP_OK;
  char part_buf[64];

  if (!cameraReady) {
    httpd_resp_send_500(req);
    return ESP_FAIL;
  }

  res = httpd_resp_set_type(req, _STREAM_CONTENT_TYPE);
  if (res != ESP_OK)
    return res;

  httpd_resp_set_hdr(req, "Access-Control-Allow-Origin", "*");
  httpd_resp_set_hdr(req, "Access-Control-Allow-Headers", "*");
  httpd_resp_set_hdr(req, "Cache-Control",
                     "no-cache, no-store, must-revalidate");
  httpd_resp_set_hdr(req, "Pragma", "no-cache");

  streamClientActive = true;

  while (true) {
    fb = esp_camera_fb_get();
    if (!fb) {
      vTaskDelay(pdMS_TO_TICKS(15));
      continue;
    }

    // --- CEK PERMINTAAN CAPTURE FOTO SAAT STREAMING ---
    if (captureRequested) {
      captureRequested = false;
      char savedName[32];
      saveFrameToSD(fb, reqLabel, savedName, sizeof(savedName));
    } else if (burstRemaining > 0) {
      burstRemaining--;
      char savedName[32];
      saveFrameToSD(fb, reqLabel, savedName, sizeof(savedName));
      vTaskDelay(pdMS_TO_TICKS(100)); // Jeda sedikit antar burst
    }

    // Kompresi untuk kirim ke browser
    uint8_t *jpg_buf = NULL;
    size_t jpg_len = 0;

    if (fb->format == PIXFORMAT_JPEG) {
      jpg_buf = fb->buf;
      jpg_len = fb->len;
    } else {
      bool ok = frame2jpg(fb, 80, &jpg_buf, &jpg_len);
      if (!ok) {
        esp_camera_fb_return(fb);
        vTaskDelay(pdMS_TO_TICKS(15));
        continue;
      }
    }

    res =
        httpd_resp_send_chunk(req, _STREAM_BOUNDARY, strlen(_STREAM_BOUNDARY));
    if (res == ESP_OK) {
      size_t hlen = snprintf(part_buf, sizeof(part_buf), _STREAM_PART,
                             (unsigned int)jpg_len);
      res = httpd_resp_send_chunk(req, part_buf, hlen);
    }
    if (res == ESP_OK) {
      res = httpd_resp_send_chunk(req, (const char *)jpg_buf, jpg_len);
    }

    if (fb->format != PIXFORMAT_JPEG && jpg_buf != NULL) {
      free(jpg_buf);
    }

    esp_camera_fb_return(fb);

    if (res != ESP_OK) {
      break;
    }

    vTaskDelay(pdMS_TO_TICKS(15));
  }

  streamClientActive = false;
  httpd_resp_send_chunk(req, NULL, 0);
  return res;
}

// =========================================================================
// HTTP HANDLERS LAINNYA: INDEX, CAPTURE, BURST, STATUS, IR
// =========================================================================
static esp_err_t index_handler(httpd_req_t *req) {
  httpd_resp_set_type(req, "text/html");
  return httpd_resp_send(req, INDEX_HTML, strlen(INDEX_HTML));
}

static esp_err_t capture_handler(httpd_req_t *req) {
  char buf[32];
  char label[16] = "alert";

  if (httpd_req_get_url_query_str(req, buf, sizeof(buf)) == ESP_OK) {
    httpd_query_key_value(buf, "label", label, sizeof(label));
  }

  bool success = false;
  char savedName[32] = "";

  if (streamClientActive) {
    // Sinkronisasi dengan stream thread agar hemat buffer
    snprintf(reqLabel, sizeof(reqLabel), "%s", label);
    captureRequested = true;

    // Tunggu maksimal 300 ms sampai frame tertangkap oleh stream thread
    uint32_t waitStart = millis();
    while (captureRequested && millis() - waitStart < 300) {
      delay(10);
    }
    success = !captureRequested;
    snprintf(savedName, sizeof(savedName), "%s", lastSavedFile);
  } else {
    // Jika browser tidak sedang membuka stream, ambil frame langsung
    camera_fb_t *fb = esp_camera_fb_get();
    if (fb) {
      success = saveFrameToSD(fb, label, savedName, sizeof(savedName));
      esp_camera_fb_return(fb);
    }
  }

  char json[128];
  snprintf(json, sizeof(json),
           "{\"status\":\"%s\",\"label\":\"%s\",\"file\":\"%s\",\"alert\":%d,"
           "\"drowsy\":%d,\"total\":%d}",
           success ? "ok" : "err", label, savedName, alertCounter,
           drowsyCounter, alertCounter + drowsyCounter);

  httpd_resp_set_type(req, "application/json");
  httpd_resp_set_hdr(req, "Access-Control-Allow-Origin", "*");
  return httpd_resp_send(req, json, strlen(json));
}

static esp_err_t burst_handler(httpd_req_t *req) {
  char buf[32];
  char label[16] = "alert";
  char count_str[8] = "5";

  if (httpd_req_get_url_query_str(req, buf, sizeof(buf)) == ESP_OK) {
    httpd_query_key_value(buf, "label", label, sizeof(label));
    httpd_query_key_value(buf, "count", count_str, sizeof(count_str));
  }

  int count = atoi(count_str);
  count = constrain(count, 1, 10);

  if (streamClientActive) {
    snprintf(reqLabel, sizeof(reqLabel), "%s", label);
    burstRemaining = count;
  } else {
    // Ambil beruntun manual
    for (int i = 0; i < count; i++) {
      directCaptureAndSave(label);
      delay(120);
    }
  }

  char json[64];
  snprintf(json, sizeof(json),
           "{\"status\":\"ok\",\"burst\":%d,\"label\":\"%s\"}", count, label);
  httpd_resp_set_type(req, "application/json");
  httpd_resp_set_hdr(req, "Access-Control-Allow-Origin", "*");
  return httpd_resp_send(req, json, strlen(json));
}

static esp_err_t status_handler(httpd_req_t *req) {
  int ldrVal = latestLdrVal;
  int duty = currentIrDuty;
  int irPct = (duty * 100) / 255;

  char json[192];
  snprintf(json, sizeof(json),
           "{\"alert\":%d,\"drowsy\":%d,\"total\":%d,\"ldr\":%d,\"irMode\":\"%"
           "s\",\"irDuty\":%d,\"irPct\":%d,\"sdMb\":%u}",
           alertCounter, drowsyCounter, alertCounter + drowsyCounter, ldrVal,
           autoIrMode ? "AUTO LDR" : "MANUAL", duty, irPct,
           (unsigned int)sdCardMb);

  httpd_resp_set_type(req, "application/json");
  httpd_resp_set_hdr(req, "Access-Control-Allow-Origin", "*");
  httpd_resp_set_hdr(req, "Cache-Control", "no-store");
  return httpd_resp_send(req, json, strlen(json));
}

static esp_err_t ir_handler(httpd_req_t *req) {
  char buf[96];
  char mode_str[16];
  char val_str[16];

  if (httpd_req_get_url_query_str(req, buf, sizeof(buf)) == ESP_OK) {
    bool hasMode =
        (httpd_query_key_value(buf, "mode", mode_str, sizeof(mode_str)) ==
         ESP_OK) ||
        (httpd_query_key_value(buf, "irmode", mode_str, sizeof(mode_str)) ==
         ESP_OK);
    if (hasMode) {
      if (strcmp(mode_str, "auto") == 0) {
        autoIrMode = true;
        Serial.printf("[IR WEB] Mode: AUTO LDR | LDR: %d | PWM: %d (%d%%)\n",
                      (int)latestLdrVal, (int)currentIrDuty,
                      ((int)currentIrDuty * 100) / 255);
        requestOledUpdate("IR: AUTO LDR");
      } else if (strcmp(mode_str, "manual") == 0) {
        autoIrMode = false;
        bool hasVal =
            (httpd_query_key_value(buf, "val", val_str, sizeof(val_str)) ==
             ESP_OK) ||
            (httpd_query_key_value(buf, "irval", val_str, sizeof(val_str)) ==
             ESP_OK);
        if (hasVal) {
          int duty = constrain(atoi(val_str), 0, 255);
          setIrDuty(duty);
        }
        int irPct = ((int)currentIrDuty * 100) / 255;
        Serial.printf("[IR WEB] Mode: MANUAL | PWM: %d (%d%%)\n",
                      (int)currentIrDuty, irPct);
        char oledMsg[24];
        snprintf(oledMsg, sizeof(oledMsg), "IR MANUAL: %d%%", irPct);
        requestOledUpdate(oledMsg);
      }
    }
  }

  int duty = currentIrDuty;
  int irPct = (duty * 100) / 255;
  char json[128];
  snprintf(json, sizeof(json),
           "{\"status\":\"ok\",\"ldr\":%d,\"irMode\":\"%s\",\"irDuty\":%d,"
           "\"irPct\":%d}",
           (int)latestLdrVal, autoIrMode ? "AUTO LDR" : "MANUAL", duty, irPct);

  httpd_resp_set_type(req, "application/json");
  httpd_resp_set_hdr(req, "Access-Control-Allow-Origin", "*");
  httpd_resp_set_hdr(req, "Cache-Control", "no-store");
  return httpd_resp_send(req, json, strlen(json));
}

// =========================================================================
// INISIALISASI WEB SERVER
// =========================================================================
void startWebServer() {
  // 1. Server Kontrol & Dashboard Web (Port 80 - Selaras dengan main.cpp)
  httpd_config_t config = HTTPD_DEFAULT_CONFIG();
  config.server_port = 80;
  config.ctrl_port = 32768;
  config.max_uri_handlers = 8;
  config.stack_size = 6144;
  config.lru_purge_enable = true;

  httpd_uri_t index_uri = {.uri = "/",
                           .method = HTTP_GET,
                           .handler = index_handler,
                           .user_ctx = NULL};
  httpd_uri_t capture_uri = {.uri = "/capture",
                             .method = HTTP_GET,
                             .handler = capture_handler,
                             .user_ctx = NULL};
  httpd_uri_t burst_uri = {.uri = "/burst",
                           .method = HTTP_GET,
                           .handler = burst_handler,
                           .user_ctx = NULL};
  httpd_uri_t status_uri = {.uri = "/status",
                            .method = HTTP_GET,
                            .handler = status_handler,
                            .user_ctx = NULL};
  httpd_uri_t ir_uri = {.uri = "/ir",
                        .method = HTTP_GET,
                        .handler = ir_handler,
                        .user_ctx = NULL};

  if (httpd_start(&camera_httpd, &config) == ESP_OK) {
    httpd_register_uri_handler(camera_httpd, &index_uri);
    httpd_register_uri_handler(camera_httpd, &capture_uri);
    httpd_register_uri_handler(camera_httpd, &burst_uri);
    httpd_register_uri_handler(camera_httpd, &status_uri);
    httpd_register_uri_handler(camera_httpd, &ir_uri);
    Serial.println(
        "[SERVER] Dashboard Server Port 80 AKTIF (Responsif Instan).");
  } else {
    Serial.println("[SERVER] Gagal memulai Dashboard Server Port 80!");
  }

  // 2. Server Live Streaming MJPEG Terpisah (Port 81)
  // Menjalankan stream di port 81 membebaskan Port 80 sehingga SEMUA TOMBOL
  // LANGSUNG RESPONSIF!
  httpd_config_t config_stream = HTTPD_DEFAULT_CONFIG();
  config_stream.server_port = 81;
  config_stream.ctrl_port = 32769;
  config_stream.max_open_sockets = 2;
  config_stream.max_uri_handlers = 2;
  config_stream.stack_size = 6144;
  config_stream.lru_purge_enable = true;
  config_stream.recv_wait_timeout = 10;
  config_stream.send_wait_timeout = 10;

  httpd_uri_t stream_uri = {.uri = "/stream",
                            .method = HTTP_GET,
                            .handler = stream_handler,
                            .user_ctx = NULL};

  if (httpd_start(&stream_httpd, &config_stream) == ESP_OK) {
    httpd_register_uri_handler(stream_httpd, &stream_uri);
    Serial.println("[SERVER] Video Stream Server Port 81 AKTIF.");
  } else {
    Serial.println("[SERVER] Gagal memulai Stream Server Port 81!");
  }
}

// =========================================================================
// STATUS SISTEM SERIAL MONITOR
// =========================================================================
void printStatus() {
  int ldrVal = latestLdrVal;
  Serial.println("\n--- STATUS DATASET COLLECTOR PRO (LIVE STREAM) ---");
  if (WiFi.status() == WL_CONNECTED) {
    Serial.printf("  Wi-Fi Terhubung (STA)  : %s (IP: http://%s)\n",
                  activeStaSSID, WiFi.localIP().toString().c_str());
  }
  Serial.printf("  Wi-Fi Hotspot (SoftAP) : %s (IP: http://%s)\n", AP_SSID,
                WiFi.softAPIP().toString().c_str());
  Serial.printf("  Mata Terbuka (Alert)   : %d foto\n", alertCounter);
  Serial.printf("  Mata Tertutup (Drowsy) : %d foto\n", drowsyCounter);
  Serial.printf("  Total Terkumpul        : %d foto\n",
                alertCounter + drowsyCounter);
  Serial.printf("  Sensor Cahaya LDR      : %d (Ambang Gelap: %d)\n", ldrVal,
                ldrThreshold);
  Serial.printf("  LED IR SFH 4715AS      : PWM %d (%d%%) [Mode: %s]\n",
                (int)currentIrDuty, ((int)currentIrDuty * 100) / 255,
                autoIrMode ? "AUTO LDR" : "MANUAL");
  Serial.printf("  Status Layar OLED      : %s (SDA:47, SCL:42 @ 400kHz)\n",
                oledReady ? "AKTIF" : "OFFLINE");
  Serial.printf("  Status Buzzer BC547    : SIAP (Pin 41)\n");
  if (sdReady) {
    Serial.printf("  Kapasitas MicroSD      : %u MB\n", (unsigned int)sdCardMb);
  } else {
    Serial.println("  MicroSD                : TIDAK TERPASANG");
  }
  Serial.printf("  Status Kamera OV7670   : %s (GRAYSCALE QVGA)\n",
                cameraReady ? "SIAP (OK)" : "ERROR");
  Serial.println("--------------------------------------------------\n");
}

// =========================================================================
// PANDUAN PENGGUNAAN KEYBOARD SERIAL MONITOR
// =========================================================================
void printHelp() {
  Serial.println("\n=======================================================");
  Serial.println("   PANDUAN KONTROL PENGAMBILAN DATASET (DUAL MODE)     ");
  Serial.println("=======================================================");
  Serial.println("  Cara 1 (Web Dashboard - Rekomendasi):");
  if (WiFi.status() == WL_CONNECTED) {
    Serial.printf("    Laptop satu WiFi dengan '%s' -> Buka: http://%s\n",
                  activeStaSSID, WiFi.localIP().toString().c_str());
  }
  Serial.printf("    Atau hubungkan ke Hotspot '%s' -> Buka: http://%s\n",
                AP_SSID, WiFi.softAPIP().toString().c_str());
  Serial.println(
      "    Anda bisa lihat live video wajah & klik tombol capture di layar!\n");
  Serial.println("  Cara 2 (Serial Monitor):");
  Serial.println("    '1' / 'a' + ENTER : Ambil 1 foto ALERT (Mata Terbuka)");
  Serial.println("    '2' / 'd' + ENTER : Ambil 1 foto DROWSY (Mata Tertutup)");
  Serial.println("    'b'       + ENTER : BURST Alert (5 foto cepat)");
  Serial.println("    'n'       + ENTER : BURST Drowsy (5 foto cepat)");
  Serial.println("    'i'       + ENTER : Toggle Mode IR");
  Serial.println("    's'       + ENTER : Cek Status Lengkap");
  Serial.println("=======================================================\n");
}

// =========================================================================
// FAST WI-FI SCANNER & NON-BLOCKING BACKGROUND RECONNECT (SELARAS main.cpp)
// =========================================================================
enum WifiBgState {
  WIFI_BG_SCANNING,
  WIFI_BG_CONNECTING,
  WIFI_BG_CONNECTED,
  WIFI_BG_IDLE
};

static WifiBgState wifiBgState = WIFI_BG_IDLE;
static int pendingNetIdx = -1;
static unsigned long wifiStateTimestamp = 0;

void initWiFiFast() {
  WiFi.persistent(false);
  WiFi.setAutoReconnect(true);
  WiFi.mode(WIFI_STA);
  WiFi.setSleep(false);
  WiFi.setTxPower(WIFI_POWER_19_5dBm);
  WiFi.disconnect(false, true);
  delay(20);

  Serial.print("[WIFI] Memindai jaringan sekitar secara cepat (Active Scan)... ");
  uint32_t tScan = millis();
  int n = WiFi.scanNetworks(false, false, false, 75);

  int matchedIdx = -1;
  int matchedChannel = 1;
  int bestRssi = -1000;

  if (n > 0) {
    for (int i = 0; i < n; i++) {
      String ssidFound = WiFi.SSID(i);
      int rssi = WiFi.RSSI(i);
      for (size_t k = 0; k < NUM_NETWORKS; k++) {
        if (ssidFound == KNOWN_NETWORKS[k].ssid && rssi > bestRssi) {
          matchedIdx = (int)k;
          matchedChannel = WiFi.channel(i);
          bestRssi = rssi;
        }
      }
    }
  }
  WiFi.scanDelete();
  Serial.printf("Selesai (%d jaringan, %lu ms)\n", (n > 0 ? n : 0),
                (unsigned long)(millis() - tScan));

  WiFi.mode(WIFI_AP_STA);
  WiFi.setSleep(false);
  WiFi.softAPConfig(IPAddress(192, 168, 4, 1), IPAddress(192, 168, 4, 1),
                    IPAddress(255, 255, 255, 0));
  WiFi.softAP(AP_SSID, AP_PASS, matchedChannel);

  if (matchedIdx != -1) {
    pendingNetIdx = matchedIdx;
    Serial.printf("[WIFI] Target ditemukan: '%s' (%d dBm, Ch %d) -> Menghubungkan...\n",
                  KNOWN_NETWORKS[matchedIdx].ssid, bestRssi, matchedChannel);
    WiFi.begin(KNOWN_NETWORKS[matchedIdx].ssid,
               KNOWN_NETWORKS[matchedIdx].pass, matchedChannel);
    wifiStateTimestamp = millis();
    wifiBgState = WIFI_BG_CONNECTING;
  } else {
    Serial.println("[WIFI] Hotspot belum terdeteksi saat boot, akan dipindai otomatis di background setiap 5 dtk.");
    wifiStateTimestamp = millis();
    wifiBgState = WIFI_BG_IDLE;
  }
}

void handleBackgroundWiFi() {
  switch (wifiBgState) {
  case WIFI_BG_SCANNING: {
    int n = WiFi.scanComplete();
    if (n >= 0) {
      int matchedIdx = -1;
      int matchedChannel = 1;
      int bestRssi = -1000;
      for (int i = 0; i < n; i++) {
        String ssidFound = WiFi.SSID(i);
        int rssi = WiFi.RSSI(i);
        for (size_t k = 0; k < NUM_NETWORKS; k++) {
          if (ssidFound == KNOWN_NETWORKS[k].ssid && rssi > bestRssi) {
            matchedIdx = (int)k;
            matchedChannel = WiFi.channel(i);
            bestRssi = rssi;
          }
        }
      }
      WiFi.scanDelete();

      if (matchedIdx != -1) {
        pendingNetIdx = matchedIdx;
        Serial.printf("[WIFI BG] Target ditemukan: '%s' (%d dBm, Ch %d). "
                      "Menghubungkan...\n",
                      KNOWN_NETWORKS[matchedIdx].ssid, bestRssi,
                      matchedChannel);
        if (WiFi.softAPgetStationNum() == 0) {
          WiFi.softAP(AP_SSID, AP_PASS, matchedChannel);
        }
        WiFi.begin(KNOWN_NETWORKS[matchedIdx].ssid,
                   KNOWN_NETWORKS[matchedIdx].pass, matchedChannel);
        wifiStateTimestamp = millis();
        wifiBgState = WIFI_BG_CONNECTING;
      } else {
        wifiStateTimestamp = millis();
        wifiBgState = WIFI_BG_IDLE;
      }
    } else if (n == WIFI_SCAN_FAILED) {
      WiFi.scanDelete();
      wifiStateTimestamp = millis();
      wifiBgState = WIFI_BG_IDLE;
    }
    break;
  }

  case WIFI_BG_CONNECTING: {
    if (WiFi.status() == WL_CONNECTED) {
      if (pendingNetIdx >= 0 && pendingNetIdx < (int)NUM_NETWORKS) {
        strncpy(activeStaSSID, KNOWN_NETWORKS[pendingNetIdx].ssid,
                sizeof(activeStaSSID) - 1);
      }
      Serial.printf(
          "\n[WIFI BG] SUKSES terhubung ke '%s'! IP: http://%s (Ch %d)\n",
          activeStaSSID, WiFi.localIP().toString().c_str(), WiFi.channel());
      requestOledUpdate("WIFI TERHUBUNG");
      beep(35);
      wifiBgState = WIFI_BG_CONNECTED;
    } else if (millis() - wifiStateTimestamp > 7500) {
      Serial.println("[WIFI BG] Waktu koneksi habis, tetap di mode SoftAP.");
      WiFi.disconnect(false, false);
      wifiStateTimestamp = millis();
      wifiBgState = WIFI_BG_IDLE;
    }
    break;
  }

  case WIFI_BG_CONNECTED: {
    if (WiFi.status() != WL_CONNECTED) {
      Serial.println("[WIFI BG] Koneksi Wi-Fi terputus, beralih ke SoftAP.");
      requestOledUpdate("WIFI TERPUTUS");
      wifiStateTimestamp = millis();
      wifiBgState = WIFI_BG_IDLE;
    }
    break;
  }

  case WIFI_BG_IDLE: {
    if (WiFi.status() == WL_CONNECTED) {
      requestOledUpdate("WIFI TERHUBUNG");
      wifiBgState = WIFI_BG_CONNECTED;
    } else if (millis() - wifiStateTimestamp >= 5000) {
      wifiStateTimestamp = millis();
      if (!streamClientActive && WiFi.softAPgetStationNum() == 0) {
        WiFi.scanNetworks(true, false, false, 80);
        wifiBgState = WIFI_BG_SCANNING;
      }
    }
    break;
  }
  }
}

// =========================================================================
// SETUP (SELARAS DENGAN main.cpp)
// =========================================================================
void setup() {
  Serial.begin(115200);
#if ARDUINO_USB_CDC_ON_BOOT
  Serial.setTxTimeoutMs(2); // Mencegah Serial.print memblokir saat memakai sumber daya eksternal tanpa underflow
#endif
  delay(20);

  uint32_t tBootStart = millis();

  Serial.println("\n\n=======================================================");
  Serial.println("   ESP32-S3 DATASET COLLECTOR PRO (INSTANT BOOT)       ");
  Serial.println("   OV7670 + MicroSD + OLED 0.96 + LDR + Buzzer + IR    ");
  Serial.println("=======================================================");

  // 1. Inisialisasi Kamera OV7670 (Alokasikan hardware timer & GDMA paling
  // awal)
  Serial.print("[BOOT 1/6] Menyiapkan Kamera OV7670...");
  uint32_t tCam = millis();
  cameraReady = initCamera();
  if (!cameraReady) {
    Serial.println("          [PERINGATAN] Kamera belum terdeteksi!");
  }
  Serial.printf(" Selesai (%u ms)\n", millis() - tCam);

  // 2. Inisialisasi Perangkat Tambahan (Buzzer, LDR, IR LED)
  Serial.print("[BOOT 2/6] Inisialisasi Buzzer, LDR, & IR LED...");
  uint32_t tPeriph = millis();
  initBuzzerAndLDR();
  checkLdrAndControlIr(); // Isi pembacaan LDR awal sebelum OLED & Web aktif
  Serial.printf(" OK (%u ms)\n", millis() - tPeriph);

  // 3. Inisialisasi OLED Display (SDA: 47, SCL: 42 @ 400 kHz)
  Serial.print("[BOOT 3/6] Memeriksa OLED I2C...");
  uint32_t tOled = millis();
  oledReady = initOLED();
  Serial.printf(" Selesai (%u ms)\n", millis() - tOled);

  // 4. Inisialisasi MicroSD Card
  Serial.print("[BOOT 4/6] Memeriksa MicroSD Card...");
  uint32_t tSd = millis();
  sdReady = initSDCard();
  if (!sdReady) {
    Serial.println(
        "          [INFO] MicroSD offline, sistem tetap beroperasi.");
  }
  Serial.printf(" Selesai (%u ms)\n", millis() - tSd);

  // 5. Pemindaian Wi-Fi Cepat + Aktivasi SoftAP & Koneksi Otomatis (Selaras main.cpp)
  Serial.println("[BOOT 5/6] Mengaktifkan Wi-Fi Fast Scanner & SoftAP...");
  uint32_t tWifi = millis();
  initWiFiFast();
  Serial.printf("[BOOT 5/6] Selesai (%u ms) -> SoftAP: http://%s\n",
                millis() - tWifi, WiFi.softAPIP().toString().c_str());

  // 6. Mulai Web Server
  Serial.print("[BOOT 6/6] Menjalankan Dual Web Server (Port 80 Dashboard, "
               "Port 81 Stream)...");
  startWebServer();
  Serial.println(" OK.");

  // Update tampilan OLED langsung
  updateOLED(sdReady && cameraReady ? "SISTEM SIAP" : "PERIKSA HARDWARE");

  if (sdReady && cameraReady) {
    beepSuccess();
  }

  uint32_t totalBoot = millis() - tBootStart;
  Serial.printf("\n>>> SISTEM SIAP 100%%! Total Waktu Booting: %u ms (%.2f "
                "detik) <<<\n\n",
                totalBoot, totalBoot / 1000.0f);

  printHelp();
  printStatus();
}

// =========================================================================
// LOOP: Menangani Background Wi-Fi, LDR, OLED 4 Hz, Serial Monitor, & Status
// =========================================================================
void loop() {
  // Tangani koneksi Wi-Fi (Hotspot HP / Router) secara non-blocking di background
  handleBackgroundWiFi();

  // Baca sensor LDR & kendali Auto IR setiap 250 ms (selaras dengan main.cpp)
  static unsigned long lastLdrCheck = 0;
  if (millis() - lastLdrCheck >= 250) {
    lastLdrCheck = millis();
    checkLdrAndControlIr();
  }

  // Refresh OLED berkala setiap 250 ms (4 Hz) atau seketika saat ada perubahan status
  refreshOledIfNeeded();

  // Pembacaan Perintah Serial Monitor (Alternatif Tombol Fisik/Keyboard)
  if (Serial.available()) {
    char cmd = Serial.read();

    if (cmd == '\r' || cmd == '\n' || cmd == ' ') {
      return;
    }

    while (Serial.available()) {
      char c = Serial.read();
      if (c != '\r' && c != '\n' && c != ' ') {
        cmd = c;
      }
    }

    switch (cmd) {
    case '1':
    case 'a':
    case 'A':
    case 'o':
    case 'O':
      Serial.println("[INPUT] Mengambil foto Mata Terbuka (Alert)...");
      if (streamClientActive) {
        snprintf(reqLabel, sizeof(reqLabel), "alert");
        captureRequested = true;
      } else {
        directCaptureAndSave("alert");
      }
      break;

    case '2':
    case 'd':
    case 'D':
    case 'c':
    case 'C':
      Serial.println("[INPUT] Mengambil foto Mata Tertutup (Drowsy)...");
      if (streamClientActive) {
        snprintf(reqLabel, sizeof(reqLabel), "drowsy");
        captureRequested = true;
      } else {
        directCaptureAndSave("drowsy");
      }
      break;

    case 'b':
    case 'B':
      Serial.println("[BURST] Mengambil 5 foto Mata Terbuka berturut-turut...");
      if (streamClientActive) {
        snprintf(reqLabel, sizeof(reqLabel), "alert");
        burstRemaining = 5;
      } else {
        for (int i = 0; i < 5; i++) {
          directCaptureAndSave("alert");
          delay(120);
        }
      }
      break;

    case 'n':
    case 'N':
      Serial.println(
          "[BURST] Mengambil 5 foto Mata Tertutup berturut-turut...");
      if (streamClientActive) {
        snprintf(reqLabel, sizeof(reqLabel), "drowsy");
        burstRemaining = 5;
      } else {
        for (int i = 0; i < 5; i++) {
          directCaptureAndSave("drowsy");
          delay(120);
        }
      }
      break;

    case 'i':
    case 'I':
      if (autoIrMode) {
        autoIrMode = false;
        setIrDuty(64);
      } else if (currentIrDuty == 64) {
        setIrDuty(128);
      } else if (currentIrDuty == 128) {
        setIrDuty(255);
      } else if (currentIrDuty == 255) {
        setIrDuty(0);
      } else {
        autoIrMode = true;
      }
      beep(30);
      Serial.printf("[IR TOGGLE] Mode: %s | PWM: %d (%d%%)\n",
                    autoIrMode ? "AUTO LDR" : "MANUAL", (int)currentIrDuty,
                    ((int)currentIrDuty * 100) / 255);
      requestOledUpdate(autoIrMode ? "IR: AUTO LDR" : "IR: MANUAL SET");
      break;

    case 's':
    case 'S':
      printStatus();
      requestOledUpdate("STATUS DIPERBARUI");
      break;

    case 'h':
    case 'H':
    case '?':
      printHelp();
      break;

    default:
      Serial.printf("[INFO] Perintah '%c' tidak dikenal. Ketik '1' (Alert), "
                    "'2' (Drowsy), 'b', 'n', 'i', atau 's'.\n",
                    cmd);
      break;
    }
  }

  // Selaras dengan main.cpp agar radio Wi-Fi & HTTP server responsif
  if (wifiBgState == WIFI_BG_SCANNING || wifiBgState == WIFI_BG_CONNECTING) {
    vTaskDelay(pdMS_TO_TICKS(15));
  } else {
    vTaskDelay(pdMS_TO_TICKS(5));
  }
}
