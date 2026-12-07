#include <Arduino.h>
#include <WiFi.h>
#include "esp_camera.h"
#include "esp_http_server.h"

// =========================================================================
// FIRMWARE: PENGUJIAN KAMERA OV7670 + PENGUJIAN PENCAHAYAAN LED IR (SFH 4715AS)
// =========================================================================

// Konfigurasi Wi-Fi Access Point (Hotspot ESP32-S3)
const char *WIFI_SSID = "ESP32S3-OV7670-Live";
const char *WIFI_PASS = "12345678";

// Konfigurasi Pin PWM LED IR (SFH 4715AS)
const int PIN_PWM_IR = 48;
const int PWM_FREQ   = 5000;
const int PWM_RES    = 8;
int currentIrDuty     = 64; // Default 25% (PWM 64) - Optimal, terang tanpa overexposure/panas
int currentQuality   = 80; // Kualitas kompresi software JPEG (80 = gradasi halus bebas posterisasi)


// Pemetaan Pin Kamera OV7670 ke ESP32-S3 (Kabel Jumper Manual)
#define PWDN_GPIO_NUM    -1  // Dihubungkan ke GND
#define RESET_GPIO_NUM   -1  // Dihubungkan ke 3.3V
#define XCLK_GPIO_NUM    15
#define SIOD_GPIO_NUM     4  // SDA (SCCB)
#define SIOC_GPIO_NUM     5  // SCL (SCCB)

#define Y9_GPIO_NUM      18  // D7
#define Y8_GPIO_NUM      12  // D6
#define Y7_GPIO_NUM      10  // D5
#define Y6_GPIO_NUM       8  // D4
#define Y5_GPIO_NUM       9  // D3
#define Y4_GPIO_NUM      11  // D2
#define Y3_GPIO_NUM      17  // D1
#define Y2_GPIO_NUM      16  // D0

#define VSYNC_GPIO_NUM    6
#define HREF_GPIO_NUM     7
#define PCLK_GPIO_NUM    13

// HTTP Server
httpd_handle_t stream_httpd = NULL;
bool cameraReady = false;

#define PART_BOUNDARY "123456789000000000000987654321"
static const char *_STREAM_CONTENT_TYPE = "multipart/x-mixed-replace;boundary=" PART_BOUNDARY;
static const char *_STREAM_BOUNDARY = "\r\n--" PART_BOUNDARY "\r\n";
static const char *_STREAM_PART = "Content-Type: image/jpeg\r\nContent-Length: %u\r\n\r\n";

// HTML Web Dashboard (Dark Theme Modern, Interaktif, HUD Kontrol IR, Tuning Sensor & Rotasi)
const char INDEX_HTML[] PROGMEM = R"rawliteral(
<!DOCTYPE html>
<html lang="id">
<head>
  <meta charset="UTF-8">
  <meta name="viewport" content="width=device-width, initial-scale=1.0">
  <title>OV7670 + IR LED Live Test</title>
  <style>
    :root {
      --bg: #0b0f19;
      --card: #151b2b;
      --card-alt: #1c2438;
      --border: rgba(255, 255, 255, 0.09);
      --accent: #00e5ff;
      --accent-glow: rgba(0, 229, 255, 0.25);
      --ir-color: #f43f5e;
      --ir-glow: rgba(244, 63, 94, 0.25);
      --text: #f0f4fc;
      --text-muted: #8a99ad;
      --green: #10b981;
    }
    * { box-sizing: border-box; margin: 0; padding: 0; font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, sans-serif; }
    body {
      background: var(--bg);
      color: var(--text);
      display: flex;
      flex-direction: column;
      align-items: center;
      min-height: 100vh;
      padding: 1.5rem 1rem;
    }
    .header { text-align: center; margin-bottom: 1.2rem; }
    .header h1 {
      font-size: 1.6rem;
      font-weight: 800;
      background: linear-gradient(135deg, #00e5ff, #f43f5e);
      -webkit-background-clip: text;
      -webkit-text-fill-color: transparent;
      margin-bottom: 0.3rem;
    }
    .header p { color: var(--text-muted); font-size: 0.85rem; }
    
    .container {
      max-width: 680px;
      width: 100%;
      display: flex;
      flex-direction: column;
      gap: 1.2rem;
    }
    
    .card {
      background: var(--card);
      border: 1px solid var(--border);
      border-radius: 16px;
      overflow: hidden;
      box-shadow: 0 20px 40px rgba(0,0,0,0.4);
    }
    
    .stream-viewport {
      position: relative;
      background: #000;
      width: 100%;
      height: 380px;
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
      /* Filter CSS kontras & grayscale dihapus agar gradasi alami asli sensor tidak terdistorsi */
      transition: transform 0.2s ease;
      transform-origin: center center;
    }
    
    .badge {
      position: absolute;
      top: 12px;
      left: 12px;
      background: rgba(16, 185, 129, 0.2);
      border: 1px solid var(--green);
      color: #6ee7b7;
      padding: 4px 10px;
      border-radius: 20px;
      font-size: 0.75rem;
      font-weight: 700;
      display: flex;
      align-items: center;
      gap: 6px;
      backdrop-filter: blur(8px);
      z-index: 5;
    }
    .dot {
      width: 7px; height: 7px; border-radius: 50%; background: var(--green);
      animation: pulse 1.5s infinite;
    }
    @keyframes pulse {
      0%, 100% { opacity: 1; transform: scale(1); }
      50% { opacity: 0.4; transform: scale(0.85); }
    }
    
    .stats-bar {
      display: flex;
      justify-content: space-around;
      padding: 0.9rem;
      border-top: 1px solid var(--border);
      background: rgba(255, 255, 255, 0.02);
    }
    .stat-item { text-align: center; }
    .stat-val { font-size: 1.05rem; font-weight: 800; color: var(--accent); }
    .stat-label { font-size: 0.7rem; color: var(--text-muted); margin-top: 2px; text-transform: uppercase; }

    /* Control Panels */
    .panel {
      padding: 1.1rem;
      display: flex;
      flex-direction: column;
      gap: 0.9rem;
    }
    .panel-title {
      font-size: 0.9rem;
      font-weight: 700;
      display: flex;
      align-items: center;
      gap: 8px;
    }
    .panel-title.ir { color: var(--ir-color); }
    .panel-title.cam { color: var(--accent); }
    
    .btn-group {
      display: flex;
      flex-wrap: wrap;
      gap: 8px;
    }
    .btn {
      background: rgba(255, 255, 255, 0.06);
      border: 1px solid var(--border);
      color: var(--text);
      padding: 7px 14px;
      border-radius: 8px;
      font-size: 0.8rem;
      font-weight: 600;
      cursor: pointer;
      transition: all 0.15s ease;
      flex: 1;
      min-width: 80px;
      text-align: center;
    }
    .btn:hover { background: rgba(255, 255, 255, 0.12); }
    .btn.active {
      background: var(--accent);
      color: #000;
      border-color: var(--accent);
      font-weight: 700;
    }
    .btn.active-ir {
      background: var(--ir-color);
      color: #fff;
      border-color: var(--ir-color);
      font-weight: 700;
      box-shadow: 0 0 12px var(--ir-glow);
    }
    
    .slider-row {
      display: flex;
      align-items: center;
      gap: 12px;
    }
    .slider {
      flex: 1;
      height: 6px;
      border-radius: 3px;
      background: rgba(255, 255, 255, 0.1);
      outline: none;
      -webkit-appearance: none;
      accent-color: var(--ir-color);
    }
    .slider-val {
      font-size: 0.9rem;
      font-weight: 700;
      color: var(--ir-color);
      min-width: 60px;
      text-align: right;
    }

    .info-card {
      background: rgba(255, 255, 255, 0.03);
      border: 1px solid var(--border);
      border-radius: 12px;
      padding: 1rem;
      font-size: 0.8rem;
      color: var(--text-muted);
      line-height: 1.5;
    }
    .info-card b { color: var(--text); }
  </style>
</head>
<body>
  <div class="header">
    <h1>OV7670 Camera & IR LED Test</h1>
    <p>Pengujian Real-Time Respon Kamera terhadap Iluminasi Inframerah</p>
  </div>

  <div class="container">
    <!-- Card Stream -->
    <div class="card">
      <div class="stream-viewport">
        <div class="badge"><span class="dot"></span> LIVE STREAM</div>
        <img id="liveStream" class="stream-img" src="/stream" alt="Live Stream">
      </div>
      <div class="stats-bar">
        <div class="stat-item">
          <div class="stat-val" id="resText">QVGA (320x240)</div>
          <div class="stat-label">Format: Grayscale 8-bit</div>
        </div>
        <div class="stat-item">
          <div class="stat-val" id="rotText">0° (Asli)</div>
          <div class="stat-label">Orientasi</div>
        </div>
        <div class="stat-item">
          <div class="stat-val" id="irStatusText">25% (PWM 64)</div>
          <div class="stat-label">LED IR (Pin 48)</div>
        </div>
      </div>
    </div>

    <!-- Panel Kontrol Parameter Sensor Kamera (Tuning Halus Kecerahan & Kontras) -->
    <div class="card panel">
      <div class="panel-title cam">⚙️ Penyetelan Sensor Kamera (Real-Time)</div>
      
      <div style="display:flex; flex-direction:column; gap:6px;">
        <span style="font-size:0.75rem; color:var(--text-muted);">Kecerahan Sensor (Brightness):</span>
        <div class="btn-group">
          <button class="btn" id="btnBr-2" onclick="setCamParam('brightness', -2)">-2</button>
          <button class="btn" id="btnBr-1" onclick="setCamParam('brightness', -1)">-1</button>
          <button class="btn active" id="btnBr0" onclick="setCamParam('brightness', 0)">0 (Normal)</button>
          <button class="btn" id="btnBr1" onclick="setCamParam('brightness', 1)">+1</button>
          <button class="btn" id="btnBr2" onclick="setCamParam('brightness', 2)">+2</button>
        </div>
      </div>

      <div style="display:flex; flex-direction:column; gap:6px;">
        <span style="font-size:0.75rem; color:var(--text-muted);">Kontras Sensor (Contrast):</span>
        <div class="btn-group">
          <button class="btn" id="btnCt-2" onclick="setCamParam('contrast', -2)">-2 (Lembut)</button>
          <button class="btn" id="btnCt-1" onclick="setCamParam('contrast', -1)">-1</button>
          <button class="btn active" id="btnCt0" onclick="setCamParam('contrast', 0)">0 (Normal)</button>
          <button class="btn" id="btnCt1" onclick="setCamParam('contrast', 1)">+1</button>
          <button class="btn" id="btnCt2" onclick="setCamParam('contrast', 2)">+2 (Tegas)</button>
        </div>
      </div>

      <div style="display:flex; flex-direction:column; gap:6px;">
        <span style="font-size:0.75rem; color:var(--text-muted);">Kualitas Kompresi Stream (Kehalusan Gradasi):</span>
        <div class="btn-group">
          <button class="btn" id="btnQ60" onclick="setCamParam('quality', 60)">60 (Cepat)</button>
          <button class="btn active" id="btnQ80" onclick="setCamParam('quality', 80)">80 (Halus)</button>
          <button class="btn" id="btnQ95" onclick="setCamParam('quality', 95)">95 (Tinggi)</button>
        </div>
      </div>
    </div>

    <!-- Panel Kontrol Rotasi & Filter Kamera -->
    <div class="card panel">
      <div class="panel-title cam">📐 Orientasi Gambar & Tampilan</div>
      <div class="btn-group">
        <button class="btn active" id="btnRot0" onclick="setRotation(0)">0° (Asli)</button>
        <button class="btn" id="btnRot90" onclick="setRotation(90)">90°</button>
        <button class="btn" id="btnRot180" onclick="setRotation(180)">180°</button>
        <button class="btn" id="btnRot270" onclick="setRotation(270)">270°</button>
        <button class="btn" id="btnMirror" onclick="toggleMirror()">⇋ Cermin</button>
      </div>
    </div>

    <!-- Panel Kontrol Iluminasi LED IR -->
    <div class="card panel">
      <div class="panel-title ir">🔴 Kontrol Iluminasi LED IR SFH 4715AS (Pin 48)</div>
      <div class="btn-group">
        <button class="btn" id="btnIr0" onclick="setIr(0)">Mati (0%)</button>
        <button class="btn active-ir" id="btnIr64" onclick="setIr(64)">Redup (25%)</button>
        <button class="btn" id="btnIr128" onclick="setIr(128)">Sedang (50%)</button>
        <button class="btn" id="btnIr192" onclick="setIr(192)">Terang (75%)</button>
        <button class="btn" id="btnIr255" onclick="setIr(255)">Maks (100%)</button>
      </div>
      <div class="slider-row">
        <span style="font-size:0.75rem; color:var(--text-muted);">PWM Manual:</span>
        <input type="range" class="slider" id="irSlider" min="0" max="255" value="64" oninput="onIrSlider(this.value)">
        <span class="slider-val" id="sliderVal">64 (25%)</span>
      </div>
    </div>

    <!-- Petunjuk Uji Coba IR -->
    <div class="info-card">
      <b>💡 Cara Mengetahui Apakah Kamera Menerima Cahaya IR:</b><br>
      1. Redupkan atau matikan lampu ruangan sekitar Anda.<br>
      2. Tekan tombol <b>Terang (75%)</b> atau <b>Maks (100%)</b> pada panel LED IR di atas.<br>
      3. Arahkan LED IR ke wajah Anda atau langsung ke arah lensa kamera:<br>
         - <b>Jika kamera sensitif terhadap IR (No IR-Cut):</b> Wajah/mata Anda akan seketika terlihat terang benderang di kegelapan, dan lampu LED IR akan berpendar putih cerah di kamera.<br>
         - <b>Jika kamera memiliki filter IR-Cut:</b> Gambar akan tetap gelap atau LED hanya terlihat titik ungu sangat redup.
    </div>
  </div>

  <script>
    let currentRot = 0;
    let isMirrored = false;
    const img = document.getElementById('liveStream');
    const rotText = document.getElementById('rotText');
    const irStatusText = document.getElementById('irStatusText');
    const sliderVal = document.getElementById('sliderVal');
    const irSlider = document.getElementById('irSlider');

    // Terapkan rotasi default 0 derajat (Asli) & IR 25% (PWM 64)
    applyTransform();
    updateIrUI(64);

    function setRotation(deg) {
      currentRot = deg;
      document.querySelectorAll('.panel .cam ~ .btn-group .btn').forEach(b => b.classList.remove('active'));
      if (deg === 0) document.getElementById('btnRot0').classList.add('active');
      else if (deg === 90) document.getElementById('btnRot90').classList.add('active');
      else if (deg === 180) document.getElementById('btnRot180').classList.add('active');
      else if (deg === 270) document.getElementById('btnRot270').classList.add('active');
      rotText.textContent = deg + '°' + (deg === 0 ? ' (Asli)' : '');
      applyTransform();
    }

    function toggleMirror() {
      isMirrored = !isMirrored;
      const btn = document.getElementById('btnMirror');
      if (isMirrored) btn.classList.add('active');
      else btn.classList.remove('active');
      applyTransform();
    }

    function applyTransform() {
      let t = `rotate(${currentRot}deg)`;
      if (isMirrored) t += ` scaleX(-1)`;
      img.style.transform = t;
    }

    function setIr(val) {
      val = parseInt(val);
      irSlider.value = val;
      updateIrUI(val);
      fetch('/ir?val=' + val);
    }

    function onIrSlider(val) {
      val = parseInt(val);
      updateIrUI(val);
      fetch('/ir?val=' + val);
    }

    function updateIrUI(val) {
      const pct = Math.round((val / 255) * 100);
      sliderVal.textContent = `${val} (${pct}%)`;
      irStatusText.textContent = `${pct}% (PWM ${val})`;

      document.querySelectorAll('[id^="btnIr"]').forEach(b => b.classList.remove('active-ir'));
      if (val === 0) document.getElementById('btnIr0').classList.add('active-ir');
      else if (val === 64) document.getElementById('btnIr64').classList.add('active-ir');
      else if (val === 128) document.getElementById('btnIr128').classList.add('active-ir');
      else if (val === 192) document.getElementById('btnIr192').classList.add('active-ir');
      else if (val === 255) document.getElementById('btnIr255').classList.add('active-ir');
    }

    function setCamParam(param, val) {
      if (param === 'brightness') {
        document.querySelectorAll('[id^="btnBr"]').forEach(b => b.classList.remove('active'));
        const el = document.getElementById('btnBr' + val);
        if (el) el.classList.add('active');
      } else if (param === 'contrast') {
        document.querySelectorAll('[id^="btnCt"]').forEach(b => b.classList.remove('active'));
        const el = document.getElementById('btnCt' + val);
        if (el) el.classList.add('active');
      } else if (param === 'quality') {
        document.querySelectorAll('[id^="btnQ"]').forEach(b => b.classList.remove('active'));
        const el = document.getElementById('btnQ' + val);
        if (el) el.classList.add('active');
      }
      fetch(`/sensor?var=${param}&val=${val}`);
    }
  </script>
</body>
</html>
)rawliteral";

// =========================================================================
// HANDLER HTTP: HALAMAN WEB UTAMA
// =========================================================================
static esp_err_t index_handler(httpd_req_t *req) {
  httpd_resp_set_type(req, "text/html");
  return httpd_resp_send(req, INDEX_HTML, strlen(INDEX_HTML));
}

// =========================================================================
// HANDLER HTTP: KONTROL PWM LED IR REAL-TIME
// =========================================================================
static esp_err_t ir_handler(httpd_req_t *req) {
  char buf[32];
  char val_str[16];

  if (httpd_req_get_url_query_str(req, buf, sizeof(buf)) == ESP_OK) {
    if (httpd_query_key_value(buf, "val", val_str, sizeof(val_str)) == ESP_OK) {
      int duty = atoi(val_str);
      duty = constrain(duty, 0, 255);
      currentIrDuty = duty;
      analogWrite(PIN_PWM_IR, duty);
      Serial.printf("[IR LED] Intensitas PWM diubah ke: %d (%d%%)\n", duty, (duty * 100) / 255);
    }
  }

  httpd_resp_set_type(req, "application/json");
  httpd_resp_set_hdr(req, "Access-Control-Allow-Origin", "*");
  return httpd_resp_send(req, "{\"status\":\"ok\"}", 15);
}

// =========================================================================
// HANDLER HTTP: KONTROL PARAMETER SENSOR KAMERA REAL-TIME
// =========================================================================
static esp_err_t sensor_handler(httpd_req_t *req) {
  char buf[64];
  char var_str[32];
  char val_str[16];

  if (httpd_req_get_url_query_str(req, buf, sizeof(buf)) == ESP_OK) {
    if (httpd_query_key_value(buf, "var", var_str, sizeof(var_str)) == ESP_OK &&
        httpd_query_key_value(buf, "val", val_str, sizeof(val_str)) == ESP_OK) {
      int val = atoi(val_str);
      sensor_t *s = esp_camera_sensor_get();
      if (s) {
        if (strcmp(var_str, "brightness") == 0 && s->set_brightness) {
          s->set_brightness(s, constrain(val, -2, 2));
          Serial.printf("[SENSOR] Brightness diubah ke: %d\n", val);
        } else if (strcmp(var_str, "contrast") == 0 && s->set_contrast) {
          s->set_contrast(s, constrain(val, -2, 2));
          Serial.printf("[SENSOR] Contrast diubah ke: %d\n", val);
        } else if (strcmp(var_str, "quality") == 0) {
          currentQuality = constrain(val, 20, 100);
          Serial.printf("[SENSOR] Software JPEG Quality diubah ke: %d\n", currentQuality);
        }
      }
    }
  }

  httpd_resp_set_type(req, "application/json");
  httpd_resp_set_hdr(req, "Access-Control-Allow-Origin", "*");
  return httpd_resp_send(req, "{\"status\":\"ok\"}", 15);
}

// =========================================================================
// HANDLER HTTP: STREAMING VIDEO MJPEG REAL-TIME (GRAYSCALE MURNI)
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
  if (res != ESP_OK) return res;

  httpd_resp_set_hdr(req, "Access-Control-Allow-Origin", "*");
  httpd_resp_set_hdr(req, "Cache-Control", "no-cache, no-store, must-revalidate");
  httpd_resp_set_hdr(req, "Pragma", "no-cache");

  while (true) {
    fb = esp_camera_fb_get();
    if (!fb) {
      vTaskDelay(pdMS_TO_TICKS(15));
      continue;
    }

    uint8_t *jpg_buf = NULL;
    size_t jpg_len = 0;

    if (fb->format == PIXFORMAT_JPEG) {
      jpg_buf = fb->buf;
      jpg_len = fb->len;
    } else {
      // Kompresi JPEG software: Kualitas tinggi (currentQuality = 80) menghasilkan gradasi kulit halus bebas posterisasi
      bool ok = frame2jpg(fb, currentQuality, &jpg_buf, &jpg_len);
      if (!ok) {
        esp_camera_fb_return(fb);
        vTaskDelay(pdMS_TO_TICKS(15));
        continue;
      }
    }

    res = httpd_resp_send_chunk(req, _STREAM_BOUNDARY, strlen(_STREAM_BOUNDARY));
    if (res == ESP_OK) {
      size_t hlen = snprintf(part_buf, sizeof(part_buf), _STREAM_PART, (unsigned int)jpg_len);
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
      Serial.printf("[STREAM] Klien terputus / buffer kirim selesai (res: 0x%x)\n", res);
      break;
    }

    vTaskDelay(pdMS_TO_TICKS(15));
  }

  httpd_resp_send_chunk(req, NULL, 0);
  return res;
}

// =========================================================================
// INISIALISASI WEB SERVER
// =========================================================================
void startWebServer() {
  httpd_config_t config = HTTPD_DEFAULT_CONFIG();
  config.server_port = 80;
  config.ctrl_port = 32768;
  config.max_open_sockets = 4;
  config.max_uri_handlers = 8;
  config.stack_size = 8192;
  config.lru_purge_enable = true;
  config.recv_wait_timeout = 10;
  config.send_wait_timeout = 10;

  httpd_uri_t index_uri = {
    .uri = "/",
    .method = HTTP_GET,
    .handler = index_handler,
    .user_ctx = NULL
  };

  httpd_uri_t stream_uri = {
    .uri = "/stream",
    .method = HTTP_GET,
    .handler = stream_handler,
    .user_ctx = NULL
  };

  httpd_uri_t ir_uri = {
    .uri = "/ir",
    .method = HTTP_GET,
    .handler = ir_handler,
    .user_ctx = NULL
  };

  httpd_uri_t sensor_uri = {
    .uri = "/sensor",
    .method = HTTP_GET,
    .handler = sensor_handler,
    .user_ctx = NULL
  };

  if (httpd_start(&stream_httpd, &config) == ESP_OK) {
    httpd_register_uri_handler(stream_httpd, &index_uri);
    httpd_register_uri_handler(stream_httpd, &stream_uri);
    httpd_register_uri_handler(stream_httpd, &ir_uri);
    httpd_register_uri_handler(stream_httpd, &sensor_uri);
    Serial.println("[SERVER] Web Server port 80 aktif (Endpoints: /, /stream, /ir, /sensor).");
  } else {
    Serial.println("[SERVER] Gagal memulai Web Server!");
  }
}

// =========================================================================
// INISIALISASI KAMERA OV7670
// =========================================================================
bool initOV7670Camera() {
  Serial.println("[KAMERA] Memulai inisialisasi pin OV7670...");

  camera_config_t config;
  config.ledc_channel = LEDC_CHANNEL_0;
  config.ledc_timer   = LEDC_TIMER_0;
  config.pin_d0       = Y2_GPIO_NUM;
  config.pin_d1       = Y3_GPIO_NUM;
  config.pin_d2       = Y4_GPIO_NUM;
  config.pin_d3       = Y5_GPIO_NUM;
  config.pin_d4       = Y6_GPIO_NUM;
  config.pin_d5       = Y7_GPIO_NUM;
  config.pin_d6       = Y8_GPIO_NUM;
  config.pin_d7       = Y9_GPIO_NUM;
  config.pin_xclk     = XCLK_GPIO_NUM;
  config.pin_pclk     = PCLK_GPIO_NUM;
  config.pin_vsync    = VSYNC_GPIO_NUM;
  config.pin_href     = HREF_GPIO_NUM;
  config.pin_sccb_sda = SIOD_GPIO_NUM;
  config.pin_sccb_scl = SIOC_GPIO_NUM;
  config.pin_pwdn     = PWDN_GPIO_NUM;
  config.pin_reset    = RESET_GPIO_NUM;

  // 8 MHz: Frekuensi ideal mencegah DMA overflow pada kabel jumper
  config.xclk_freq_hz = 8000000;

  // FORMAT: Gunakan PIXFORMAT_GRAYSCALE murni (1 byte per piksel)
  // Menghilangkan kerusakan matriks warna RGB565 & masalah byte-swapping pada DMA
  config.pixel_format = PIXFORMAT_GRAYSCALE;
  config.frame_size   = FRAMESIZE_QVGA; // 320 x 240

  if (psramFound()) {
    Serial.printf("[PSRAM] Terdeteksi %d MB PSRAM. Menggunakan PSRAM untuk buffer.\n", ESP.getPsramSize() / (1024 * 1024));
    config.fb_count    = 2;
    config.fb_location = CAMERA_FB_IN_PSRAM;
    config.grab_mode   = CAMERA_GRAB_LATEST;
  } else {
    Serial.println("[DRAM] PSRAM tidak terdeteksi. Menggunakan DRAM internal (QQVGA).");
    config.frame_size  = FRAMESIZE_QQVGA;
    config.fb_count    = 1;
    config.fb_location = CAMERA_FB_IN_DRAM;
    config.grab_mode   = CAMERA_GRAB_WHEN_EMPTY;
  }

  esp_err_t err = esp_camera_init(&config);
  if (err != ESP_OK) {
    Serial.printf("[KAMERA] Inisialisasi GRAYSCALE belum berhasil (0x%x). Mencoba fallback YUV422...\n", err);
    config.pixel_format = PIXFORMAT_YUV422;
    err = esp_camera_init(&config);
  }

  if (err != ESP_OK) {
    Serial.printf("[KAMERA] Inisialisasi GAGAL, kode error: 0x%x\n", err);
    return false;
  }

  Serial.println("[KAMERA] Inisialisasi Hardware BERHASIL!");

  sensor_t *s = esp_camera_sensor_get();
  if (s != NULL) {
    Serial.printf("[KAMERA] Sensor terdeteksi, PID: 0x%02x\n", s->id.PID);
    // Nonaktifkan filter efek khusus agar kurva respons sensor alami (tidak posterize)
    if (s->set_special_effect != NULL) {
      s->set_special_effect(s, 0); // 0 = No Effect (Gradasi asli sensor)
    }
    // Optimalkan parameter sensor agar gradasi halus dan tidak blown out
    if (s->set_brightness)    s->set_brightness(s, 0);       // -2 to 2 (0 = netral)
    if (s->set_contrast)      s->set_contrast(s, 0);         // -2 to 2 (0 = netral)
    if (s->set_saturation)    s->set_saturation(s, 0);       // Netral
    if (s->set_whitebal)      s->set_whitebal(s, 1);         // Auto White Balance aktif
    if (s->set_awb_gain)      s->set_awb_gain(s, 1);         // AWB gain aktif
    if (s->set_exposure_ctrl) s->set_exposure_ctrl(s, 1);    // Auto Exposure aktif
    if (s->set_gain_ctrl)     s->set_gain_ctrl(s, 1);        // Auto Gain aktif
    if (s->set_raw_gma)       s->set_raw_gma(s, 1);          // Gamma curve aktif untuk gradasi lembut
    Serial.println("[KAMERA] Parameter sensor dioptimalkan untuk gradasi halus.");
  }

  return true;
}

// =========================================================================
// SETUP: Wi-Fi AKTIF PERTAMA KALI & INISIALISASI PIN PWM LED IR
// =========================================================================
void setup() {
  Serial.begin(115200);
  delay(1000);

  Serial.println("\n==============================================");
  Serial.println("  ESP32-S3 OV7670 + IR LED TESTING SERVER     ");
  Serial.println("==============================================");

  // 1. Inisialisasi Pin PWM LED IR (SFH 4715AS) - Default 25% (PWM 64)
  Serial.println("[IR LED] Menginisialisasi Pin 48 PWM (Default 25% / PWM 64 - Optimal & Dingin)...");
  pinMode(PIN_PWM_IR, OUTPUT);
  analogWriteFrequency(PWM_FREQ);
  analogWriteResolution(PWM_RES);
  analogWrite(PIN_PWM_IR, currentIrDuty);
  Serial.printf("[IR LED] Status awal: PWM %d (25%% - Terang optimal tanpa overexposure).\n", currentIrDuty);

  // 2. HIDUPKAN WI-FI ACCESS POINT
  Serial.println("[WIFI] Mengaktifkan Wi-Fi Hotspot...");
  WiFi.mode(WIFI_AP);
  WiFi.setSleep(false); // Nonaktifkan sleep mode radio Wi-Fi agar koneksi streaming stabil & tidak terputus
  IPAddress local_ip(192, 168, 4, 1);
  IPAddress gateway(192, 168, 4, 1);
  IPAddress subnet(255, 255, 255, 0);
  WiFi.softAPConfig(local_ip, gateway, subnet);
  bool apSuccess = WiFi.softAP(WIFI_SSID, WIFI_PASS);

  IPAddress IP = WiFi.softAPIP();
  if (apSuccess) {
    Serial.println("[WIFI] Wi-Fi Hotspot BERHASIL AKTIF!");
    Serial.printf("  >> SSID     : %s\n", WIFI_SSID);
    Serial.printf("  >> Password : %s\n", WIFI_PASS);
    Serial.printf("  >> Web URL  : http://%s\n", IP.toString().c_str());
  } else {
    Serial.println("[WIFI] GAGAL memulai Wi-Fi AP!");
  }

  // 3. Mulai Web Server
  startWebServer();

  // 4. Inisialisasi Kamera
  cameraReady = initOV7670Camera();
  if (cameraReady) {
    Serial.println("[SISTEM] Kamera & Web Server SIAP DIGUNAKAN!");
  } else {
    Serial.println("[SISTEM] Perhatian: Kamera gagal terhubung, namun Wi-Fi & Web tetap aktif.");
  }

  Serial.println("\n>>> BUKA BROWSER DI LAPTOP / HP ANDA <<<");
  Serial.printf(">>> Hubungkan ke Wi-Fi '%s' lalu buka: http://%s <<<\n\n", WIFI_SSID, IP.toString().c_str());
}

// =========================================================================
// LOOP: Monitoring Status
// =========================================================================
void loop() {
  static unsigned long lastLog = 0;
  if (millis() - lastLog > 5000) {
    lastLog = millis();
    int clients = WiFi.softAPgetStationNum();
    Serial.printf("[STATUS] Wi-Fi: %s | Klien: %d | Kamera: %s | LED IR: %d PWM (%d%%) | Web: http://%s\n",
                  WIFI_SSID, clients, cameraReady ? "AKTIF" : "OFFLINE", currentIrDuty, (currentIrDuty * 100) / 255, WiFi.softAPIP().toString().c_str());
  }
  delay(20);
}
