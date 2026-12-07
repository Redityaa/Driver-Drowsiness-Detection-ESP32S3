#include <Arduino.h>
#include <WiFi.h>
#include "esp_camera.h"
#include "esp_http_server.h"
#include "camera_pins.h"

// =========================================================================
// FIRMWARE 3: LIVE STREAM & DEVICE POSITIONING ALIGNMENT (PRO HUD)
// Didedikasikan khusus untuk kalibrasi visual peletakan alat pada dashboard/meja
// - 100% Resource untuk Live Video Streaming Real-time (FPS Tinggi & Responsif)
// - Interactive HUD (Area Target Mata 64x32, Garis Pemandu, Jarak Rekomendasi)
// - Kontrol Sensor Real-time (Brightness, Contrast, Resolusi, Flip)
// =========================================================================

const char *AP_SSID = "ESP32S3-Alignment-Cam";
const char *AP_PASS = "12345678";

httpd_handle_t stream_httpd = NULL;

#define PART_BOUNDARY "123456789000000000000987654321"
static const char *_STREAM_CONTENT_TYPE =
    "multipart/x-mixed-replace;boundary=" PART_BOUNDARY;
static const char *_STREAM_BOUNDARY = "\r\n--" PART_BOUNDARY "\r\n";
static const char *_STREAM_PART =
    "Content-Type: image/jpeg\r\nContent-Length: %u\r\n\r\n";

// =========================================================================
// INISIALISASI KAMERA OV2640 / OV3660 (HARDWARE ACCELERATED JPEG)
// =========================================================================
bool initCamera() {
  Serial.println("[KAMERA] Menginisialisasi sensor kamera OV2640 / OV3660...");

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
  config.xclk_freq_hz = 20000000;
  config.pixel_format = PIXFORMAT_JPEG; // Kompresi silikon kamera OV2640/OV3660 (0% CPU)

  if (psramFound()) {
    Serial.printf("[KAMERA] PSRAM Aktif: %d MB\n", ESP.getPsramSize() / (1024 * 1024));
    config.frame_size = FRAMESIZE_QVGA; // 320x240 (FPS tinggi & ideal untuk alignment 64x32)
    config.jpeg_quality = 10;           // Kualitas gambar tajam
    config.fb_count = 2;                // Double buffer untuk streaming real-time
    config.fb_location = CAMERA_FB_IN_PSRAM;
    config.grab_mode = CAMERA_GRAB_LATEST;
  } else {
    Serial.println("[KAMERA] Menggunakan DRAM internal.");
    config.frame_size = FRAMESIZE_QVGA;
    config.jpeg_quality = 12;
    config.fb_count = 1;
    config.fb_location = CAMERA_FB_IN_DRAM;
    config.grab_mode = CAMERA_GRAB_WHEN_EMPTY;
  }

  esp_err_t err = esp_camera_init(&config);
  if (err != ESP_OK) {
    Serial.printf("[KAMERA] Inisialisasi kamera gagal! Error: 0x%x\n", err);
    return false;
  }

  sensor_t *s = esp_camera_sensor_get();
  if (s != nullptr) {
    s->set_vflip(s, 1);       // Orientasi tegak pada modul Freenove ESP32-S3
    s->set_brightness(s, 1);  // Kecerahan optimal
    s->set_contrast(s, 1);    // Kontras tegas untuk deteksi mata
    s->set_saturation(s, 0);  // Grayscale netral
  }

  Serial.println("[KAMERA] Kamera OV2640/OV3660 siap (Real-Time Mode).");
  return true;
}

// =========================================================================
// WEB DASHBOARD: LIVE STREAM HUD ALIGNMENT
// =========================================================================
const char INDEX_HTML[] = 
"<!DOCTYPE html>"
"<html lang='id'>"
"<head>"
"<meta charset='UTF-8'>"
"<meta name='viewport' content='width=device-width, initial-scale=1.0'>"
"<title>ESP32-S3 Device Alignment & Live Stream</title>"
"<style>"
":root{"
"  --bg:#080c16;--card:rgba(17,24,39,0.88);--border:rgba(255,255,255,0.08);"
"  --cyan:#00f0ff;--neon:#10b981;--warn:#f59e0b;--text:#f3f4f6;--muted:#9ca3af;"
"}"
"*{box-sizing:border-box;margin:0;padding:0;user-select:none;}"
"body{"
"  font-family:-apple-system,BlinkMacSystemFont,'Segoe UI',Roboto,sans-serif;"
"  background:radial-gradient(circle at 50% 0%,#1e1b4b 0%,var(--bg) 80%);"
"  color:var(--text);min-height:100vh;display:flex;flex-direction:column;align-items:center;padding:1rem;"
"}"
".container{width:100%;max-width:640px;display:flex;flex-direction:column;gap:1rem;}"
"header{text-align:center;}"
"header h1{"
"  font-size:1.4rem;font-weight:800;"
"  background:linear-gradient(135deg,#38bdf8,#818cf8);-webkit-background-clip:text;-webkit-text-fill-color:transparent;"
"}"
"header p{color:var(--muted);font-size:0.8rem;margin-top:3px;}"
".card{"
"  background:var(--card);backdrop-filter:blur(16px);border:1px solid var(--border);"
"  border-radius:18px;padding:0.9rem;box-shadow:0 12px 30px rgba(0,0,0,0.6);"
"}"
".stream-wrapper{"
"  position:relative;width:100%;aspect-ratio:4/3;background:#000;border-radius:14px;"
"  overflow:hidden;display:flex;align-items:center;justify-content:center;border:1px solid var(--border);"
"}"
".stream-img{width:100%;height:100%;object-fit:contain;display:block;}"
".badge{"
"  position:absolute;top:10px;left:10px;background:rgba(0,0,0,0.75);backdrop-filter:blur(8px);"
"  padding:4px 10px;border-radius:999px;font-size:0.72rem;font-weight:700;display:flex;align-items:center;"
"  gap:6px;border:1px solid rgba(255,255,255,0.1);z-index:20;"
"}"
".pulse{width:8px;height:8px;background:var(--neon);border-radius:50%;animation:p 1.2s infinite;}"
"@keyframes p{0%,100%{opacity:1;}50%{opacity:0.3;}}"
".fps-tag{"
"  position:absolute;top:10px;right:10px;background:rgba(0,0,0,0.75);backdrop-filter:blur(8px);"
"  padding:4px 10px;border-radius:999px;font-size:0.72rem;font-weight:700;color:var(--cyan);"
"  border:1px solid rgba(0,240,255,0.25);z-index:20;"
"}"
"/* HUD Bounding Box Guides */"
".hud-box{"
"  position:absolute;border:2px solid var(--cyan);"
"  box-shadow:0 0 16px rgba(0,240,255,0.45), inset 0 0 10px rgba(0,240,255,0.2);"
"  pointer-events:none;z-index:15;display:flex;flex-direction:column;align-items:center;"
"  justify-content:space-between;width:52%;height:26%;top:37%;left:24%;border-radius:8px;"
"  transition:all 0.2s;"
"}"
".hud-tag{"
"  position:absolute;top:-22px;background:rgba(0,240,255,0.95);color:#000;"
"  font-size:0.65rem;font-weight:900;padding:2px 8px;border-radius:4px;letter-spacing:0.5px;"
"}"
".hud-crosshair{"
"  position:absolute;width:100%;height:100%;top:0;left:0;"
"  display:flex;justify-content:space-around;align-items:center;opacity:0.7;"
"}"
".eye-marker{"
"  width:26px;height:26px;border:1.5px dashed #00f0ff;border-radius:50%;"
"  display:flex;align-items:center;justify-content:center;font-size:0.55rem;color:#00f0ff;font-weight:700;"
"}"
".nose-marker{width:1px;height:55%;background:#00f0ff;opacity:0.5;}"
".hud-grid{"
"  position:absolute;inset:0;pointer-events:none;opacity:0.25;"
"  background-image:linear-gradient(to right,rgba(255,255,255,0.2) 1px,transparent 1px),"
"                   linear-gradient(to bottom,rgba(255,255,255,0.2) 1px,transparent 1px);"
"  background-size:25% 25%;z-index:10;"
"}"
".hud-grid.hide{display:none;}"
".guide-panel{"
"  display:grid;grid-template-columns:1fr 1fr;gap:0.75rem;"
"}"
".guide-box{"
"  background:rgba(255,255,255,0.03);border:1px solid var(--border);border-radius:12px;padding:0.75rem;"
"  font-size:0.78rem;line-height:1.45;"
"}"
".guide-box b{color:#38bdf8;display:block;margin-bottom:0.2rem;font-size:0.82rem;}"
".controls{"
"  display:flex;flex-direction:column;gap:0.75rem;"
"}"
".ctrl-row{"
"  display:flex;align-items:center;justify-content:space-between;gap:10px;font-size:0.82rem;"
"}"
".ctrl-label{color:var(--muted);min-width:110px;font-weight:600;}"
".ctrl-input{flex:1;display:flex;align-items:center;gap:10px;}"
"input[type=range]{"
"  flex:1;height:6px;border-radius:3px;background:rgba(255,255,255,0.15);"
"  outline:none;-webkit-appearance:none;"
"}"
"input[type=range]::-webkit-slider-thumb{"
"  -webkit-appearance:none;width:16px;height:16px;border-radius:50%;background:var(--cyan);cursor:pointer;"
"}"
".btn-toggle{"
"  background:rgba(255,255,255,0.08);border:1px solid var(--border);color:var(--text);"
"  padding:6px 14px;border-radius:8px;font-size:0.78rem;font-weight:700;cursor:pointer;"
"  transition:background 0.15s;"
"}"
".btn-toggle.active{background:rgba(0,240,255,0.25);border-color:var(--cyan);color:var(--cyan);}"
"</style>"
"</head>"
"<body>"
"<div class='container'>"
"<header>"
"<h1>ESP32-S3 Camera Alignment Tool</h1>"
"<p>Kalibrasi Posisi & Jarak Sensor Optimal untuk Deteksi Kantuk</p>"
"</header>"
"<div class='card'>"
"<div class='stream-wrapper'>"
"<div class='badge'><span class='pulse'></span> LIVE STREAM</div>"
"<div class='fps-tag' id='fps'>30 FPS</div>"
"<div class='hud-grid' id='grid'></div>"
"<div class='hud-box'>"
"<div class='hud-tag'>AREA TARGET MATA (64x32)</div>"
"<div class='hud-crosshair'>"
"<div class='eye-marker' title='Mata Kiri'>L</div>"
"<div class='nose-marker' title='Hidung'></div>"
"<div class='eye-marker' title='Mata Kanan'>R</div>"
"</div>"
"</div>"
"<img class='stream-img' id='stream' src='/stream' alt='Live Video Stream'>"
"</div>"
"</div>"
"<div class='guide-panel'>"
"<div class='guide-box'>"
"<b>🎯 Posisi Sudut Kamera:</b>"
"Letakkan alat sejajar dengan level mata (dashboard mobil / monitor) dengan kemiringan &plusmn;10&deg; menghadap wajah."
"</div>"
"<div class='guide-box'>"
"<b>📏 Jarak Ideal: 45 &ndash; 60 cm</b>"
"Atur jarak hingga kedua mata pas masuk ke dalam lingkaran target (L dan R) pada kotak cyan."
"</div>"
"</div>"
"<div class='card controls'>"
"<div class='ctrl-row'>"
"<span class='ctrl-label'>📐 Tampilan Grid:</span>"
"<button class='btn-toggle active' id='btnGrid' onclick='toggleGrid()'>Aktif</button>"
"</div>"
"<div class='ctrl-row'>"
"<span class='ctrl-label'>🔄 Putar Vertikal (V-Flip):</span>"
"<button class='btn-toggle active' id='btnFlip' onclick='toggleFlip()'>Aktif (1)</button>"
"</div>"
"<div class='ctrl-row'>"
"<span class='ctrl-label'>☀️ Kecerahan:</span>"
"<div class='ctrl-input'>"
"<input type='range' min='-2' max='2' value='1' onchange='setControl(\"brightness\", this.value)'>"
"</div>"
"</div>"
"<div class='ctrl-row'>"
"<span class='ctrl-label'>🌓 Kontras:</span>"
"<div class='ctrl-input'>"
"<input type='range' min='-2' max='2' value='1' onchange='setControl(\"contrast\", this.value)'>"
"</div>"
"</div>"
"</div>"
"</div>"
"<script>"
"let gridVisible = true;"
"let vflip = 1;"
""
"function toggleGrid() {"
"  gridVisible = !gridVisible;"
"  const g = document.getElementById('grid');"
"  const b = document.getElementById('btnGrid');"
"  g.className = gridVisible ? 'hud-grid' : 'hud-grid hide';"
"  b.className = gridVisible ? 'btn-toggle active' : 'btn-toggle';"
"  b.innerText = gridVisible ? 'Aktif' : 'Mati';"
"}"
""
"async function toggleFlip() {"
"  vflip = vflip === 1 ? 0 : 1;"
"  await setControl('vflip', vflip);"
"  const b = document.getElementById('btnFlip');"
"  b.className = vflip === 1 ? 'btn-toggle active' : 'btn-toggle';"
"  b.innerText = vflip === 1 ? 'Aktif (1)' : 'Mati (0)';"
"}"
""
"async function setControl(param, val) {"
"  try {"
"    await fetch(`/control?var=${param}&val=${val}`);"
"  } catch(e) {}"
"}"
""
"// Estimasi FPS Client-Side"
"let frameCount = 0;"
"let lastTime = performance.now();"
"const fpsEl = document.getElementById('fps');"
"setInterval(() => {"
"  const now = performance.now();"
"  const fps = Math.round((frameCount * 1000) / (now - lastTime));"
"  if (fps > 0 && fps <= 60) fpsEl.innerText = fps + ' FPS';"
"  frameCount = 0;"
"  lastTime = now;"
"}, 1000);"
"const img = document.getElementById('stream');"
"img.onload = () => { frameCount++; };"
"</script>"
"</body>"
"</html>";

// =========================================================================
// HANDLER HTTP: INDEX UI
// =========================================================================
static esp_err_t index_handler(httpd_req_t *req) {
  httpd_resp_set_type(req, "text/html");
  return httpd_resp_send(req, INDEX_HTML, strlen(INDEX_HTML));
}

// =========================================================================
// HANDLER HTTP: DEDICATED STREAMING (PORT 80 MJPEG HIGH-SPEED)
// =========================================================================
static esp_err_t stream_handler(httpd_req_t *req) {
  camera_fb_t *fb = NULL;
  esp_err_t res = ESP_OK;
  char part_buf[64];

  res = httpd_resp_set_type(req, _STREAM_CONTENT_TYPE);
  if (res != ESP_OK) return res;

  httpd_resp_set_hdr(req, "Access-Control-Allow-Origin", "*");
  httpd_resp_set_hdr(req, "Cache-Control", "no-cache, no-store, must-revalidate");
  httpd_resp_set_hdr(req, "Pragma", "no-cache");

  while (true) {
    fb = esp_camera_fb_get();
    if (!fb) {
      vTaskDelay(pdMS_TO_TICKS(10));
      continue;
    }

    res = httpd_resp_send_chunk(req, _STREAM_BOUNDARY, strlen(_STREAM_BOUNDARY));
    if (res == ESP_OK) {
      size_t hlen = snprintf(part_buf, sizeof(part_buf), _STREAM_PART, fb->len);
      res = httpd_resp_send_chunk(req, part_buf, hlen);
    }
    if (res == ESP_OK) {
      res = httpd_resp_send_chunk(req, (const char *)fb->buf, fb->len);
    }
    esp_camera_fb_return(fb);

    if (res != ESP_OK) {
      break;
    }

    vTaskDelay(pdMS_TO_TICKS(20)); // ~25-30 FPS lancar
  }

  httpd_resp_send_chunk(req, NULL, 0);
  return res;
}

// =========================================================================
// HANDLER HTTP: KONTROL PENGATURAN KAMERA REAL-TIME
// =========================================================================
static esp_err_t control_handler(httpd_req_t *req) {
  char buf[64];
  char var[32] = {0};
  char val[32] = {0};

  if (httpd_req_get_url_query_str(req, buf, sizeof(buf)) == ESP_OK) {
    httpd_query_key_value(buf, "var", var, sizeof(var));
    httpd_query_key_value(buf, "val", val, sizeof(val));
  }

  sensor_t *s = esp_camera_sensor_get();
  int intVal = atoi(val);

  if (s != nullptr) {
    if (strcmp(var, "brightness") == 0) s->set_brightness(s, intVal);
    else if (strcmp(var, "contrast") == 0) s->set_contrast(s, intVal);
    else if (strcmp(var, "vflip") == 0) s->set_vflip(s, intVal);
    else if (strcmp(var, "saturation") == 0) s->set_saturation(s, intVal);
  }

  httpd_resp_set_type(req, "application/json");
  httpd_resp_set_hdr(req, "Access-Control-Allow-Origin", "*");
  return httpd_resp_send(req, "{\"status\":\"ok\"}", 15);
}

// =========================================================================
// START WEB SERVER (PORT 80 STREAMING SERVER)
// =========================================================================
void startWebServer() {
  Serial.println("[WIFI] Memulai Wi-Fi Access Point...");
  WiFi.mode(WIFI_AP);
  bool apCreated = WiFi.softAP(AP_SSID, AP_PASS);

  if (apCreated) {
    Serial.println("=================================================");
    Serial.printf(" [WIFI] Hotspot Aktif! SSID: %s | Sandi: %s\n", AP_SSID, AP_PASS);
    Serial.print(" [WIFI] Buka browser di laptop/HP: http://");
    Serial.println(WiFi.softAPIP());
    Serial.println("=================================================");
  } else {
    Serial.println("[WIFI] Gagal membuat Access Point.");
  }

  httpd_config_t config = HTTPD_DEFAULT_CONFIG();
  config.server_port = 80;
  config.ctrl_port = 32768;
  config.max_uri_handlers = 8;
  config.stack_size = 8192;
  config.lru_purge_enable = true;

  httpd_uri_t index_uri = { .uri = "/", .method = HTTP_GET, .handler = index_handler, .user_ctx = NULL };
  httpd_uri_t stream_uri = { .uri = "/stream", .method = HTTP_GET, .handler = stream_handler, .user_ctx = NULL };
  httpd_uri_t control_uri = { .uri = "/control", .method = HTTP_GET, .handler = control_handler, .user_ctx = NULL };

  if (httpd_start(&stream_httpd, &config) == ESP_OK) {
    httpd_register_uri_handler(stream_httpd, &index_uri);
    httpd_register_uri_handler(stream_httpd, &stream_uri);
    httpd_register_uri_handler(stream_httpd, &control_uri);
    Serial.println("[HTTP] Live Stream & Alignment Server aktif pada Port 80.");
  }
}

void setup() {
  Serial.begin(115200);
  delay(1000);

  Serial.println("\n\n=================================================");
  Serial.println("   ESP32-S3 DEVICE POSITIONING & LIVE STREAM     ");
  Serial.println("   Bantuan Penempatan & Kalibrasi Jarak Optimal  ");
  Serial.println("=================================================");

  if (!initCamera()) {
    Serial.println("[FATAL] Gagal inisialisasi kamera. Restarting...");
    delay(3000);
    ESP.restart();
  }

  startWebServer();
}

void loop() {
  delay(1000);
}
