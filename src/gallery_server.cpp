#include <Arduino.h>
#include <WiFi.h>
#include <Wire.h>
#include <FS.h>
#include <SD_MMC.h>
#include <Adafruit_GFX.h>
#include <Adafruit_SSD1306.h>
#include "esp_http_server.h"
#include "camera_pins.h"

// =========================================================================
// FIRMWARE 2: SD CARD WIRELESS GALLERY & DATASET DOWNLOADER PRO
// Kamera OFF - 100% Resource didedikasikan untuk transfer file & galeri web
// =========================================================================

// Konfigurasi Wi-Fi Multi-STA (Hotspot HP A54 + WiFi Rumah & SoftAP Cadangan)
struct WifiCredential {
    const char *ssid;
    const char *pass;
};

const WifiCredential KNOWN_NETWORKS[] = {
    {"YOUR_HOTSPOT_SSID", "YOUR_HOTSPOT_PASSWORD"},   // Hotspot Tethering HP (Saat di luar rumah)
    {"UHUY", "ozza2026"},   // Wi-Fi Rumah (UHUY)
    {"YOUR_WIFI_SSID", "YOUR_WIFI_PASSWORD"}  // Wi-Fi Rumah (Kresna)
};
const size_t NUM_NETWORKS = sizeof(KNOWN_NETWORKS) / sizeof(KNOWN_NETWORKS[0]);

const char *AP_SSID  = "ESP32S3-Dataset-Cam";
const char *AP_PASS  = "12345678";
char activeStaSSID[33] = "Wi-Fi";

// Pin OLED SSD1306 0.96" I2C
#define PIN_OLED_SDA 47
#define PIN_OLED_SCL 42
#define SCREEN_WIDTH 128
#define SCREEN_HEIGHT 64

Adafruit_SSD1306 display(SCREEN_WIDTH, SCREEN_HEIGHT, &Wire, -1);
bool oledReady = false;

httpd_handle_t server = NULL;
bool sdReady = false;

// Function Prototypes
bool initSDCard();
bool initOLED();
void updateOLED();
void startWebServer();
int countFiles(const char *label);
String getValidDirPath(const char *label);

// =========================================================================
// INISIALISASI OLED DISPLAY SSD1306 (NON-BLOCKING)
// =========================================================================
bool initOLED() {
    Wire.setTimeOut(30);
    Wire.begin(PIN_OLED_SDA, PIN_OLED_SCL, 100000);

    Wire.beginTransmission(0x3C);
    byte err = Wire.endTransmission();
    byte addr = 0x3C;
    if (err != 0) {
        Wire.beginTransmission(0x3D);
        err = Wire.endTransmission();
        addr = 0x3D;
    }

    if (err != 0) {
        Serial.println("[OLED] Layar tidak terdeteksi, lewati OLED.");
        return false;
    }

    if (!display.begin(SSD1306_SWITCHCAPVCC, addr)) {
        return false;
    }

    display.clearDisplay();
    display.setTextColor(SSD1306_WHITE);
    display.setTextSize(1);
    display.setCursor(10, 16);
    display.println("SD GALLERY PRO");
    display.setCursor(10, 34);
    display.println("Memulai jaringan...");
    display.display();
    return true;
}

void updateOLED() {
    if (!oledReady) return;

    int alertCount = countFiles("alert");
    int drowsyCount = countFiles("drowsy");

    display.clearDisplay();
    display.setTextSize(1);
    display.setCursor(0, 0);
    display.print("SD GALLERY PRO");
    display.setCursor(96, 0);
    display.print(sdReady ? "[SD]" : "[!SD]");
    display.drawLine(0, 9, 127, 9, SSD1306_WHITE);

    display.setCursor(0, 13);
    if (WiFi.status() == WL_CONNECTED) {
        display.printf("IP: %s", WiFi.localIP().toString().c_str());
    } else {
        display.printf("AP: %s", WiFi.softAPIP().toString().c_str());
    }

    display.setCursor(0, 26);
    display.printf("Alert : %04d foto", alertCount);

    display.setCursor(0, 38);
    display.printf("Drowsy: %04d foto", drowsyCount);

    display.drawLine(0, 50, 127, 50, SSD1306_WHITE);
    display.setCursor(0, 54);
    display.printf("Total: %d Foto SD", alertCount + drowsyCount);
    display.display();
}

// =========================================================================
// MENCARI FOLDER YANG VALID (/dataset/alert ATAU /alert)
// =========================================================================
String getValidDirPath(const char *label) {
    if (!sdReady) return "";
    char path1[48];
    snprintf(path1, sizeof(path1), "/dataset/%s", label);
    if (SD_MMC.exists(path1)) return String(path1);

    char path2[48];
    snprintf(path2, sizeof(path2), "/%s", label);
    if (SD_MMC.exists(path2)) return String(path2);

    return String(path1); // default fallback
}

// =========================================================================
// HITUNG JUMLAH FILE DI DIREKTORI (DENGAN PENUTUPAN HANDLE AMAN)
// =========================================================================
int countFiles(const char *label) {
    if (!sdReady && !initSDCard()) return 0;
    String dirPath = getValidDirPath(label);
    if (dirPath.length() == 0) return 0;

    File dir = SD_MMC.open(dirPath.c_str());
    if (!dir || !dir.isDirectory()) {
        if (dir) dir.close();
        return 0;
    }

    int count = 0;
    File f = dir.openNextFile();
    while (f) {
        if (!f.isDirectory()) {
            String fname = String(f.name());
            if (fname.endsWith(".jpg") || fname.endsWith(".JPG") || fname.endsWith(".jpeg") || fname.endsWith(".JPEG")) {
                count++;
            }
        }
        f.close();
        f = dir.openNextFile();
    }
    if (f) f.close();
    dir.close();
    return count;
}

// =========================================================================
// INISIALISASI MICROSD (SD_MMC 1-BIT MODE)
// =========================================================================
bool initSDCard() {
    if (sdReady) return true;
    Serial.println("[SD CARD] Menginisialisasi MicroSD...");
    SD_MMC.setPins(SD_MMC_CLK, SD_MMC_CMD, SD_MMC_D0);

    // Coba inisialisasi (kecepatan default)
    bool mounted = SD_MMC.begin("/sdcard", true, false, SDMMC_FREQ_DEFAULT, 5);
    if (!mounted) {
        Serial.println("[SD CARD] Mencoba fallback 10 MHz...");
        mounted = SD_MMC.begin("/sdcard", true, false, 10000, 5);
    }

    if (!mounted) {
        Serial.println("[SD CARD] Gagal pasang MicroSD!");
        sdReady = false;
        return false;
    }

    uint8_t cardType = SD_MMC.cardType();
    if (cardType == CARD_NONE) {
        Serial.println("[SD CARD] Tidak ada kartu MicroSD.");
        sdReady = false;
        return false;
    }

    uint32_t cardMb = (uint32_t)(SD_MMC.cardSize() / (1024 * 1024));
    uint32_t usedMb = (uint32_t)(SD_MMC.usedBytes() / (1024 * 1024));
    uint32_t totalMb = (uint32_t)(SD_MMC.totalBytes() / (1024 * 1024));
    Serial.printf("[SD CARD] Berhasil dipasang! Kapasitas: %u MB | Terpakai: %u MB / %u MB\n", 
                  cardMb, usedMb, totalMb);
    sdReady = true;
    return true;
}

// =========================================================================
// WEB INTERFACE GALERI MODERN & FILE MANAGER
// =========================================================================
const char GALLERY_HTML[] PROGMEM = R"rawliteral(
<!DOCTYPE html>
<html lang="id">
<head>
  <meta charset="UTF-8">
  <meta name="viewport" content="width=device-width, initial-scale=1.0">
  <title>ESP32-S3 SD Dataset Gallery</title>
  <style>
    :root {
      --bg: #0b0f19;
      --card: rgba(22, 30, 49, 0.85);
      --border: rgba(255, 255, 255, 0.08);
      --blue: #3b82f6;
      --alert: #10b981;
      --drowsy: #ef4444;
      --text: #f3f4f6;
      --muted: #9ca3af;
    }
    * { box-sizing: border-box; margin: 0; padding: 0; }
    body {
      font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, sans-serif;
      background: radial-gradient(circle at 50% 0%, #1e3a8a 0%, var(--bg) 75%);
      color: var(--text);
      min-height: 100vh;
      padding: 1.5rem 1rem;
      display: flex;
      flex-direction: column;
      align-items: center;
    }
    .container { width: 100%; max-width: 860px; display: flex; flex-direction: column; gap: 1.25rem; }
    header { text-align: center; }
    header h1 {
      font-size: 1.7rem;
      font-weight: 800;
      background: linear-gradient(135deg, #60a5fa, #c084fc);
      -webkit-background-clip: text;
      -webkit-text-fill-color: transparent;
      margin-bottom: 0.25rem;
    }
    header p { color: var(--muted); font-size: 0.85rem; }
    .card {
      background: var(--card);
      backdrop-filter: blur(16px);
      border: 1px solid var(--border);
      border-radius: 16px;
      padding: 1.25rem;
      box-shadow: 0 10px 30px rgba(0, 0, 0, 0.5);
    }
    .toolbar {
      display: flex;
      justify-content: space-between;
      align-items: center;
      flex-wrap: wrap;
      gap: 0.75rem;
      margin-bottom: 1.25rem;
    }
    .filter-group {
      display: flex;
      gap: 0.5rem;
      background: rgba(255, 255, 255, 0.04);
      padding: 4px;
      border-radius: 12px;
      border: 1px solid var(--border);
    }
    .btn-filter {
      background: none;
      border: none;
      color: var(--muted);
      font-weight: 700;
      padding: 0.5rem 1rem;
      border-radius: 8px;
      cursor: pointer;
      font-size: 0.85rem;
      transition: all 0.2s;
    }
    .btn-filter.active {
      background: var(--blue);
      color: #fff;
      box-shadow: 0 2px 8px rgba(59, 130, 246, 0.4);
    }
    .btn-action {
      background: rgba(255, 255, 255, 0.07);
      border: 1px solid var(--border);
      color: var(--text);
      font-weight: 600;
      padding: 0.5rem 1rem;
      border-radius: 10px;
      cursor: pointer;
      font-size: 0.85rem;
      display: flex;
      align-items: center;
      gap: 6px;
      transition: background 0.2s;
    }
    .btn-action:hover { background: rgba(255, 255, 255, 0.12); }
    .btn-download-all {
      background: rgba(16, 185, 129, 0.2);
      border: 1px solid rgba(16, 185, 129, 0.4);
      color: #34d399;
    }
    .btn-download-all:hover { background: rgba(16, 185, 129, 0.3); }
    .stats-bar {
      display: flex;
      justify-content: space-between;
      font-size: 0.85rem;
      color: var(--muted);
      margin-bottom: 1rem;
      padding-bottom: 0.75rem;
      border-bottom: 1px solid var(--border);
    }
    .grid {
      display: grid;
      grid-template-columns: repeat(auto-fill, minmax(130px, 1fr));
      gap: 0.75rem;
    }
    .card-photo {
      background: rgba(0, 0, 0, 0.35);
      border: 1px solid var(--border);
      border-radius: 10px;
      overflow: hidden;
      display: flex;
      flex-direction: column;
      transition: transform 0.2s, border-color 0.2s;
    }
    .card-photo:hover {
      transform: translateY(-2px);
      border-color: rgba(255, 255, 255, 0.2);
    }
    .thumb {
      width: 100%;
      height: 100px;
      object-fit: cover;
      background: #111;
      cursor: pointer;
    }
    .meta {
      padding: 6px 8px;
      display: flex;
      justify-content: space-between;
      align-items: center;
      font-size: 0.75rem;
    }
    .filename {
      color: var(--muted);
      white-space: nowrap;
      overflow: hidden;
      text-overflow: ellipsis;
      max-width: 75px;
    }
    .actions { display: flex; gap: 4px; }
    .icon-btn {
      background: none;
      border: none;
      color: var(--muted);
      cursor: pointer;
      font-size: 0.85rem;
      padding: 2px 4px;
      border-radius: 4px;
    }
    .icon-btn:hover { color: #fff; background: rgba(255,255,255,0.1); }
    .icon-del:hover { color: var(--drowsy); background: rgba(239, 68, 68, 0.15); }

    .modal {
      display: none;
      position: fixed;
      top: 0; left: 0; width: 100%; height: 100%;
      background: rgba(0, 0, 0, 0.85);
      align-items: center;
      justify-content: center;
      z-index: 100;
    }
    .modal.show { display: flex; }
    .modal img { max-width: 90%; max-height: 85%; border-radius: 12px; }

    .empty {
      grid-column: 1 / -1;
      text-align: center;
      padding: 3rem 1rem;
      color: var(--muted);
      font-size: 0.9rem;
    }

    .toast {
      position: fixed;
      bottom: 20px;
      left: 50%;
      transform: translateX(-50%) translateY(100px);
      background: rgba(16, 185, 129, 0.95);
      color: #fff;
      padding: 0.6rem 1.2rem;
      border-radius: 30px;
      font-size: 0.85rem;
      font-weight: 600;
      transition: transform 0.3s cubic-bezier(0.18, 0.89, 0.32, 1.28);
      z-index: 110;
      box-shadow: 0 8px 24px rgba(0,0,0,0.5);
    }
    .toast.show { transform: translateX(-50%) translateY(0); }
    .toast.err { background: rgba(239, 68, 68, 0.95); }
  </style>
</head>
<body>
  <div class="container">
    <header>
      <h1>ESP32-S3 MicroSD Gallery & File Manager</h1>
      <p>Akses Cepat Foto Dataset Nirkabel (Mode Cepat & Stabil - Kamera OFF)</p>
    </header>

    <div class="card">
      <div id="sdAlertBanner" style="display:none;background:rgba(239,68,68,0.18);border:1px solid rgba(239,68,68,0.4);border-radius:12px;padding:12px 16px;margin-bottom:1.25rem;align-items:center;justify-content:space-between;gap:12px;">
        <div style="font-size:0.85rem;color:#fca5a5;">
          ⚠️ <b>MicroSD Belum Terbaca!</b> Pastikan kartu MicroSD sudah dimasukkan dengan benar ke slot.
        </div>
        <button onclick="remountSD()" style="background:#ef4444;border:none;color:#fff;padding:6px 14px;border-radius:8px;font-weight:700;cursor:pointer;font-size:0.8rem;white-space:nowrap;">
          🔄 Hubungkan Ulang SD
        </button>
      </div>

      <div class="toolbar">
        <div class="filter-group">
          <button class="btn-filter active" id="btnAlert" onclick="setClass('alert')">🟢 Mata Terbuka</button>
          <button class="btn-filter" id="btnDrowsy" onclick="setClass('drowsy')">🔴 Mata Tertutup</button>
        </div>
        <div style="display:flex;gap:0.5rem;flex-wrap:wrap;">
          <button class="btn-action" onclick="remountSD()" title="Coba hubungkan ulang SD jika tidak terbaca">🔌 Sambungkan SD</button>
          <button class="btn-action btn-download-all" onclick="downloadAllCurrent()">⚡ Unduh Semua Foto</button>
          <button class="btn-action" onclick="loadPhotos()">🔄 Segarkan</button>
        </div>
      </div>

      <div class="stats-bar">
        <span id="countInfo">Memuat...</span>
        <span id="sdInfo">MicroSD: -</span>
      </div>

      <div class="grid" id="photoGrid">
        <div class="empty">Memuat data foto dari kartu MicroSD...</div>
      </div>
    </div>
  </div>

  <div id="modal" class="modal" onclick="closeModal()">
    <img id="modalImg" src="">
  </div>

  <div id="toast" class="toast">Info</div>

  <script>
    let currentClass = 'alert';

    function showToast(msg, err = false) {
      const t = document.getElementById('toast');
      t.innerText = msg;
      t.className = err ? 'toast show err' : 'toast show';
      setTimeout(() => { t.className = 'toast'; }, 2500);
    }

    function setClass(c) {
      currentClass = c;
      document.getElementById('btnAlert').classList.toggle('active', c === 'alert');
      document.getElementById('btnDrowsy').classList.toggle('active', c === 'drowsy');
      loadPhotos();
    }

    async function remountSD() {
      showToast('Menghubungkan kartu MicroSD...');
      try {
        const res = await fetch('/remount');
        const data = await res.json();
        if (data.mounted) {
          showToast('✔ MicroSD berhasil terhubung!');
          await loadSDInfo();
          await loadPhotos();
        } else {
          showToast('❌ Gagal membaca MicroSD. Cek slot kartu.', true);
          await loadSDInfo();
        }
      } catch (e) {
        showToast('Gagal menghubungi ESP32', true);
      }
    }

    async function loadPhotos() {
      const grid = document.getElementById('photoGrid');
      grid.innerHTML = '<div class="empty">Membaca file dari MicroSD...</div>';
      try {
        const res = await fetch('/list?label=' + currentClass);
        const files = await res.json();
        document.getElementById('countInfo').innerText = `Total di kelas ${currentClass.toUpperCase()}: ${files.length} foto`;
        if (!files || files.length === 0) {
          grid.innerHTML = '<div class="empty">Belum ada foto tersimpan pada kelas ini.</div>';
          return;
        }
        grid.innerHTML = '';
        files.reverse().forEach(fn => {
          const path = `/dataset/${currentClass}/${fn}`;
          const card = document.createElement('div');
          card.className = 'card-photo';
          card.innerHTML = `
            <img class='thumb' src='/view?file=${path}' loading='lazy' onclick='openModal("/view?file=${path}")'>
            <div class='meta'>
              <span class='filename' title='${fn}'>${fn}</span>
              <div class='actions'>
                <a href='/view?file=${path}' download='${fn}' class='icon-btn' title='Unduh Foto'>⬇️</a>
                <button class='icon-btn icon-del' onclick='deletePhoto("${path}")' title='Hapus'>🗑️</button>
              </div>
            </div>`;
          grid.appendChild(card);
        });
      } catch (e) {
        grid.innerHTML = '<div class="empty">Gagal membaca MicroSD!</div>';
      }
    }

    async function downloadAllCurrent() {
      showToast(`Mengambil daftar file kelas ${currentClass.toUpperCase()}...`);
      try {
        const res = await fetch('/list?label=' + currentClass);
        const files = await res.json();
        if (!files || files.length === 0) {
          showToast('Tidak ada foto untuk diunduh', true);
          return;
        }
        showToast(`Memulai unduhan beruntun ${files.length} foto...`);
        for (let i = 0; i < files.length; i++) {
          const fn = files[i];
          const a = document.createElement('a');
          a.href = `/view?file=/dataset/${currentClass}/${fn}`;
          a.download = fn;
          document.body.appendChild(a);
          a.click();
          document.body.removeChild(a);
          await new Promise(r => setTimeout(r, 150));
        }
        showToast(`✔ Selesai mengunduh ${files.length} foto!`);
      } catch (e) {
        showToast('Gagal melakukan unduhan otomatis', true);
      }
    }

    async function deletePhoto(path) {
      if (!confirm('Hapus file ' + path + ' dari kartu MicroSD?')) return;
      try {
        const res = await fetch('/delete?file=' + encodeURIComponent(path));
        const data = await res.json();
        if (data.success) {
          showToast('Foto berhasil dihapus');
          loadPhotos();
          loadSDInfo();
        } else {
          showToast('Gagal menghapus file', true);
        }
      } catch (e) {
        showToast('Koneksi terputus', true);
      }
    }

    async function loadSDInfo() {
      try {
        const res = await fetch('/status');
        const data = await res.json();
        const banner = document.getElementById('sdAlertBanner');
        if (data.sd_ready) {
          banner.style.display = 'none';
          document.getElementById('sdInfo').innerText = `Sisa MicroSD: ${data.sd_free_mb} MB (${data.total_count} foto)`;
        } else {
          banner.style.display = 'flex';
          document.getElementById('sdInfo').innerText = 'MicroSD: TIDAK TERDETEKSI ⚠️';
        }
      } catch (e) {}
    }

    function openModal(src) {
      document.getElementById('modalImg').src = src;
      document.getElementById('modal').classList.add('show');
    }

    function closeModal() {
      document.getElementById('modal').classList.remove('show');
    }

    loadPhotos();
    loadSDInfo();
  </script>
</body>
</html>
)rawliteral";

// =========================================================================
// HANDLER HTTPD FILE SERVER
// =========================================================================
static esp_err_t index_handler(httpd_req_t *req) {
    httpd_resp_set_type(req, "text/html");
    return httpd_resp_send(req, GALLERY_HTML, strlen(GALLERY_HTML));
}

static esp_err_t list_handler(httpd_req_t *req) {
    if (!sdReady) initSDCard();

    char query[64];
    char label[16] = "alert";
    if (httpd_req_get_url_query_str(req, query, sizeof(query)) == ESP_OK) {
        char param[16];
        if (httpd_query_key_value(query, "label", param, sizeof(param)) == ESP_OK) {
            strncpy(label, param, sizeof(label) - 1);
        }
    }

    httpd_resp_set_type(req, "application/json");
    httpd_resp_set_hdr(req, "Access-Control-Allow-Origin", "*");

    if (!sdReady) {
        return httpd_resp_send(req, "[]", 2);
    }

    String dirPath = getValidDirPath(label);
    File dir = SD_MMC.open(dirPath.c_str());
    if (!dir || !dir.isDirectory()) {
        if (dir) dir.close();
        return httpd_resp_send(req, "[]", 2);
    }

    httpd_resp_send_chunk(req, "[", 1);
    bool first = true;
    File file = dir.openNextFile();
    while (file) {
        if (!file.isDirectory()) {
            String fname = String(file.name());
            int slash = fname.lastIndexOf('/');
            if (slash >= 0) fname = fname.substring(slash + 1);

            if (fname.endsWith(".jpg") || fname.endsWith(".JPG") || fname.endsWith(".jpeg") || fname.endsWith(".JPEG")) {
                char item[96];
                snprintf(item, sizeof(item), "%s\"%s\"", first ? "" : ",", fname.c_str());
                httpd_resp_send_chunk(req, item, strlen(item));
                first = false;
            }
        }
        file.close(); // PENTING: Menutup handle file FATFS
        file = dir.openNextFile();
    }
    if (file) file.close();
    dir.close();
    httpd_resp_send_chunk(req, "]", 1);
    httpd_resp_send_chunk(req, NULL, 0);
    return ESP_OK;
}

static esp_err_t view_handler(httpd_req_t *req) {
    if (!sdReady) initSDCard();
    char query[128];
    if (httpd_req_get_url_query_str(req, query, sizeof(query)) != ESP_OK) {
        httpd_resp_send_404(req);
        return ESP_FAIL;
    }
    char path[96];
    if (httpd_query_key_value(query, "file", path, sizeof(path)) != ESP_OK) {
        httpd_resp_send_404(req);
        return ESP_FAIL;
    }

    File f = SD_MMC.open(path, FILE_READ);
    if (!f || f.isDirectory()) {
        if (f) f.close();
        // Coba alternatif path (misal dengan atau tanpa /dataset)
        String altPath = String(path);
        if (altPath.startsWith("/dataset/")) {
            altPath = altPath.substring(8);
        } else {
            altPath = "/dataset" + altPath;
        }
        f = SD_MMC.open(altPath.c_str(), FILE_READ);
    }

    if (!f || f.isDirectory()) {
        if (f) f.close();
        httpd_resp_send_404(req);
        return ESP_FAIL;
    }

    httpd_resp_set_type(req, "image/jpeg");
    httpd_resp_set_hdr(req, "Access-Control-Allow-Origin", "*");
    httpd_resp_set_hdr(req, "Cache-Control", "max-age=3600");

    uint8_t *chunk = (uint8_t *)malloc(4096);
    if (!chunk) {
        f.close();
        httpd_resp_send_500(req);
        return ESP_FAIL;
    }

    while (f.available()) {
        size_t r = f.read(chunk, 4096);
        if (httpd_resp_send_chunk(req, (const char *)chunk, r) != ESP_OK) {
            free(chunk);
            f.close();
            return ESP_FAIL;
        }
    }
    free(chunk);
    f.close();
    httpd_resp_send_chunk(req, NULL, 0);
    return ESP_OK;
}

static esp_err_t delete_handler(httpd_req_t *req) {
    char query[128];
    if (httpd_req_get_url_query_str(req, query, sizeof(query)) != ESP_OK) {
        httpd_resp_send_500(req);
        return ESP_FAIL;
    }
    char path[96];
    if (httpd_query_key_value(query, "file", path, sizeof(path)) != ESP_OK) {
        httpd_resp_send_500(req);
        return ESP_FAIL;
    }

    bool ok = SD_MMC.remove(path);
    if (!ok) {
        // Coba alternatif path
        String altPath = String(path);
        if (altPath.startsWith("/dataset/")) {
            altPath = altPath.substring(8);
        } else {
            altPath = "/dataset" + altPath;
        }
        ok = SD_MMC.remove(altPath.c_str());
    }

    httpd_resp_set_type(req, "application/json");
    httpd_resp_set_hdr(req, "Access-Control-Allow-Origin", "*");

    if (ok) {
        httpd_resp_send(req, "{\"success\":true}", 16);
    } else {
        httpd_resp_send(req, "{\"success\":false}", 17);
    }
    updateOLED();
    return ESP_OK;
}

static esp_err_t status_handler(httpd_req_t *req) {
    if (!sdReady) initSDCard();

    uint64_t freeMb = 0;
    uint64_t totalMb = 0;
    if (sdReady) {
        freeMb = (SD_MMC.totalBytes() - SD_MMC.usedBytes()) / (1024 * 1024);
        totalMb = SD_MMC.totalBytes() / (1024 * 1024);
    }

    int alertCount = countFiles("alert");
    int drowsyCount = countFiles("drowsy");

    char json[256];
    snprintf(json, sizeof(json),
             "{\"sd_free_mb\":%llu,\"sd_total_mb\":%llu,\"sd_ready\":%s,\"alert_count\":%d,\"drowsy_count\":%d,\"total_count\":%d}",
             freeMb, totalMb, sdReady ? "true" : "false", alertCount, drowsyCount, alertCount + drowsyCount);

    httpd_resp_set_type(req, "application/json");
    httpd_resp_set_hdr(req, "Access-Control-Allow-Origin", "*");
    return httpd_resp_send(req, json, strlen(json));
}

static esp_err_t remount_handler(httpd_req_t *req) {
    sdReady = false;
    delay(100);
    bool ok = initSDCard();
    updateOLED();
    char resp[128];
    snprintf(resp, sizeof(resp), "{\"mounted\":%s,\"sd_ready\":%s}", ok ? "true" : "false", sdReady ? "true" : "false");
    httpd_resp_set_type(req, "application/json");
    httpd_resp_set_hdr(req, "Access-Control-Allow-Origin", "*");
    return httpd_resp_send(req, resp, strlen(resp));
}

static void printDirDebug(httpd_req_t *req, const char *dirname, int levels) {
    File root = SD_MMC.open(dirname);
    if (!root || !root.isDirectory()) {
        if (root) root.close();
        return;
    }
    File file = root.openNextFile();
    while (file) {
        char item[160];
        snprintf(item, sizeof(item), "%s: %s (%llu bytes)\n", 
                 file.isDirectory() ? "[DIR]" : "[FILE]", 
                 file.name(), 
                 (unsigned long long)file.size());
        httpd_resp_send_chunk(req, item, strlen(item));
        if (file.isDirectory() && levels > 0) {
            printDirDebug(req, file.name(), levels - 1);
        }
        file.close();
        file = root.openNextFile();
    }
    if (file) file.close();
    root.close();
}

static esp_err_t debug_handler(httpd_req_t *req) {
    if (!sdReady) initSDCard();
    httpd_resp_set_type(req, "text/plain");
    httpd_resp_set_hdr(req, "Access-Control-Allow-Origin", "*");

    char buf[256];
    snprintf(buf, sizeof(buf), "=== DIAGNOSTIK MICROSD ESP32-S3 ===\nsd_ready: %s\nCard Type: %d\nTotal Size: %llu MB\nUsed Space: %llu MB\n\n--- STRUKTUR FILE ---\n",
             sdReady ? "TRUE" : "FALSE",
             sdReady ? (int)SD_MMC.cardType() : -1,
             sdReady ? (unsigned long long)(SD_MMC.totalBytes() / (1024 * 1024)) : 0,
             sdReady ? (unsigned long long)(SD_MMC.usedBytes() / (1024 * 1024)) : 0);
    httpd_resp_send_chunk(req, buf, strlen(buf));

    if (sdReady) {
        printDirDebug(req, "/", 2);
    }
    httpd_resp_send_chunk(req, "\n=== SELESAI ===\n", 17);
    httpd_resp_send_chunk(req, NULL, 0);
    return ESP_OK;
}

static esp_err_t dummy_handler(httpd_req_t *req) {
    httpd_resp_set_status(req, "204 No Content");
    return httpd_resp_send(req, NULL, 0);
}

// =========================================================================
// INISIALISASI WEB SERVER
// =========================================================================
void startWebServer() {
    httpd_config_t config = HTTPD_DEFAULT_CONFIG();
    config.server_port = 80;
    config.ctrl_port = 32768;
    config.max_uri_handlers = 12;
    config.stack_size = 16384;
    config.lru_purge_enable = true;

    httpd_uri_t index_uri   = { .uri = "/",             .method = HTTP_GET, .handler = index_handler,   .user_ctx = NULL };
    httpd_uri_t list_uri    = { .uri = "/list",          .method = HTTP_GET, .handler = list_handler,    .user_ctx = NULL };
    httpd_uri_t view_uri    = { .uri = "/view",          .method = HTTP_GET, .handler = view_handler,    .user_ctx = NULL };
    httpd_uri_t delete_uri  = { .uri = "/delete",        .method = HTTP_GET, .handler = delete_handler,  .user_ctx = NULL };
    httpd_uri_t status_uri  = { .uri = "/status",        .method = HTTP_GET, .handler = status_handler,  .user_ctx = NULL };
    httpd_uri_t remount_uri = { .uri = "/remount",       .method = HTTP_GET, .handler = remount_handler, .user_ctx = NULL };
    httpd_uri_t debug_uri   = { .uri = "/debug",         .method = HTTP_GET, .handler = debug_handler,   .user_ctx = NULL };
    httpd_uri_t favicon_uri = { .uri = "/favicon.ico",   .method = HTTP_GET, .handler = dummy_handler,   .user_ctx = NULL };
    httpd_uri_t portal_uri  = { .uri = "/generate_204",  .method = HTTP_GET, .handler = dummy_handler,   .user_ctx = NULL };

    if (httpd_start(&server, &config) == ESP_OK) {
        httpd_register_uri_handler(server, &index_uri);
        httpd_register_uri_handler(server, &list_uri);
        httpd_register_uri_handler(server, &view_uri);
        httpd_register_uri_handler(server, &delete_uri);
        httpd_register_uri_handler(server, &status_uri);
        httpd_register_uri_handler(server, &remount_uri);
        httpd_register_uri_handler(server, &debug_uri);
        httpd_register_uri_handler(server, &favicon_uri);
        httpd_register_uri_handler(server, &portal_uri);
        Serial.println("[HTTP] Server Galeri SD siap pada port 80.");
    }
}

// =========================================================================
// SETUP & LOOP
// =========================================================================
void setup() {
    Serial.begin(115200);
    delay(100);

    Serial.println("\n==============================================");
    Serial.println("  ESP32-S3 SD CARD WIRELESS GALLERY SERVER");
    Serial.println("  Mode: Galeri & Transfer File (Kamera OFF)");
    Serial.println("==============================================");

    // 1. Inisialisasi OLED (SDA 47, SCL 42)
    oledReady = initOLED();

    // Beri waktu 500ms agar daya MicroSD stabil sebelum inisialisasi
    delay(500);

    // 2. Inisialisasi MicroSD
    sdReady = initSDCard();
    if (!sdReady) {
        Serial.println("[PERINGATAN] MicroSD belum terbaca saat boot. Sistem akan otomatis mencoba ulang.");
    }

    // 3. Inisialisasi Wi-Fi Dual Mode (Hotspot HP / Router Rumah + SoftAP Cadangan)
    Serial.println("[WIFI] Mengaktifkan Hotspot & Menghubungkan ke Wi-Fi...");
    WiFi.mode(WIFI_AP_STA);
    WiFi.setSleep(false);

    // SoftAP cadangan selalu aktif di 192.168.4.1
    IPAddress local_ip(192, 168, 4, 1);
    IPAddress gateway(192, 168, 4, 1);
    IPAddress subnet(255, 255, 255, 0);
    WiFi.softAPConfig(local_ip, gateway, subnet);
    WiFi.softAP(AP_SSID, AP_PASS);

    // Coba sambungkan ke daftar WiFi yang tersimpan (A54 / UHUY / Kresna)
    for (size_t i = 0; i < NUM_NETWORKS; i++) {
        Serial.printf("[WIFI] Mencoba koneksi ke '%s'...", KNOWN_NETWORKS[i].ssid);
        WiFi.begin(KNOWN_NETWORKS[i].ssid, KNOWN_NETWORKS[i].pass);
        uint32_t wifiStart = millis();
        while (WiFi.status() != WL_CONNECTED && millis() - wifiStart < 3000) {
            delay(100);
            Serial.print(".");
        }
        if (WiFi.status() == WL_CONNECTED) {
            strncpy(activeStaSSID, KNOWN_NETWORKS[i].ssid, sizeof(activeStaSSID) - 1);
            Serial.println(" Berhasil!");
            break;
        }
        Serial.println(" timeout/gagal.");
        WiFi.disconnect();
        delay(50);
    }

    if (WiFi.status() == WL_CONNECTED) {
        Serial.printf("\n[WIFI] SUKSES terhubung ke '%s'! IP: http://%s\n", 
                      activeStaSSID, WiFi.localIP().toString().c_str());
    } else {
        Serial.printf("\n[WIFI] Tidak terhubung ke Wi-Fi luar. Menggunakan Hotspot AP: '%s' -> http://%s\n", 
                      AP_SSID, WiFi.softAPIP().toString().c_str());
    }

    // 4. Jalankan Web Server
    startWebServer();

    // Update tampilan OLED pertama kali
    updateOLED();

    Serial.println("\n>>> SERVER GALERI SD AKTIF <<<");
    if (WiFi.status() == WL_CONNECTED) {
        Serial.printf(">> Akses dari Laptop (Satu WiFi '%s') : http://%s\n", activeStaSSID, WiFi.localIP().toString().c_str());
    }
    Serial.printf(">> Atau melalui Hotspot Langsung : http://%s\n\n", WiFi.softAPIP().toString().c_str());
}

void loop() {
    // Auto-retry koneksi MicroSD setiap 3 detik jika belum terhubung
    static uint32_t lastSdCheck = 0;
    if (!sdReady && (millis() - lastSdCheck > 3000)) {
        lastSdCheck = millis();
        Serial.println("[SD AUTO-RETRY] Mencoba menghubungkan MicroSD kembali...");
        if (initSDCard()) {
            Serial.println("[SD AUTO-RETRY] MicroSD BERHASIL terpasang!");
            updateOLED();
        }
    }
    delay(200);
}
