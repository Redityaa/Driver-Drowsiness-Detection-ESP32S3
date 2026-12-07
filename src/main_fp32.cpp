#include "esp_camera.h"
#include "esp_http_server.h"
#include <Adafruit_GFX.h>
#include <Adafruit_SSD1306.h>
#include <Arduino.h>
#include <WiFi.h>
#include <Wire.h>

// Model Tiny-CNN Baseline FP32 (53.084 bytes FlatBuffer & 47.172 bytes Bobot Float32)
#include "model_drowsiness_fp32.h"
#include "tinycnn_inference_engine_fp32.h"

// =========================================================================
// FIRMWARE UTAMA SKRIPSI:
// DETEKSI KELELAHAN PENGEMUDI REAL-TIME BERBASIS ACTIVE NEAR-INFRARED
// EDGE VISION, METODE CLAHE, DAN TINY-CNN BASELINE FP32 PADA ESP32-S3
// =========================================================================

// --- 1. Konfigurasi Wi-Fi (Multi-STA & SoftAP Instan untuk Monitoring Web HUD) ---
struct WifiCredential {
  const char *ssid;
  const char *pass;
};

const WifiCredential KNOWN_NETWORKS[] = {
    {"YOUR_HOTSPOT_SSID", "YOUR_HOTSPOT_PASSWORD"},  // Hotspot HP
    {"YOUR_WIFI_SSID", "YOUR_WIFI_PASSWORD"} // Wi-Fi Rumah
};
const size_t NUM_NETWORKS = sizeof(KNOWN_NETWORKS) / sizeof(KNOWN_NETWORKS[0]);

const char *AP_SSID = "ESP32S3-Drowsiness-AI";
const char *AP_PASS = "12345678";
char activeStaSSID[33] = "SoftAP";

// --- 2. Definisi Pin Perangkat Keras ESP32-S3 N16R8 (Sesuai Tabel 5.1 - 5.6) ---
const int PIN_LDR      = 1;   // ADC1_CH0 Sensor LDR
const int PIN_PWM_IR   = 48;  // Output PWM Driver MOSFET LR7843 (LED IR OSRAM 850nm)
const int PIN_BUZZER   = 41;  // Output Basis Transistor NPN BC547 (via R 1k) -> Active Buzzer
const int PIN_OLED_SDA = 47;  // I2C SDA Layar OLED 0.96" SSD1306
const int PIN_OLED_SCL = 42;  // I2C SCL Layar OLED 0.96" SSD1306

// Konfigurasi PWM LED IR (Hardware LEDC Timer 1 & Channel 1)
const int IR_LEDC_CHANNEL = 1;
const int IR_LEDC_TIMER   = 1;
const int PWM_FREQ        = 5000;
const int PWM_RES         = 8;
int currentIrDuty         = 0;
bool autoIrMode           = true;
int ldrThreshold          = 1800; // > 1800 = Gelap -> IR ON (25% / PWM 64)

// --- 3. Konfigurasi Pin Kamera OV7670 (DVP 8-bit Grayscale QVGA 320x240) ---
#define PWDN_GPIO_NUM  -1
#define RESET_GPIO_NUM -1
#define XCLK_GPIO_NUM  15
#define SIOD_GPIO_NUM  4
#define SIOC_GPIO_NUM  5
#define Y9_GPIO_NUM    18
#define Y8_GPIO_NUM    12
#define Y7_GPIO_NUM    10
#define Y6_GPIO_NUM    8
#define Y5_GPIO_NUM    9
#define Y4_GPIO_NUM    11
#define Y3_GPIO_NUM    17
#define Y2_GPIO_NUM    16
#define VSYNC_GPIO_NUM 6
#define HREF_GPIO_NUM  7
#define PCLK_GPIO_NUM  13

// --- 4. Parameter ROI Mata (64x32), CLAHE, dan FSM Microsleep (>= 1,5 Detik) ---
#define ROI_W 64
#define ROI_H 32
#define MICROSLEEP_THRESHOLD_MS 1500

// Koordinat pemotongan ROI pada frame QVGA (320x240) - Otomatis melacak mata (Auto-Track) & bisa diklik di Web HUD
volatile int roiCenterX = 160; // Tengah horizontal (0..320)
volatile int roiCenterY = 95;  // Area mata pengemudi (0..240)
volatile int roiBoxW    = 156; // Lebar kotak ROI dinamis (80..224, rasio 2:1 -> tinggi = roiBoxW/2)
volatile bool autoTrackMode = true;  // Aktif otomatis sejak ESP32-S3 dinyalakan!
volatile bool faceLocked    = false; // Status apakah wajah/mata berhasil terkunci oleh Auto-Tracker
volatile int trackTierUsed  = 0;     // 1 = Deep Learning ESP-DL 5-Keypoint, 2 = Binocular Integral Tracker, 0 = Hold/Manual

enum SystemState {
  STATE_AWAKE      = 0, // Mata Terbuka (Siaga / Aman)
  STATE_BLINKING   = 1, // Mata Tertutup < 1,5 Detik (Kedipan Biologis Wajar)
  STATE_MICROSLEEP = 2  // Mata Tertutup >= 1,5 Detik (Bahaya Microsleep -> Buzzer ON!)
};

volatile SystemState currentState = STATE_AWAKE;
volatile unsigned long closedStartTime = 0;
volatile unsigned long currentClosedDurationMs = 0;
volatile float latestProbDrowsy = 0.0f;
volatile bool latestIsEyeClosed = false;
volatile uint32_t latestClaheUs = 0;
volatile uint32_t latestInferUs = 0;
volatile uint32_t latestTotalUs = 0;
volatile uint32_t latestInferMs = 0;
volatile uint32_t latestTotalMs = 0;
volatile float latestFps = 0.0f;
volatile int latestLdrVal = 0;
volatile bool benchmarkMode = false;

// Buffer Citra ROI (64x32) dan CLAHE (64x32); Tensor Input berada di dalam tensor_arena TFLite Micro
uint8_t roiBuffer[ROI_H * ROI_W];
uint8_t claheBuffer[ROI_H * ROI_W];

// --- 5. Objek Layar OLED 0.96" SSD1306 (128x64) ---
#define SCREEN_WIDTH 128
#define SCREEN_HEIGHT 64
Adafruit_SSD1306 display(SCREEN_WIDTH, SCREEN_HEIGHT, &Wire, -1);
bool oledReady   = false;
bool cameraReady = false;
bool buzzerMuted = false; // Opsi mute saat kalibrasi meja jika diperlukan

// HTTP Servers (Port 80 Dashboard & API, Port 81 MJPEG Live Stream)
httpd_handle_t dashboard_httpd = NULL;
httpd_handle_t stream_httpd    = NULL;
volatile bool streamClientActive = false;

#define PART_BOUNDARY "123456789000000000000987654321"
static const char *_STREAM_CONTENT_TYPE = "multipart/x-mixed-replace;boundary=" PART_BOUNDARY;
static const char *_STREAM_BOUNDARY     = "\r\n--" PART_BOUNDARY "\r\n";
static const char *_STREAM_PART         = "Content-Type: image/jpeg\r\nContent-Length: %u\r\n\r\n";

// =========================================================================
// 1. KENDALI ILUMINASI AKTIF INFRAMERAH BERBASIS LDR & INISIALISASI PERIFERAL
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

void checkLdrAndControlIr() {
  long ldrSum = 0;
  for (int i = 0; i < 4; i++) {
    ldrSum += analogRead(PIN_LDR);
    delayMicroseconds(50);
  }
  latestLdrVal = ldrSum / 4;

  if (!autoIrMode) return;

  static unsigned long darkStartTime   = 0;
  static unsigned long brightStartTime = 0;
  const unsigned long DEBOUNCE_DELAY_MS = 5000; // 5 detik stabil bebas flicker

  if (latestLdrVal > ldrThreshold) {
    brightStartTime = 0;
    if (currentIrDuty == 0) {
      if (darkStartTime == 0) {
        darkStartTime = millis();
      } else if (millis() - darkStartTime >= DEBOUNCE_DELAY_MS) {
        darkStartTime = 0;
        setIrDuty(64); // Aktifkan LED IR OSRAM 25% (PWM 64)
        Serial.printf("[AUTO IR] Kabin Gelap Stabil 5s (LDR=%d) -> LED IR AKTIF (25%%)\n", latestLdrVal);
      }
    }
  } else if (latestLdrVal < (ldrThreshold - 400)) {
    darkStartTime = 0;
    if (currentIrDuty > 0) {
      if (brightStartTime == 0) {
        brightStartTime = millis();
      } else if (millis() - brightStartTime >= DEBOUNCE_DELAY_MS) {
        brightStartTime = 0;
        setIrDuty(0); // Matikan LED IR OSRAM
        Serial.printf("[AUTO IR] Kabin Terang Stabil 5s (LDR=%d) -> LED IR MATI (0%%)\n", latestLdrVal);
      }
    }
  } else {
    darkStartTime   = 0;
    brightStartTime = 0;
  }
}

// =========================================================================
// 2. INISIALISASI KAMERA OV7670 (GRAYSCALE 8-BIT QVGA 320x240)
// =========================================================================
bool initCamera() {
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

  config.xclk_freq_hz = 8000000;
  config.pixel_format = PIXFORMAT_GRAYSCALE;
  config.frame_size   = FRAMESIZE_QVGA; // 320x240 piksel
  config.fb_count     = 1;
  config.fb_location  = CAMERA_FB_IN_DRAM;
  config.grab_mode    = CAMERA_GRAB_WHEN_EMPTY;

  esp_err_t err = esp_camera_init(&config);
  if (err != ESP_OK) {
    Serial.printf("[KAMERA] GAGAL inisialisasi OV7670! Error: 0x%x\n", err);
    return false;
  }

  sensor_t *s = esp_camera_sensor_get();
  if (s != nullptr) {
    if (s->set_brightness)    s->set_brightness(s, 0);
    if (s->set_contrast)      s->set_contrast(s, 0);
    if (s->set_whitebal)      s->set_whitebal(s, 1);
    if (s->set_awb_gain)      s->set_awb_gain(s, 1);
    if (s->set_exposure_ctrl) s->set_exposure_ctrl(s, 1);
    if (s->set_gain_ctrl)     s->set_gain_ctrl(s, 1);
    if (s->set_raw_gma)       s->set_raw_gma(s, 1);
  }
  Serial.println("[KAMERA] Sensor OV7670 (Grayscale QVGA 320x240) SIAP!");
  return true;
}

// =========================================================================
// 3. PELACAKAN POSISI MATA OTOMATIS (3-BAND INTEGRAL BINOCULAR EYE DETECTOR)
//    Bebas alokasi Heap (0 byte malloc, memakai ulang s_bufA) & Eksekusi < 0.35 ms
// =========================================================================
static inline int32_t iiRectSum(const int32_t *ii, int x1, int y1, int x2, int y2) {
  return ii[y2 * 81 + x2] - ii[y1 * 81 + x2] - ii[y2 * 81 + x1] + ii[y1 * 81 + x1];
}

void autoTrackEyes(const uint8_t *frame, int fw, int fh) {
  if (!autoTrackMode || fw != 320 || fh != 240) return;

  // 1. Estimasi lantai gelap (persentil ~3%, dibatasi maks 20 agar dinding putih latar belakang
  //    TIDAK menekan kontras wajah dan permukaan abu-abu polos tidak membentuk "mata" palsu)
  int hist8[32] = {0};
  int totalSamples = 0;
  for (int y = 12; y < fh - 16; y += 8) {
    const uint8_t *row = &frame[y * fw];
    for (int x = 24; x < fw - 24; x += 8) {
      hist8[row[x] >> 3]++;
      totalSamples++;
    }
  }
  int p3Thresh = max(1, (totalSamples * 3) / 100);
  int cum = 0, minP = 0;
  for (int b = 0; b < 32; b++) {
    cum += hist8[b];
    if (cum >= p3Thresh) {
      minP = b * 8;
      break;
    }
  }
  minP = min(minP, 20);

  // 2. Bangun Tabel Integral Image 80x60 di dalam s_bufA (4.941 int32, 0 byte RAM tambahan!)
  //    Normalisasi dilakukan secara LOKAL terhadap kecerahan kulit wajah (skinRef) di tiap kandidat,
  //    sehingga 100% kebal terhadap dinding/jendela terang di samping maupun perubahan auto-exposure!
  if (!s_bufA && !initTFLiteMicro()) return;
  int32_t *ii = (int32_t *)s_bufA;
  for (int x = 0; x <= 80; x++) ii[x] = 0;

  for (int y = 0; y < 60; y++) {
    int32_t *prevRow = &ii[y * 81];
    int32_t *currRow = &ii[(y + 1) * 81];
    currRow[0]       = 0;
    int32_t rowSum   = 0;
    int sy           = y * 4;
    const uint8_t *r0 = &frame[sy * fw];
    const uint8_t *r2 = &frame[(sy + 2) * fw];

    for (int x = 0; x < 80; x++) {
      int sx  = x * 4;
      int sum = r0[sx] + r0[sx + 2] + r2[sx] + r2[sx + 2];
      int p   = (sum >> 2) - minP;
      if (p < 0) p = 0;
      rowSum += p;
      currRow[x + 1] = prevRow[x + 1] + rowSum;
    }
  }

  // 3. Evaluasi Geometri Binokular Tahan Kacamata (Bare-Face & Eyeglasses-Invariant):
  //    - Skala binokular penuh (tw = 18..28 sel = 72..112 px) mencegah kunci pada 1 lensa kacamata saja.
  //    - centerBright = max(br, min(mf, ns)): tetap kuat saat bridge kacamata hitam (mf & ns terang),
  //      sekaligus menolak 100% garis rambut atas (di mana br dan mf sama-sama hitam).
  //    - Pipi efektif max(rc, rc2) & max(lc, lc2): tahan bingkai bawah kacamata tebal & bayangannya.
  //    - Jangkar T sub-nasal (ns > ns_sub) & dahi langsung per sisi (rf > re, lf > le):
  //      menolak drift ke satu sisi lensa/pelipis/rambut samping.
  struct ScaleCfg {
    int ew;
    int bw;
    int eh;
  };
  static const ScaleCfg scales[6] = {
      {5, 8, 4}, {6, 8, 4}, {6, 10, 4}, {7, 10, 4}, {7, 12, 5}, {8, 12, 5}};

  float bestTrackScore = -1e9f;
  float bestRawScore   = -1e9f;
  float bestSkinRef    = 100.0f;
  int bestX = -1, bestY = -1, bestW = 148;
  int bestGridX = -1, bestYr = -1, bestYl = -1, bestEW = 5, bestBW = 8, bestEH = 4;

  for (int si = 0; si < 6; si++) {
    int ew       = scales[si].ew;
    int bw       = scales[si].bw;
    int eh       = scales[si].eh;
    int tw       = 2 * ew + bw;
    int hw       = max(2, ew / 2);
    int bwHalf   = bw / 2;
    int bwRem    = bw - bwHalf;
    float invEA  = 1.0f / (float)(ew * eh);
    float invBH1 = 1.0f / (float)(bwHalf * eh);
    float invBH2 = 1.0f / (float)(bwRem * eh);

    // Zona vertikal anatomis mata (y=6..35 -> cy=32..148 px di QVGA)
    for (int y = 6; y < 36; y++) {
      for (int dyL = -2; dyL <= 2; dyL += 2) {
        int yR = y;
        int yL = y + dyL;
        if (yL < 5 || yR < 5 || yL + 2 * eh + 3 >= 59 || yR + 2 * eh + 3 >= 59) continue;

        int fhR_y1 = max(0, yR - 2 * eh);
        int fhR_y2 = max(fhR_y1 + 2, yR - 1);
        int fhL_y1 = max(0, yL - 2 * eh);
        int fhL_y2 = max(fhL_y1 + 2, yL - 1);
        if (yR <= 8 || yL <= 8) {
          fhR_y1 = max(0, yR - eh);
          fhR_y2 = max(fhR_y1 + 1, yR);
          fhL_y1 = max(0, yL - eh);
          fhL_y2 = max(fhL_y1 + 1, yL);
        }
        int fhR_h     = max(1, fhR_y2 - fhR_y1);
        int fhL_h     = max(1, fhL_y2 - fhL_y1);
        float invFER  = 1.0f / (float)(ew * fhR_h);
        float invFEL  = 1.0f / (float)(ew * fhL_h);
        float invFERo = 1.0f / (float)(hw * fhR_h);
        float invFELo = 1.0f / (float)(hw * fhL_h);
        float invFBR  = 1.0f / (float)(bwHalf * fhR_h);
        float invFBL  = 1.0f / (float)(bwRem * fhL_h);

        int chR_y1   = yR + eh;
        int chR_y2   = min(58, yR + 2 * eh + 2);
        int chR_h    = chR_y2 - chR_y1;
        int chL_y1   = yL + eh;
        int chL_y2   = min(58, yL + 2 * eh + 2);
        int chL_h    = chL_y2 - chL_y1;
        if (chR_h < 2 || chL_h < 2) continue;

        float invCER  = 1.0f / (float)(ew * chR_h);
        float invCEL  = 1.0f / (float)(ew * chL_h);
        float invCERo = 1.0f / (float)(hw * chR_h);
        float invCELo = 1.0f / (float)(hw * chL_h);
        float invCBR  = 1.0f / (float)(bwHalf * chR_h);
        float invCBL  = 1.0f / (float)(bwRem * chL_h);

        int mcR_y1    = chR_y2;
        int mcR_y2    = min(60, chR_y2 + eh + 2);
        int mcR_h     = max(1, mcR_y2 - mcR_y1);
        int mcL_y1    = chL_y2;
        int mcL_y2    = min(60, chL_y2 + eh + 2);
        int mcL_h     = max(1, mcL_y2 - mcL_y1);
        int mcB_y1    = (mcR_y1 + mcL_y1) >> 1;
        int mcB_y2    = (mcR_y2 + mcL_y2) >> 1;
        int mcB_h     = max(1, mcB_y2 - mcB_y1);
        float invMER  = 1.0f / (float)(ew * mcR_h);
        float invMEL  = 1.0f / (float)(ew * mcL_h);
        float invMERo = 1.0f / (float)(hw * mcR_h);
        float invMELo = 1.0f / (float)(hw * mcL_h);
        float invMB   = 1.0f / (float)(bw * mcB_h);

        int yB   = (yR + yL) >> 1;
        int xMin = max(1, (int)(16.0f - 0.5f * tw));
        int xMax = min(79 - tw, (int)(64.0f - 0.5f * tw));

        for (int x = xMin; x <= xMax; x++) {
          int x_br  = x + ew;
          int x_mid = x_br + bwHalf;
          int x_le  = x + ew + bw;

          // Early-reject tercepat: kedua soket mata tidak boleh lebih terang dari ambang atas
          float re = iiRectSum(ii, x, yR, x_br, yR + eh) * invEA;
          if (re > 105.0f) continue;
          float le = iiRectSum(ii, x_le, yL, x + tw, yL + eh) * invEA;
          if (le > 105.0f) continue;

          // Pipi atas & pipi bawah (tahan bingkai bawah kacamata tebal)
          float rc  = iiRectSum(ii, x, chR_y1, x_br, chR_y2) * invCER;
          float lc  = iiRectSum(ii, x_le, chL_y1, x + tw, chL_y2) * invCEL;
          float rc2 = iiRectSum(ii, x, mcR_y1, x_br, mcR_y2) * invMER;
          float lc2 = iiRectSum(ii, x_le, mcL_y1, x + tw, mcL_y2) * invMEL;
          if (rc2 < 36.0f || lc2 < 36.0f) continue;

          float rc_o  = iiRectSum(ii, x, chR_y1, x + hw, chR_y2) * invCERo;
          float lc_o  = iiRectSum(ii, x + tw - hw, chL_y1, x + tw, chL_y2) * invCELo;
          float rc2_o = iiRectSum(ii, x, mcR_y1, x + hw, mcR_y2) * invMERo;
          float lc2_o = iiRectSum(ii, x + tw - hw, mcL_y1, x + tw, mcL_y2) * invMELo;
          if (rc2_o < 36.0f || lc2_o < 36.0f) continue;

          // Hidung di bawah jembatan (ns) & area sub-nasal/lubang hidung (ns_sub)
          float ns1    = iiRectSum(ii, x_br, chR_y1, x_mid, chR_y2) * invCBR;
          float ns2    = iiRectSum(ii, x_mid, chL_y1, x_le, chL_y2) * invCBL;
          float ns     = max(ns1, ns2);
          float ns_sub = iiRectSum(ii, x_br, mcB_y1, x_le, mcB_y2) * invMB;

          // Dahi di atas mata & glabella tengah (termasuk sudut dahi luar untuk menolak rambut samping)
          float rf   = iiRectSum(ii, x, fhR_y1, x_br, fhR_y2) * invFER;
          float lf   = iiRectSum(ii, x_le, fhL_y1, x + tw, fhL_y2) * invFEL;
          float rf_o = iiRectSum(ii, x, fhR_y1, x + hw, fhR_y2) * invFERo;
          float lf_o = iiRectSum(ii, x + tw - hw, fhL_y1, x + tw, fhL_y2) * invFELo;
          float mf1  = iiRectSum(ii, x_br, fhR_y1, x_mid, fhR_y2) * invFBR;
          float mf2  = iiRectSum(ii, x_mid, fhL_y1, x_le, fhL_y2) * invFBL;
          float mf   = max(mf1, mf2);

          // Batang hidung sejajar mata (terang saat tanpa kacamata, gelap saat bingkai kacamata hitam)
          float br1 = iiRectSum(ii, x_br, yB, x_mid, yB + eh) * invBH1;
          float br2 = iiRectSum(ii, x_mid, yB, x_le, yB + eh) * invBH2;
          float br  = max(br1, br2);

          float effRC  = max(rc, rc2);
          float effLC  = max(lc, lc2);
          float effRCo = max(rc_o, rc2_o);
          float effLCo = max(lc_o, lc2_o);

          // Referensi kecerahan kulit wajah LOKAL (kebal dinding putih terang di latar belakang!)
          float cheekAvg = 0.50f * (effRC + effLC);
          float skinRef  = (yB >= 11)
                               ? (0.25f * mf + 0.35f * ns + 0.40f * cheekAvg)
                               : (0.45f * ns + 0.55f * cheekAvg);
          if (skinRef < 48.0f) continue;

          float invS     = 1.0f / skinRef;
          float n_re     = re * invS;
          float n_le     = le * invS;
          float n_br     = br * invS;
          float n_ns     = ns * invS;
          float n_mf     = mf * invS;
          float n_ns_sub = ns_sub * invS;
          float n_rf     = rf * invS;
          float n_lf     = lf * invS;
          float n_rfo    = rf_o * invS;
          float n_lfo    = lf_o * invS;
          float n_rc     = rc * invS;
          float n_lc     = lc * invS;
          float n_rc2    = rc2 * invS;
          float n_lc2    = lc2 * invS;
          float n_eRC    = effRC * invS;
          float n_eLC    = effLC * invS;
          float n_eRCo   = effRCo * invS;
          float n_eLCo   = effLCo * invS;

          // 1. Keseimbangan soket mata & tolak gumpalan rambut hitam pekat
          if (n_re > 0.76f || n_le > 0.76f || fabsf(n_re - n_le) > 0.28f) continue;
          if (n_re < 0.16f && n_le < 0.16f && n_mf < 0.75f) continue;

          // 2. Proteksi garis rambut & rambut samping langsung per sisi dahi (tanpa meminjam mf!)
          if (yB >= 12) {
            if (n_mf < 0.70f || n_rf < 0.34f || n_lf < 0.34f) continue;
            if (n_mf < n_br * 0.70f) continue;
            if (n_rfo < 0.24f || n_lfo < 0.24f) continue;
            if (rf < re + 2.0f || lf < le + 2.0f) continue;
          } else {
            if (n_mf < 0.38f || mf < re + 8.0f || mf < le + 8.0f) continue;
            if (n_ns < 0.95f) continue;
            if (rf < 10.0f && lf < 10.0f) continue;
            if ((lf < le - 4.0f && rf < re - 4.0f) || (lf < le - 8.0f) || (rf < re - 16.0f && yB >= 10)) continue;
          }
          if (n_ns < 0.76f) continue;

          // 3. Proteksi kulit pipi & pipi luar (menolak pelipis/pintu, tetap toleran cahaya samping)
          if (n_eRC < 0.58f || n_eLC < 0.58f || n_eRCo < 0.56f || n_eLCo < 0.56f) continue;
          if (n_rc2 < 0.55f || n_lc2 < 0.55f || (rc2_o * invS) < 0.54f || (lc2_o * invS) < 0.54f) continue;
          if (n_rc < 0.38f || n_lc < 0.38f) continue;

          // 4. Konsistensi gradien pencahayaan dahi vs pipi
          float df = n_rf - n_lf;
          float dc = n_eRC - n_eLC;
          if (yB >= 12 && ((df > 0.32f && dc < -0.20f) || (df < -0.32f && dc > 0.20f))) continue;

          // 5. Prominensi tengah anti-garis-rambut: max(n_br, min(n_mf, n_ns))
          float centerBright = (yB >= 12)
                                   ? max(n_br, min(n_mf, n_ns))
                                   : max(n_br, min(n_mf * 1.45f, n_ns));

          if ((centerBright - n_re) < 0.22f || (centerBright - n_le) < 0.22f) continue;
          if ((n_eRC - n_re) < 0.22f || (n_eLC - n_le) < 0.22f) continue;
          if ((n_eRCo - n_re) < 0.16f || (n_eLCo - n_le) < 0.16f) continue;

          // Batasi lantai gelap mata efektif di 0.30 agar rambut hitam pekat (0.05) tidak pernah mengalahkan mata asli
          float c_re        = max(0.30f, n_re);
          float c_le        = max(0.30f, n_le);
          float dipR        = centerBright - c_re;
          float dipL        = centerBright - c_le;
          float cheekR      = n_eRC - c_re;
          float cheekL      = n_eLC - c_le;
          float outerCheekR = n_eRCo - c_re;
          float outerCheekL = n_eLCo - c_le;
          float fhR         = n_rf - c_re;
          float fhL         = n_lf - c_le;
          float minFh       = (yB >= 12) ? max(0.0f, min(fhR, fhL))
                                         : max(0.0f, 0.50f * (n_rf + n_lf) - 0.50f * (c_re + c_le));

          // 6. Jangkar T sub-nasal (ns > ns_sub): memusatkan kotak tepat di antara kedua mata,
          //    menolak geser ke satu lensa kacamata di mana ns_sub jatuh ke pipi terang!
          float nostrilDrop      = max(0.0f, min(0.48f, n_ns - n_ns_sub));
          float flankCheek       = max(0.0f, min(0.35f, min(n_rc2, n_lc2) - n_ns_sub));
          float cheekInCenterPen = max(0.0f, n_ns_sub - n_ns - 0.05f) * 3.0f +
                                   max(0.0f, n_ns_sub - max(n_rc2, n_lc2) + 0.05f) * 1.2f;
          float noseCenterScore  = nostrilDrop * 1.6f + flankCheek * 0.9f - cheekInCenterPen;

          float outerFhBonus  = (yB >= 12) ? (min(n_rfo, n_lfo) * 0.85f) : 0.15f;
          float hairEyePen    = (max(0.0f, 0.22f - n_re) + max(0.0f, 0.22f - n_le)) * 1.8f;
          float minDip        = min(dipR, dipL);
          float minCheek      = min(cheekR, cheekL);
          float minOuterCheek = min(outerCheekR, outerCheekL);
          float absContrast   = min(1.0f, (skinRef - 0.50f * (re + le)) / 52.0f);

          float candX              = (x + 0.5f * tw) * 4.0f;
          float candY              = (0.5f * (yR + yL) + 0.5f * eh) * 4.0f;
          float centerPriorPenalty = fabsf(candX - 160.0f) * 0.0003f + fabsf(candY - 104.0f) * 0.0005f;

          float rawScore = ((minDip * 1.5f + 0.50f * (dipR + dipL)) +
                            (minCheek * 1.6f + 0.50f * (cheekR + cheekL)) +
                            (minOuterCheek * 1.2f) +
                            (minFh * 0.9f + outerFhBonus) +
                            noseCenterScore -
                            fabsf(n_re - n_le) * 1.1f -
                            hairEyePen) *
                               absContrast -
                           centerPriorPenalty;

          float trackScore = rawScore;
          if (faceLocked) {
            float dist = hypotf(candX - roiCenterX, candY - roiCenterY);
            trackScore -= min(0.22f, dist * 0.0025f);
          }

          if (trackScore > bestTrackScore) {
            bestTrackScore = trackScore;
            bestRawScore   = rawScore;
            bestSkinRef    = skinRef;
            bestGridX      = x;
            bestYr         = yR;
            bestYl         = yL;
            bestEW         = ew;
            bestBW         = bw;
            bestEH         = eh;
          }
        }
      }
    }
  }

  // 3b. Koreksi Step-Down Alis-ke-Mata (dy = 0 .. eh-1):
  //     Memakai centerBright = max(br, min(mf, ns)) & pipi efektif max(rc, rc2) agar konsisten saat berkacamata!
  if (bestGridX >= 0) {
    int x        = bestGridX;
    int yR       = bestYr;
    int yL       = bestYl;
    int ew       = bestEW;
    int bw       = bestBW;
    int eh       = bestEH;
    int tw       = 2 * ew + bw;
    int bwHalf   = bw / 2;
    int bwRem    = bw - bwHalf;
    int x_br     = x + ew;
    int x_mid    = x_br + bwHalf;
    int x_le     = x + ew + bw;
    float invEA  = 1.0f / (float)(ew * eh);
    int bestDy   = 0;
    float bestEyeSocketScore = -1e9f;

    for (int dy = 0; dy < eh; dy++) {
      int yr_s = yR + dy;
      int yl_s = yL + dy;
      if (yl_s + 2 * eh + 2 >= 59 || yr_s + 2 * eh + 2 >= 59) break;
      float re_s = iiRectSum(ii, x, yr_s, x_br, yr_s + eh) * invEA;
      float le_s = iiRectSum(ii, x_le, yl_s, x + tw, yl_s + eh) * invEA;
      int yb_s   = (yr_s + yl_s) >> 1;
      float br1  = iiRectSum(ii, x_br, yb_s, x_mid, yb_s + eh) / (float)(bwHalf * eh);
      float br2  = iiRectSum(ii, x_mid, yb_s, x_le, yb_s + eh) / (float)(bwRem * eh);
      float br_s = max(br1, br2);

      int ch_h    = eh + 1;
      float rc_s  = iiRectSum(ii, x, yr_s + eh, x_br, yr_s + eh + ch_h) / (float)(ew * ch_h);
      float lc_s  = iiRectSum(ii, x_le, yl_s + eh, x + tw, yl_s + eh + ch_h) / (float)(ew * ch_h);
      int mc_y2r  = min(60, yr_s + 2 * eh + 3);
      int mc_y2l  = min(60, yl_s + 2 * eh + 3);
      float rc2_s = iiRectSum(ii, x, yr_s + eh + ch_h, x_br, mc_y2r) / (float)(ew * max(1, mc_y2r - (yr_s + eh + ch_h)));
      float lc2_s = iiRectSum(ii, x_le, yl_s + eh + ch_h, x + tw, mc_y2l) / (float)(ew * max(1, mc_y2l - (yl_s + eh + ch_h)));
      float ns_s  = max(
          iiRectSum(ii, x_br, yr_s + eh, x_mid, yr_s + eh + ch_h) / (float)(bwHalf * ch_h),
          iiRectSum(ii, x_mid, yl_s + eh, x_le, yl_s + eh + ch_h) / (float)(bwRem * ch_h));

      int brw_r_y1 = max(0, yr_s - eh);
      int brw_l_y1 = max(0, yl_s - eh);
      float brw_r  = iiRectSum(ii, x, brw_r_y1, x_br, yr_s) / (float)(ew * max(1, yr_s - brw_r_y1));
      float brw_l  = iiRectSum(ii, x_le, brw_l_y1, x + tw, yl_s) / (float)(ew * max(1, yl_s - brw_l_y1));

      int fht_r_y1 = max(0, yr_s - 2 * eh);
      int fht_l_y1 = max(0, yl_s - 2 * eh);
      float fht_r  = iiRectSum(ii, x, fht_r_y1, x_br, max(1, brw_r_y1)) / (float)(ew * max(1, max(1, brw_r_y1) - fht_r_y1));
      float fht_l  = iiRectSum(ii, x_le, fht_l_y1, x + tw, max(1, brw_l_y1)) / (float)(ew * max(1, max(1, brw_l_y1) - fht_l_y1));

      int mf_r_y2 = max(1, yr_s - 1);
      int mf_l_y2 = max(1, yl_s - 1);
      float mf_s  = max(
          iiRectSum(ii, x_br, fht_r_y1, x_mid, mf_r_y2) / (float)(bwHalf * max(1, mf_r_y2 - fht_r_y1)),
          iiRectSum(ii, x_mid, fht_l_y1, x_le, mf_l_y2) / (float)(bwRem * max(1, mf_l_y2 - fht_l_y1)));

      float cb_s  = (yb_s >= 12) ? max(br_s, min(mf_s, ns_s)) : max(br_s, min(mf_s * 1.45f, ns_s));
      float erc_s = max(rc_s, rc2_s);
      float elc_s = max(lc_s, lc2_s);

      bool hasTrueBrowAbove = (yr_s >= 12 && brw_r < 0.78f * fht_r && brw_l < 0.78f * fht_l &&
                               fht_r > 35.0f && fht_l > 35.0f && dy >= 1);
      float browAboveBonus  = hasTrueBrowAbove ? (0.25f * bestSkinRef) : 0.0f;

      if (re_s < 0.76f * bestSkinRef && le_s < 0.76f * bestSkinRef &&
          (cb_s - re_s) > 0.20f * bestSkinRef && (cb_s - le_s) > 0.20f * bestSkinRef) {
        float socketScore = (erc_s - re_s) + (elc_s - le_s) +
                            0.8f * ((cb_s - re_s) + (cb_s - le_s)) + browAboveBonus -
                            fabsf(re_s - le_s) * 1.1f;
        if (socketScore > bestEyeSocketScore) {
          bestEyeSocketScore = socketScore;
          bestDy             = dy;
        }
      }
    }

    yR += bestDy;
    yL += bestDy;
    bestX = (int)((x + 0.5f * tw) * 4.0f + 0.5f);
    bestY = (int)((0.5f * (yR + yL) + 0.5f * eh) * 4.0f + 0.5f);
    bestW = constrain((int)(tw * 4 * 1.60f) & ~1, 140, 192);
  }

  // 4. Filter Temporal Adaptif + Proteksi Anti-Drift Kedipan (Tanpa Deadlock Saat Duduk Berpindah!)
  static int jumpConfirmCount = 0;
  static int missCount        = 0;
  static int lastDetX         = 160;
  static int lastDetY         = 95;

  if (bestX >= 0 && bestRawScore >= 2.75f) {
    missCount  = 0;
    int halfW  = bestW / 2;
    int halfH  = bestW / 4;
    int detX   = constrain(bestX, max(halfW, 56), min(fw - halfW, 264));
    int detY   = constrain(bestY, max(halfH, 36), min(fh - halfH, 168));

    // Proteksi kedipan/microsleep:
    // Tahan posisi saat mata benar-benar tertutup di tempat (<= 24 px atau drift naik ke alis),
    // namun jika wajah berpindah posisi duduk secara nyata (> 24 px) dengan skor kuat (>= 3.55), tetap lacak!
    if (faceLocked && (latestIsEyeClosed || latestProbDrowsy >= 0.48f)) {
      int dxHold           = detX - roiCenterX;
      int dyHold           = detY - roiCenterY;
      float holdDist       = hypotf((float)dxHold, (float)dyHold);
      bool isEyebrowDrift  = (abs(dxHold) <= 22) && (dyHold < 0) && ((-dyHold) <= 28);
      bool isRelocatedFace = (holdDist > 24.0f) && !isEyebrowDrift && (bestRawScore >= 3.55f);
      if (!isRelocatedFace) {
        trackTierUsed = 1;
        return;
      }
    }

    float candDelta = hypotf((float)(detX - lastDetX), (float)(detY - lastDetY));
    lastDetX        = detX;
    lastDetY        = detY;

    if (!faceLocked) {
      roiCenterX       = detX;
      roiCenterY       = detY;
      roiBoxW          = bestW;
      faceLocked       = true;
      jumpConfirmCount = 0;
    } else {
      int dx         = detX - roiCenterX;
      int dy         = detY - roiCenterY;
      float jumpDist = hypotf((float)dx, (float)dy);

      if (jumpDist > 20.0f) {
        if (candDelta <= 22.0f) {
          jumpConfirmCount++;
        } else {
          jumpConfirmCount = 1;
        }
        if (jumpConfirmCount >= 2) {
          roiCenterX       = constrain((int)roundf(0.65f * detX + 0.35f * roiCenterX), max(halfW, 56), min(fw - halfW, 264));
          roiCenterY       = constrain((int)roundf(0.65f * detY + 0.35f * roiCenterY), max(halfH, 36), min(fh - halfH, 168));
          roiBoxW          = constrain(((int)roundf(0.45f * bestW + 0.55f * roiBoxW)) & ~1, 140, 192);
          jumpConfirmCount = 2;
        }
      } else {
        jumpConfirmCount  = 0;
        const float alpha = 0.45f;
        int stepX         = (abs(dx) <= 1) ? 0 : constrain((int)roundf(alpha * dx), -10, 10);
        int stepY         = (abs(dy) <= 1) ? 0 : constrain((int)roundf(alpha * dy), -8, 8);
        int newW          = ((int)roundf(0.30f * bestW + 0.70f * roiBoxW)) & ~1;

        if (stepX != 0) roiCenterX = constrain(roiCenterX + stepX, max(halfW, 56), min(fw - halfW, 264));
        if (stepY != 0) roiCenterY = constrain(roiCenterY + stepY, max(halfH, 36), min(fh - halfH, 168));
        if (abs(newW - roiBoxW) >= 2) roiBoxW = constrain(newW, 140, 192);
      }
    }
    trackTierUsed = 1;
  } else {
    jumpConfirmCount = 0;
    if (faceLocked) {
      missCount++;
      int unlockThresh = latestIsEyeClosed ? 24 : 12;
      if (missCount >= unlockThresh) {
        faceLocked    = false;
        trackTierUsed = 0;
        missCount     = 0;
      }
    }
  }
}

// =========================================================================
// 4. PRAPENGOLAHAN CITRA: PEMOTONGAN ROI MATA (64x32) & METODE CLAHE (4x4)
// =========================================================================
void extractEyeROI(const uint8_t *frame, int fw, int fh, uint8_t *roiOut) {
  int boxW   = constrain((int)roiBoxW & ~1, 80, 224);
  int boxH   = boxW / 2; // Rasio mutlak 2:1 (sesuai tensor 64x32)
  int startX = constrain((int)roiCenterX - (boxW / 2), 0, fw - boxW);
  int startY = constrain((int)roiCenterY - (boxH / 2), 0, fh - boxH);

  // Resampling presisi tinggi (Area/Sub-pixel Averaging) dari (boxW x boxH) ke (64 x 32)
  for (int y = 0; y < ROI_H; y++) {
    int sy0 = startY + (y * boxH) / ROI_H;
    int sy1 = startY + ((y + 1) * boxH - 1) / ROI_H;
    int syMid = (sy0 + sy1) >> 1;
    const uint8_t *r0 = &frame[sy0 * fw];
    const uint8_t *r1 = &frame[syMid * fw];
    const uint8_t *r2 = &frame[sy1 * fw];

    for (int x = 0; x < ROI_W; x++) {
      int sx0 = startX + (x * boxW) / ROI_W;
      int sx1 = startX + ((x + 1) * boxW - 1) / ROI_W;
      int sxMid = (sx0 + sx1) >> 1;

      int sum = r0[sx0] + r0[sxMid] + r0[sx1] +
                r1[sx0] + (r1[sxMid] << 1) + r1[sx1] +
                r2[sx0] + r2[sxMid] + r2[sx1];
      roiOut[y * ROI_W + x] = (uint8_t)((sum + 5) / 10);
    }
  }
}

void applyCLAHE_64x32(const uint8_t *src, uint8_t *dst, float clipLimit) {
  const int gx = 4, gy = 4;
  const int tw = 16, th = 8; // 64/4 = 16, 32/4 = 8 (128 piksel per ubin)
  const int nPix = tw * th;
  const int clipThresh = max(1, (int)(clipLimit * nPix / 256.0f + 0.5f));
  uint8_t cdfs[4][4][256];

  // 1. Hitung Histogram Lokal, Kliping (clipLimit=2.0), & CDF tiap Ubin (4x4)
  for (int r = 0; r < gy; r++) {
    for (int c = 0; c < gx; c++) {
      int hist[256] = {0};
      for (int ty = 0; ty < th; ty++) {
        const uint8_t *rowPtr = &src[(r * th + ty) * ROI_W + (c * tw)];
        for (int tx = 0; tx < tw; tx++) {
          hist[rowPtr[tx]]++;
        }
      }
      int excess = 0;
      for (int i = 0; i < 256; i++) {
        if (hist[i] > clipThresh) {
          excess += (hist[i] - clipThresh);
          hist[i] = clipThresh;
        }
      }
      int redist = excess / 256;
      int rem    = excess % 256;
      int cum    = 0;
      for (int i = 0; i < 256; i++) {
        hist[i] += redist + (i < rem ? 1 : 0);
        cum += hist[i];
        int val = (cum * 255 + (nPix / 2)) / nPix;
        cdfs[r][c][i] = (uint8_t)(val > 255 ? 255 : val);
      }
    }
  }

  // 2. Interpolasi Bilinear Antar-Ubin
  for (int y = 0; y < ROI_H; y++) {
    float fy  = ((float)y / th) - 0.5f;
    int y1    = (int)floorf(fy);
    int y2    = y1 + 1;
    float wy2 = fy - y1;
    float wy1 = 1.0f - wy2;
    int cy1   = constrain(y1, 0, gy - 1);
    int cy2   = constrain(y2, 0, gy - 1);

    for (int x = 0; x < ROI_W; x++) {
      float fx  = ((float)x / tw) - 0.5f;
      int x1    = (int)floorf(fx);
      int x2    = x1 + 1;
      float wx2 = fx - x1;
      float wx1 = 1.0f - wx2;
      int cx1   = constrain(x1, 0, gx - 1);
      int cx2   = constrain(x2, 0, gx - 1);

      uint8_t p  = src[y * ROI_W + x];
      float v11  = cdfs[cy1][cx1][p];
      float v21  = cdfs[cy1][cx2][p];
      float v12  = cdfs[cy2][cx1][p];
      float v22  = cdfs[cy2][cx2][p];
      float val  = wy1 * (wx1 * v11 + wx2 * v21) + wy2 * (wx1 * v12 + wx2 * v22);
      dst[y * ROI_W + x] = (uint8_t)constrain((int)(val + 0.5f), 0, 255);
    }
  }
}

// =========================================================================
// 4. INFERENSI MODEL TINY-CNN BASELINE FP32 (SINGLE-PASS FLOAT32)
// =========================================================================
float runDrowsinessInference(const uint8_t *claheImg) {
  // Penyelarasan vertikal ringan (+-2 baris) SEBELUM inferensi hanya jika terlihat kontras
  // lembah pupil terbuka yang kuat, menjaga akurasi CNN dengan 1x pass inferensi tanpa menggeser roiCenterX/Y.
  int bestR     = 15;
  float bestVal = -1e9f;
  for (int r = 11; r <= 19; r++) {
    int sumRE = 0, sumBR = 0, sumLE = 0;
    for (int y = r - 1; y <= r + 1; y++) {
      const uint8_t *row = &claheImg[y * ROI_W];
      for (int x = 10; x < 25; x++) sumRE += row[x];
      for (int x = 27; x < 37; x++) sumBR += row[x];
      for (int x = 39; x < 54; x++) sumLE += row[x];
    }
    float re = (float)sumRE * (1.0f / 45.0f);
    float br = (float)sumBR * (1.0f / 30.0f);
    float le = (float)sumLE * (1.0f / 45.0f);

    int sumRC = 0, sumLC = 0;
    for (int y = r + 3; y <= r + 6; y++) {
      const uint8_t *row = &claheImg[y * ROI_W];
      for (int x = 10; x < 25; x++) sumRC += row[x];
      for (int x = 39; x < 54; x++) sumLC += row[x];
    }
    float rc = (float)sumRC * (1.0f / 60.0f);
    float lc = (float)sumLC * (1.0f / 60.0f);

    float dip   = br - 0.5f * (re + le);
    float cheek = 0.5f * (rc + lc) - 0.5f * (re + le);
    float score = dip * 1.2f + cheek * 1.5f - (float)abs(r - 15) * 3.0f;
    if (score > bestVal) {
      bestVal = score;
      bestR   = r;
    }
  }

  int dy = constrain(bestR - 15, -2, 2);
  if (abs(dy) >= 2 && bestVal > 32.0f) {
    uint8_t alignedClahe[ROI_W * ROI_H];
    for (int y = 0; y < ROI_H; y++) {
      int sy = constrain(y + dy, 0, ROI_H - 1);
      memcpy(&alignedClahe[y * ROI_W], &claheImg[sy * ROI_W], ROI_W);
    }
    return tinycnn_invoke_fp32(alignedClahe);
  }

  // Inferensi tunggal (Single-Pass) pada tensor CLAHE 64x32 -> Latensi konsisten di semua state FSM
  return tinycnn_invoke_fp32(claheImg);
}

// =========================================================================
// 5. PENYARINGAN TEMPORAL FSM (>= 1,5 DETIK) & KENDALI ACTIVE BUZZER
// =========================================================================
void updateFSMAndBuzzer(bool isEyeClosed, unsigned long nowMs) {
  if (!isEyeClosed) {
    if (currentState == STATE_BLINKING) {
      unsigned long blinkDurMs = nowMs - closedStartTime;
      Serial.printf("[FSM-EVENT] KEDIP NORMAL | Durasi Tutup: %lu ms (< 1500 ms) | Transisi: AWAKE -> BLINKING -> AWAKE | Buzzer: OFF\n",
                    blinkDurMs);
    } else if (currentState == STATE_MICROSLEEP) {
      unsigned long totalClosedMs = nowMs - closedStartTime;
      Serial.printf("[FSM-EVENT] PULIH KE SIAGA | Total Tutup Mata: %lu ms | Transisi: MICROSLEEP -> AWAKE | Buzzer: OFF\n",
                    totalClosedMs);
    }
    currentState            = STATE_AWAKE;
    closedStartTime         = 0;
    currentClosedDurationMs = 0;
    digitalWrite(PIN_BUZZER, LOW);
  } else {
    if (currentState == STATE_AWAKE) {
      currentState            = STATE_BLINKING;
      closedStartTime         = nowMs;
      currentClosedDurationMs = 0;
      digitalWrite(PIN_BUZZER, LOW);
    } else {
      currentClosedDurationMs = nowMs - closedStartTime;
      if (currentClosedDurationMs >= MICROSLEEP_THRESHOLD_MS) {
        if (currentState != STATE_MICROSLEEP) {
          Serial.printf("[FSM-EVENT] MICROSLEEP TERVALIDASI! | Waktu Pemicuan Alarm: %lu ms (>= 1500 ms) | Transisi: AWAKE -> BLINKING -> MICROSLEEP | Buzzer: %s\n",
                        currentClosedDurationMs, buzzerMuted ? "MUTE" : "ON");
        }
        currentState = STATE_MICROSLEEP;
        digitalWrite(PIN_BUZZER, buzzerMuted ? LOW : HIGH);
      } else {
        currentState = STATE_BLINKING;
        digitalWrite(PIN_BUZZER, LOW);
      }
    }
  }
}

// =========================================================================
// 6. LAYAR OLED 0,96 INCI SSD1306 (400 kHz FAST I2C & THROTTLED 4 Hz)
// =========================================================================
bool initOLED() {
  Wire.setTimeOut(30);
  Wire.begin(PIN_OLED_SDA, PIN_OLED_SCL, 400000); // 400 kHz Fast I2C (~4x lebih cepat)

  Wire.beginTransmission(0x3C);
  byte error   = Wire.endTransmission();
  byte address = 0x3C;
  if (error != 0) {
    Wire.beginTransmission(0x3D);
    error   = Wire.endTransmission();
    address = 0x3D;
  }
  if (error != 0) {
    Serial.println("[OLED] Layar OLED tidak terdeteksi di alamat 0x3C/0x3D.");
    return false;
  }
  if (!display.begin(SSD1306_SWITCHCAPVCC, address)) {
    return false;
  }
  Wire.setClock(400000);

  display.clearDisplay();
  display.setTextColor(SSD1306_WHITE);
  display.setTextSize(1);
  display.setCursor(8, 10);
  display.println("TINYML DROWSINESS");
  display.setCursor(14, 26);
  display.println("DETECTION SYSTEM");
  display.setCursor(12, 44);
  display.println("ESP32-S3 FP32 CNN");
  display.display();
  Serial.printf("[OLED] SSD1306 Aktif di 0x%02X (SDA:%d, SCL:%d @ 400kHz)\n", address, PIN_OLED_SDA, PIN_OLED_SCL);
  return true;
}

void updateOLEDDashboard(bool isClosed, float prob, SystemState st, uint32_t latMs) {
  if (!oledReady) return;

  // Throttle refresh OLED maksimal setiap 250 ms (4 Hz) atau seketika jika state FSM berubah,
  // agar bus I2C tidak memblokir CPU/Wi-Fi pada setiap frame kamera.
  static unsigned long lastOledUpdateMs = 0;
  static SystemState lastOledState      = STATE_AWAKE;
  unsigned long nowMs                   = millis();
  if (st == lastOledState && (nowMs - lastOledUpdateMs < 250)) {
    return;
  }
  lastOledUpdateMs = nowMs;
  lastOledState    = st;

  display.clearDisplay();
  display.setTextSize(1);
  display.setTextColor(SSD1306_WHITE);

  // Baris 1: Header + Latensi & FPS
  display.setCursor(0, 0);
  display.printf("FP32 DMS %3lums %.1fF", (unsigned long)latMs, latestFps);
  display.drawLine(0, 9, 127, 9, SSD1306_WHITE);

  // Baris 2: Status Klasifikasi Mata + Confidence
  display.setCursor(0, 12);
  display.printf("Mata: %s (%.0f%%)", isClosed ? "TERTUTUP" : "TERBUKA ", prob * 100.0f);

  // Baris 3: Status FSM + Durasi Tutup
  display.setCursor(0, 23);
  if (st == STATE_AWAKE) {
    display.print("FSM : SIAGA (AMAN)");
  } else if (st == STATE_BLINKING) {
    display.printf("FSM : KEDIP (%.1fs)", currentClosedDurationMs / 1000.0f);
  } else {
    display.printf("FSM : KANTUK!(%.1fs)", currentClosedDurationMs / 1000.0f);
  }

  display.drawLine(0, 33, 127, 33, SSD1306_WHITE);

  // Baris 4: Sensor LDR & Duty Cycle LED IR OSRAM
  int irPct = (currentIrDuty * 100) / 255;
  display.setCursor(0, 36);
  display.printf("LDR:%-4d IR:%d%%%s", latestLdrVal, irPct, autoIrMode ? "(A)" : "(M)");

  // Baris 5: Status Buzzer & IP Web HUD
  display.setCursor(0, 46);
  display.printf("Buzzer: %s", (st == STATE_MICROSLEEP) ? "AKTIF (ON)!" : "SIAGA (OFF)");

  display.setCursor(0, 56);
  if (WiFi.status() == WL_CONNECTED) {
    display.printf("IP:%s", WiFi.localIP().toString().c_str());
  } else {
    display.printf("AP:%s", WiFi.softAPIP().toString().c_str());
  }

  display.display();
}

// =========================================================================
// 7. MENGGAMBAR KOTAK ROI PADA FRAME LIVE STREAM (VISUALISASI WEB HUD)
// =========================================================================
void drawROIBoundingBoxOnFrame(uint8_t *frame, int fw, int fh) {
  int boxW   = constrain((int)roiBoxW & ~1, 80, 224);
  int boxH   = boxW / 2;
  int startX = constrain((int)roiCenterX - (boxW / 2), 0, fw - boxW);
  int startY = constrain((int)roiCenterY - (boxH / 2), 0, fh - boxH);
  int endX   = startX + boxW - 1;
  int endY   = startY + boxH - 1;

  uint8_t borderColor = (currentState == STATE_MICROSLEEP) ? 255 : 235;
  for (int x = startX; x <= endX; x++) {
    frame[startY * fw + x]       = borderColor;
    frame[(startY + 1) * fw + x] = 0;
    frame[endY * fw + x]         = borderColor;
    frame[(endY - 1) * fw + x]   = 0;
  }
  for (int y = startY; y <= endY; y++) {
    frame[y * fw + startX]       = borderColor;
    frame[y * fw + (startX + 1)] = 0;
    frame[y * fw + endX]         = borderColor;
    frame[y * fw + (endX - 1)]   = 0;
  }
}

// =========================================================================
// 8. WEB DASHBOARD REAL-TIME (LIVE STREAM + AUTO-TRACK + PREVIEW CLAHE 64x32)
// =========================================================================
const char INDEX_HTML[] PROGMEM = R"rawliteral(
<!DOCTYPE html>
<html lang="id">
<head>
  <meta charset="UTF-8">
  <meta name="viewport" content="width=device-width, initial-scale=1.0">
  <title>ESP32-S3 TinyML Drowsiness Detection HUD (FP32)</title>
  <style>
    :root {
      --bg: #080c14; --card: #111827; --border: rgba(255,255,255,0.09);
      --cyan: #00f0ff; --green: #10b981; --amber: #f59e0b; --red: #f43f5e;
      --text: #f3f4f6; --muted: #9ca3af;
    }
    * { box-sizing: border-box; margin: 0; padding: 0; font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, sans-serif; }
    body { background: var(--bg); color: var(--text); padding: 1rem; display: flex; flex-direction: column; align-items: center; }
    .container { width: 100%; max-width: 760px; display: flex; flex-direction: column; gap: 0.9rem; }
    .header { text-align: center; }
    .header h1 { font-size: 1.35rem; font-weight: 800; background: linear-gradient(135deg, #00f0ff, #10b981); -webkit-background-clip: text; -webkit-text-fill-color: transparent; }
    .header p { font-size: 0.78rem; color: var(--muted); margin-top: 2px; }
    .card { background: var(--card); border: 1px solid var(--border); border-radius: 14px; padding: 0.9rem; box-shadow: 0 10px 25px rgba(0,0,0,0.45); }
    .banner { padding: 0.8rem; border-radius: 12px; text-align: center; font-weight: 800; font-size: 1.05rem; letter-spacing: 0.5px; transition: all 0.15s; }
    .banner.awake { background: rgba(16,185,129,0.18); border: 1.5px solid var(--green); color: #6ee7b7; }
    .banner.blink { background: rgba(245,158,11,0.2); border: 1.5px solid var(--amber); color: #fcd34d; }
    .banner.microsleep { background: rgba(244,63,94,0.3); border: 2px solid var(--red); color: #fda4af; animation: flash 0.5s infinite; }
    @keyframes flash { 0%, 100% { transform: scale(1); } 50% { transform: scale(1.015); background: rgba(244,63,94,0.55); } }
    .visual-grid { display: grid; grid-template-columns: 1.5fr 1fr; gap: 0.9rem; align-items: center; }
    @media (max-width: 600px) { .visual-grid { grid-template-columns: 1fr; } }
    .stream-box { position: relative; background: #000; border-radius: 10px; overflow: hidden; aspect-ratio: 4/3; display: flex; align-items: center; justify-content: center; border: 1px solid var(--border); cursor: crosshair; }
    .stream-box img { width: 100%; height: 100%; object-fit: fill; display: block; }
    .track-badge { position: absolute; top: 8px; left: 8px; background: rgba(8,12,20,0.82); border: 1px solid var(--cyan); color: var(--cyan); padding: 3px 9px; border-radius: 99px; font-size: 0.68rem; font-weight: 700; pointer-events: none; backdrop-filter: blur(4px); }
    .click-hint { position: absolute; bottom: 6px; left: 50%; transform: translateX(-50%); background: rgba(0,0,0,0.65); color: #d1d5db; padding: 2px 8px; border-radius: 6px; font-size: 0.65rem; pointer-events: none; white-space: nowrap; }
    .roi-box { display: flex; flex-direction: column; align-items: center; gap: 0.5rem; background: rgba(0,0,0,0.35); padding: 0.75rem; border-radius: 10px; border: 1px solid var(--border); }
    .roi-title { font-size: 0.75rem; color: var(--cyan); font-weight: 700; text-transform: uppercase; }
    canvas#claheCanvas { width: 192px; height: 96px; image-rendering: pixelated; border: 2px solid var(--cyan); border-radius: 6px; background: #000; }
    .metrics-grid { display: grid; grid-template-columns: repeat(4, 1fr); gap: 0.6rem; text-align: center; }
    @media (max-width: 560px) { .metrics-grid { grid-template-columns: repeat(2, 1fr); } }
    .metric { background: rgba(255,255,255,0.03); border: 1px solid var(--border); border-radius: 10px; padding: 0.6rem 0.4rem; }
    .m-val { font-size: 1.1rem; font-weight: 800; color: var(--cyan); }
    .m-lbl { font-size: 0.68rem; color: var(--muted); margin-top: 2px; text-transform: uppercase; }
    .ctrl-row { display: flex; align-items: center; justify-content: space-between; gap: 10px; font-size: 0.8rem; margin-top: 0.45rem; }
    .ctrl-row label { min-width: 120px; color: var(--muted); font-weight: 600; }
    .ctrl-row input[type=range] { flex: 1; }
    .btn-row { display: flex; flex-wrap: wrap; gap: 8px; margin-top: 0.6rem; }
    button { background: rgba(255,255,255,0.08); color: #fff; border: 1px solid var(--border); padding: 7px 12px; border-radius: 8px; font-size: 0.76rem; font-weight: 700; cursor: pointer; }
    button.active { background: rgba(0,240,255,0.22); border-color: var(--cyan); color: var(--cyan); }
  </style>
</head>
<body>
  <div class="container">
    <div class="header">
      <h1>ESP32-S3 TinyML Drowsiness Detection HUD (FP32)</h1>
      <p>Auto-Track Eye ROI &bull; Active NIR 850nm &bull; CLAHE (4&times;4) &bull; Tiny-CNN FP32 (98.41%) &bull; FSM &ge;1.5s</p>
    </div>

    <div id="fsmBanner" class="banner awake">STATUS FSM: SIAGA / MATA TERBUKA (AMAN)</div>

    <div class="card visual-grid">
      <div class="stream-box" id="streamBox" onclick="onStreamClick(event)" title="Klik tepat di area mata untuk mengunci posisi ROI manual">
        <div class="track-badge" id="trackBadge">🎯 AUTO-TRACK: AKTIF</div>
        <img id="streamImg" src="" alt="Live Stream OV7670">
        <div class="click-hint">💡 Auto-Track Aktif (Atau klik pada mata di video untuk kunci manual)</div>
      </div>
      <div class="roi-box">
        <div class="roi-title">Input Tensor CLAHE (64&times;32 FP32)</div>
        <canvas id="claheCanvas" width="64" height="32"></canvas>
        <div id="probText" style="font-size:0.85rem;font-weight:800;color:#10b981;">Prob. Kantuk: 0.0%</div>
        <div id="durText" style="font-size:0.75rem;color:#9ca3af;">Durasi Tutup: 0.00 dtk</div>
      </div>
    </div>

    <div class="card metrics-grid">
      <div class="metric">
        <div class="m-val" id="mEye">TERBUKA</div>
        <div class="m-lbl">Klasifikasi Mata</div>
      </div>
      <div class="metric">
        <div class="m-val" id="mLat">0 ms</div>
        <div class="m-lbl">Latensi &amp; FPS</div>
      </div>
      <div class="metric">
        <div class="m-val" id="mLdr">0</div>
        <div class="m-lbl">Sensor LDR &amp; IR</div>
      </div>
      <div class="metric">
        <div class="m-val" id="mBuz">OFF</div>
        <div class="m-lbl">Active Buzzer</div>
      </div>
    </div>

    <div class="card">
      <div style="font-size:0.82rem;font-weight:700;color:#00f0ff;margin-bottom:0.4rem;">Pelacakan Otomatis ROI Mata (Auto-Tracking) &amp; Kalibrasi</div>
      <div class="ctrl-row">
        <label>Posisi Horizontal (X):</label>
        <input type="range" id="rngX" min="48" max="272" value="160" oninput="setManualROI()">
        <span id="valX">160</span>
      </div>
      <div class="ctrl-row">
        <label>Posisi Vertikal (Y):</label>
        <input type="range" id="rngY" min="24" max="216" value="95" oninput="setManualROI()">
        <span id="valY">95</span>
      </div>
      <div class="ctrl-row">
        <label>Lebar Kotak ROI:</label>
        <input type="range" id="rngW" min="96" max="216" step="4" value="156" oninput="setManualROI()">
        <span id="valW">156x78</span>
      </div>
      <div class="btn-row">
        <button id="btnAutoTrack" class="active" onclick="toggleAutoTrack()">🎯 Auto-Track Mata: ON</button>
        <button id="btnIrAuto" class="active" onclick="setIR('auto',0)">IR: AUTO LDR</button>
        <button onclick="setIR('manual',64)">IR Manual 25%</button>
        <button onclick="setIR('manual',128)">IR Manual 50%</button>
        <button onclick="setIR('manual',0)">IR OFF</button>
        <button id="btnMute" onclick="toggleMute()">Buzzer: AKTIF</button>
      </div>
    </div>
  </div>

  <script>
    const host = window.location.hostname;
    const streamImg = document.getElementById('streamImg');
    streamImg.src = 'http://' + host + ':81/stream';
    const ctx = document.getElementById('claheCanvas').getContext('2d');
    let muted = false;
    let autoTrack = true;

    function toggleAutoTrack() {
      autoTrack = !autoTrack;
      updateAutoTrackUI();
      fetch(`/config?autotrack=${autoTrack ? 1 : 0}`);
    }

    function updateAutoTrackUI() {
      const btn = document.getElementById('btnAutoTrack');
      btn.classList.toggle('active', autoTrack);
      btn.innerText = autoTrack ? '🎯 Auto-Track Mata: ON' : '📌 Auto-Track: OFF (Manual)';
    }

    function onStreamClick(e) {
      const rect = streamImg.getBoundingClientRect();
      if (rect.width <= 0 || rect.height <= 0) return;
      const clickX = Math.round(((e.clientX - rect.left) / rect.width) * 320);
      const clickY = Math.round(((e.clientY - rect.top) / rect.height) * 240);
      const w = document.getElementById('rngW').value;
      autoTrack = false;
      updateAutoTrackUI();
      document.getElementById('rngX').value = clickX;
      document.getElementById('rngY').value = clickY;
      document.getElementById('valX').innerText = clickX;
      document.getElementById('valY').innerText = clickY;
      fetch(`/config?autotrack=0&x=${clickX}&y=${clickY}&w=${w}`);
    }

    function setManualROI() {
      autoTrack = false;
      updateAutoTrackUI();
      const x = document.getElementById('rngX').value;
      const y = document.getElementById('rngY').value;
      const w = document.getElementById('rngW').value;
      document.getElementById('valX').innerText = x;
      document.getElementById('valY').innerText = y;
      document.getElementById('valW').innerText = w + 'x' + Math.round(w/2);
      fetch(`/config?autotrack=0&x=${x}&y=${y}&w=${w}`);
    }

    function setIR(mode, val) {
      fetch(`/config?irmode=${mode}&irval=${val}`);
    }

    function toggleMute() {
      muted = !muted;
      document.getElementById('btnMute').innerText = muted ? 'Buzzer: MUTE' : 'Buzzer: AKTIF';
      fetch(`/config?mute=${muted ? 1 : 0}`);
    }

    async function pollTelemetry() {
      try {
        const res = await fetch('/telemetry');
        const d = await res.json();
        const banner = document.getElementById('fsmBanner');
        if (d.state === 0) {
          banner.className = 'banner awake';
          banner.innerText = 'STATUS FSM: SIAGA / MATA TERBUKA (AMAN)';
        } else if (d.state === 1) {
          banner.className = 'banner blink';
          banner.innerText = 'STATUS FSM: KEDIPAN WAJAR (' + (d.closedMs/1000).toFixed(2) + ' dtk < 1.5 dtk)';
        } else {
          banner.className = 'banner microsleep';
          banner.innerText = 'BAHAYA MICROSLEEP TERDETEKSI! (' + (d.closedMs/1000).toFixed(2) + ' dtk >= 1.5 dtk) - BUZZER ON!';
        }

        document.getElementById('mEye').innerText = d.closed ? 'TERTUTUP' : 'TERBUKA';
        document.getElementById('mEye').style.color = d.closed ? '#f43f5e' : '#10b981';
        document.getElementById('probText').innerText = 'Prob. Kantuk: ' + (d.prob * 100).toFixed(1) + '%';
        document.getElementById('probText').style.color = d.closed ? '#f43f5e' : '#10b981';
        document.getElementById('durText').innerText = 'Durasi Tutup: ' + (d.closedMs / 1000).toFixed(2) + ' dtk';
        document.getElementById('mLat').innerText = d.latMs + ' ms (' + d.fps.toFixed(1) + ' FPS)';
        document.getElementById('mLdr').innerText = d.ldr + ' / IR ' + d.irPct + '%';
        document.getElementById('mBuz').innerText = (d.state === 2 && !d.muted) ? 'AKTIF (ON)' : 'SIAGA (OFF)';
        document.getElementById('mBuz').style.color = (d.state === 2 && !d.muted) ? '#f43f5e' : '#9ca3af';

        if (d.autoTrack !== undefined) {
          autoTrack = d.autoTrack;
          updateAutoTrackUI();
          const badge = document.getElementById('trackBadge');
          if (autoTrack) {
            badge.style.borderColor = d.locked ? '#10b981' : '#f59e0b';
            badge.style.color = d.locked ? '#6ee7b7' : '#fcd34d';
            badge.innerText = d.locked
              ? `🎯 AUTO-TRACK [T${d.tier}]: (${d.rx}, ${d.ry})`
              : `🔍 AUTO-TRACK: MENCARI MATA...`;
            document.getElementById('rngX').value = d.rx;
            document.getElementById('rngY').value = d.ry;
            document.getElementById('rngW').value = d.rw;
            document.getElementById('valX').innerText = d.rx;
            document.getElementById('valY').innerText = d.ry;
            document.getElementById('valW').innerText = d.rw + 'x' + Math.round(d.rw / 2);
          } else {
            badge.style.borderColor = '#00f0ff';
            badge.style.color = '#00f0ff';
            badge.innerText = `📌 MANUAL ROI: (${d.rx}, ${d.ry})`;
          }
        }

        if (d.claheHex && d.claheHex.length === 4096) {
          const imgData = ctx.createImageData(64, 32);
          for (let i = 0; i < 2048; i++) {
            const v = parseInt(d.claheHex.substr(i * 2, 2), 16);
            imgData.data[i * 4 + 0] = v;
            imgData.data[i * 4 + 1] = v;
            imgData.data[i * 4 + 2] = v;
            imgData.data[i * 4 + 3] = 255;
          }
          ctx.putImageData(imgData, 0, 0);
        }
      } catch (e) {}
      setTimeout(pollTelemetry, 220);
    }
    pollTelemetry();
  </script>
</body>
</html>
)rawliteral";

static esp_err_t index_handler(httpd_req_t *req) {
  httpd_resp_set_type(req, "text/html");
  return httpd_resp_send(req, INDEX_HTML, strlen(INDEX_HTML));
}

static esp_err_t telemetry_handler(httpd_req_t *req) {
  static char jsonBuf[4600];
  int irPct = (currentIrDuty * 100) / 255;
  int len   = snprintf(
      jsonBuf, sizeof(jsonBuf),
      "{\"closed\":%s,\"prob\":%.4f,\"state\":%d,\"closedMs\":%lu,\"latMs\":%lu,"
      "\"inferMs\":%lu,\"claheUs\":%lu,\"inferUs\":%lu,\"totalUs\":%lu,"
      "\"fps\":%.1f,\"ldr\":%d,\"irPct\":%d,\"muted\":%s,"
      "\"autoTrack\":%s,\"locked\":%s,\"tier\":%d,\"rx\":%d,\"ry\":%d,\"rw\":%d,"
      "\"claheHex\":\"",
      latestIsEyeClosed ? "true" : "false", latestProbDrowsy, (int)currentState,
      currentClosedDurationMs, (unsigned long)latestTotalMs,
      (unsigned long)latestInferMs, (unsigned long)latestClaheUs,
      (unsigned long)latestInferUs, (unsigned long)latestTotalUs,
      latestFps, latestLdrVal, irPct,
      buzzerMuted ? "true" : "false", autoTrackMode ? "true" : "false",
      faceLocked ? "true" : "false", trackTierUsed,
      (int)roiCenterX, (int)roiCenterY, (int)roiBoxW);

  const char hexChars[] = "0123456789ABCDEF";
  char *hexDst          = &jsonBuf[len];
  for (int i = 0; i < 2048; i++) {
    uint8_t v         = claheBuffer[i];
    hexDst[i * 2]     = hexChars[(v >> 4) & 0x0F];
    hexDst[i * 2 + 1] = hexChars[v & 0x0F];
  }
  len += 4096;
  jsonBuf[len++] = '\"';
  jsonBuf[len++] = '}';
  jsonBuf[len]   = '\0';

  httpd_resp_set_type(req, "application/json");
  httpd_resp_set_hdr(req, "Access-Control-Allow-Origin", "*");
  return httpd_resp_send(req, jsonBuf, len);
}

static esp_err_t config_handler(httpd_req_t *req) {
  char buf[128];
  char val[16];
  if (httpd_req_get_url_query_str(req, buf, sizeof(buf)) == ESP_OK) {
    if (httpd_query_key_value(buf, "autotrack", val, sizeof(val)) == ESP_OK) {
      autoTrackMode = (atoi(val) == 1);
      if (autoTrackMode) faceLocked = false;
    }
    if (httpd_query_key_value(buf, "x", val, sizeof(val)) == ESP_OK)
      roiCenterX = constrain(atoi(val), 40, 280);
    if (httpd_query_key_value(buf, "y", val, sizeof(val)) == ESP_OK)
      roiCenterY = constrain(atoi(val), 20, 220);
    if (httpd_query_key_value(buf, "w", val, sizeof(val)) == ESP_OK)
      roiBoxW = constrain(atoi(val) & ~1, 80, 224);
    if (httpd_query_key_value(buf, "s", val, sizeof(val)) == ESP_OK)
      roiBoxW = constrain(atoi(val) * 64, 80, 224);
    if (httpd_query_key_value(buf, "mute", val, sizeof(val)) == ESP_OK)
      buzzerMuted = (atoi(val) == 1);
    if (httpd_query_key_value(buf, "irmode", val, sizeof(val)) == ESP_OK) {
      if (strcmp(val, "auto") == 0) {
        autoIrMode = true;
      } else {
        autoIrMode = false;
        if (httpd_query_key_value(buf, "irval", val, sizeof(val)) == ESP_OK) {
          setIrDuty(atoi(val));
        }
      }
    }
  }
  httpd_resp_set_type(req, "application/json");
  httpd_resp_set_hdr(req, "Access-Control-Allow-Origin", "*");
  return httpd_resp_send(req, "{\"ok\":true}", 11);
}

// =========================================================================
// STREAMING HANDLER (PORT 81) - SEKALIGUS MENJALANKAN INFERENSI SAAT STREAM AKTIF
// =========================================================================
void processFrameInference(camera_fb_t *fb) {
  static uint32_t lastFrameTimestampMs = 0;
  uint32_t uCycleStart = micros();

  // 0. Pelacakan Posisi Mata Otomatis (Multi-Tier Auto-Tracking ROI)
  autoTrackEyes(fb->buf, fb->width, fb->height);

  uint32_t u0 = micros();

  // 1. Pemotongan ROI Area Mata (64x32) & Peningkatan Kontras CLAHE (4x4, Clip 2.0)
  extractEyeROI(fb->buf, fb->width, fb->height, roiBuffer);
  applyCLAHE_64x32(roiBuffer, claheBuffer, 2.0f);
  latestClaheUs = micros() - u0;

  // 2. Inferensi Model Tiny-CNN FP32 (Single-Pass, presisi mikrodetik)
  uint32_t uInferStart = micros();
  float prob           = runDrowsinessInference(claheBuffer);
  latestInferUs        = micros() - uInferStart;
  latestInferMs        = max((uint32_t)1, (uint32_t)((latestInferUs + 500) / 1000));

  latestProbDrowsy  = prob;
  latestIsEyeClosed = (prob >= 0.50f);

  // 3. Evaluasi Penyaringan Temporal FSM (>= 1,5 Detik) & Kendali Active Buzzer
  uint32_t nowMs = millis();
  updateFSMAndBuzzer(latestIsEyeClosed, nowMs);

  // 4. Update Layar OLED 0,96 Inci
  uint32_t preOledMs = max((uint32_t)1, (uint32_t)(((micros() - uCycleStart) + 500) / 1000));
  updateOLEDDashboard(latestIsEyeClosed, latestProbDrowsy, currentState, preOledMs);

  latestTotalUs    = micros() - uCycleStart;
  uint32_t totalMs = max((uint32_t)1, (uint32_t)((latestTotalUs + 500) / 1000));
  latestTotalMs    = totalMs;

  uint32_t frameIntervalMs = (lastFrameTimestampMs > 0 && nowMs > lastFrameTimestampMs)
                                 ? (nowMs - lastFrameTimestampMs)
                                 : totalMs;
  lastFrameTimestampMs = nowMs;
  uint32_t effectiveCycleMs = max(totalMs, min(frameIntervalMs, (uint32_t)90));
  float instFps = 1000.0f / (float)effectiveCycleMs;
  latestFps     = (latestFps == 0.0f) ? instFps : (0.80f * latestFps + 0.20f * instFps);
}

static esp_err_t stream_handler(httpd_req_t *req) {
  camera_fb_t *fb = NULL;
  esp_err_t res   = ESP_OK;
  char part_buf[64];

  if (!cameraReady) {
    httpd_resp_send_500(req);
    return ESP_FAIL;
  }

  res = httpd_resp_set_type(req, _STREAM_CONTENT_TYPE);
  if (res != ESP_OK) return res;

  httpd_resp_set_hdr(req, "Access-Control-Allow-Origin", "*");
  streamClientActive = true;

  while (true) {
    fb = esp_camera_fb_get();
    if (!fb) {
      vTaskDelay(pdMS_TO_TICKS(5));
      continue;
    }

    // Jalankan pipeline CLAHE + Tiny-CNN FP32 + FSM sebelum menggambar kotak HUD
    processFrameInference(fb);
    drawROIBoundingBoxOnFrame(fb->buf, fb->width, fb->height);

    uint8_t *jpg_buf = NULL;
    size_t jpg_len   = 0;
    bool ok          = frame2jpg(fb, 75, &jpg_buf, &jpg_len);
    esp_camera_fb_return(fb);

    if (!ok) {
      vTaskDelay(pdMS_TO_TICKS(5));
      continue;
    }

    res = httpd_resp_send_chunk(req, _STREAM_BOUNDARY, strlen(_STREAM_BOUNDARY));
    if (res == ESP_OK) {
      size_t hlen = snprintf(part_buf, sizeof(part_buf), _STREAM_PART, (unsigned int)jpg_len);
      res         = httpd_resp_send_chunk(req, part_buf, hlen);
    }
    if (res == ESP_OK) {
      res = httpd_resp_send_chunk(req, (const char *)jpg_buf, jpg_len);
    }
    free(jpg_buf);

    if (res != ESP_OK) break;
    vTaskDelay(pdMS_TO_TICKS(2));
  }

  streamClientActive = false;
  httpd_resp_send_chunk(req, NULL, 0);
  return res;
}

void startWebServers() {
  httpd_config_t config   = HTTPD_DEFAULT_CONFIG();
  config.server_port      = 80;
  config.ctrl_port        = 32768;
  config.max_uri_handlers = 6;
  config.stack_size       = 6144;
  config.lru_purge_enable = true;

  httpd_uri_t index_uri     = {.uri = "/", .method = HTTP_GET, .handler = index_handler, .user_ctx = NULL};
  httpd_uri_t telemetry_uri = {.uri = "/telemetry", .method = HTTP_GET, .handler = telemetry_handler, .user_ctx = NULL};
  httpd_uri_t config_uri    = {.uri = "/config", .method = HTTP_GET, .handler = config_handler, .user_ctx = NULL};

  if (httpd_start(&dashboard_httpd, &config) == ESP_OK) {
    httpd_register_uri_handler(dashboard_httpd, &index_uri);
    httpd_register_uri_handler(dashboard_httpd, &telemetry_uri);
    httpd_register_uri_handler(dashboard_httpd, &config_uri);
  }

  httpd_config_t config_stream = HTTPD_DEFAULT_CONFIG();
  config_stream.server_port    = 81;
  config_stream.ctrl_port      = 32769;
  config_stream.stack_size     = 16384;
  config_stream.lru_purge_enable = true;

  httpd_uri_t stream_uri = {.uri = "/stream", .method = HTTP_GET, .handler = stream_handler, .user_ctx = NULL};
  if (httpd_start(&stream_httpd, &config_stream) == ESP_OK) {
    httpd_register_uri_handler(stream_httpd, &stream_uri);
  }
}

// =========================================================================
// FAST WI-FI SCANNER & NON-BLOCKING BACKGROUND RECONNECT
// =========================================================================
enum WifiBgState { WIFI_BG_SCANNING, WIFI_BG_CONNECTING, WIFI_BG_CONNECTED, WIFI_BG_IDLE };
static WifiBgState wifiBgState          = WIFI_BG_IDLE;
static int pendingNetIdx                = -1;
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
  // Active scan 75 ms/channel di mode STA murni (tanpa gangguan beacon SoftAP, total ~0.9 dtk)
  int n = WiFi.scanNetworks(false, false, false, 75);

  int matchedIdx     = -1;
  int matchedChannel = 1;
  int bestRssi       = -1000;

  if (n > 0) {
    for (int i = 0; i < n; i++) {
      String ssidFound = WiFi.SSID(i);
      int rssi         = WiFi.RSSI(i);
      for (size_t k = 0; k < NUM_NETWORKS; k++) {
        if (ssidFound == KNOWN_NETWORKS[k].ssid && rssi > bestRssi) {
          matchedIdx     = (int)k;
          matchedChannel = WiFi.channel(i);
          bestRssi       = rssi;
        }
      }
    }
  }
  WiFi.scanDelete();
  Serial.printf("Selesai (%d jaringan, %lu ms)\n", (n > 0 ? n : 0), (unsigned long)(millis() - tScan));

  // Aktifkan SoftAP pada channel yang sama dengan target STA agar bebas bentrok frekuensi RF
  WiFi.mode(WIFI_AP_STA);
  WiFi.setSleep(false);
  WiFi.softAPConfig(IPAddress(192, 168, 4, 1), IPAddress(192, 168, 4, 1), IPAddress(255, 255, 255, 0));
  WiFi.softAP(AP_SSID, AP_PASS, matchedChannel);

  if (matchedIdx != -1) {
    pendingNetIdx = matchedIdx;
    Serial.printf("[WIFI] Target ditemukan: '%s' (%d dBm, Ch %d) -> Menghubungkan...\n",
                  KNOWN_NETWORKS[matchedIdx].ssid, bestRssi, matchedChannel);
    WiFi.begin(KNOWN_NETWORKS[matchedIdx].ssid, KNOWN_NETWORKS[matchedIdx].pass, matchedChannel);
    wifiStateTimestamp = millis();
    wifiBgState        = WIFI_BG_CONNECTING;
  } else {
    Serial.println("[WIFI] Hotspot belum terdeteksi saat boot, akan dipindai otomatis di background setiap 5 dtk.");
    wifiStateTimestamp = millis();
    wifiBgState        = WIFI_BG_IDLE;
  }
}

void handleBackgroundWiFi() {
  switch (wifiBgState) {
  case WIFI_BG_SCANNING: {
    int n = WiFi.scanComplete();
    if (n >= 0) {
      int matchedIdx     = -1;
      int matchedChannel = 1;
      int bestRssi       = -1000;
      for (int i = 0; i < n; i++) {
        String ssidFound = WiFi.SSID(i);
        int rssi         = WiFi.RSSI(i);
        for (size_t k = 0; k < NUM_NETWORKS; k++) {
          if (ssidFound == KNOWN_NETWORKS[k].ssid && rssi > bestRssi) {
            matchedIdx     = (int)k;
            matchedChannel = WiFi.channel(i);
            bestRssi       = rssi;
          }
        }
      }
      WiFi.scanDelete();
      if (matchedIdx != -1) {
        pendingNetIdx = matchedIdx;
        Serial.printf("[WIFI BG] Target ditemukan: '%s' (%d dBm, Ch %d) -> Menghubungkan...\n",
                      KNOWN_NETWORKS[matchedIdx].ssid, bestRssi, matchedChannel);
        if (WiFi.softAPgetStationNum() == 0) {
          WiFi.softAP(AP_SSID, AP_PASS, matchedChannel);
        }
        WiFi.begin(KNOWN_NETWORKS[matchedIdx].ssid, KNOWN_NETWORKS[matchedIdx].pass, matchedChannel);
        wifiStateTimestamp = millis();
        wifiBgState        = WIFI_BG_CONNECTING;
      } else {
        wifiStateTimestamp = millis();
        wifiBgState        = WIFI_BG_IDLE;
      }
    } else if (n == WIFI_SCAN_FAILED) {
      WiFi.scanDelete();
      wifiStateTimestamp = millis();
      wifiBgState        = WIFI_BG_IDLE;
    }
    break;
  }
  case WIFI_BG_CONNECTING: {
    if (WiFi.status() == WL_CONNECTED) {
      if (pendingNetIdx >= 0) {
        strncpy(activeStaSSID, KNOWN_NETWORKS[pendingNetIdx].ssid, sizeof(activeStaSSID) - 1);
      }
      Serial.printf("\n[WIFI] SUKSES Terhubung ke '%s'! Buka Web HUD di: http://%s\n\n",
                    activeStaSSID, WiFi.localIP().toString().c_str());
      wifiBgState = WIFI_BG_CONNECTED;
    } else if (millis() - wifiStateTimestamp > 7500) {
      WiFi.disconnect(false, false);
      wifiStateTimestamp = millis();
      wifiBgState        = WIFI_BG_IDLE;
    }
    break;
  }
  case WIFI_BG_CONNECTED: {
    if (WiFi.status() != WL_CONNECTED) {
      Serial.println("[WIFI] Koneksi terputus, memindai ulang jaringan...");
      wifiStateTimestamp = millis();
      wifiBgState        = WIFI_BG_IDLE;
    }
    break;
  }
  case WIFI_BG_IDLE: {
    if (WiFi.status() == WL_CONNECTED) {
      wifiBgState = WIFI_BG_CONNECTED;
    } else if (millis() - wifiStateTimestamp >= 5000) {
      wifiStateTimestamp = millis();
      if (!streamClientActive && WiFi.softAPgetStationNum() == 0) {
        // Active async scan cepat (80 ms/channel) setiap 5 detik
        WiFi.scanNetworks(true, false, false, 80);
        wifiBgState = WIFI_BG_SCANNING;
      }
    }
    break;
  }
  }
}

// =========================================================================
// SETUP & LOOP UTAMA
// =========================================================================
void setup() {
#if ARDUINO_USB_CDC_ON_BOOT
  Serial.setRxBufferSize(8192);
  Serial.setTxBufferSize(2048);
#endif
  Serial.begin(115200);
#if ARDUINO_USB_CDC_ON_BOOT
  Serial.setTxTimeoutMs(2);
#endif
  delay(20);

  Serial.println("\n=======================================================");
  Serial.println("  SISTEM DETEKSI KELELAHAN PENGEMUDI REAL-TIME (TINYML)");
  Serial.println("  Active NIR 850nm + CLAHE (4x4) + Tiny-CNN FP32 + FSM ");
  Serial.printf("  Ukuran Model Flash: %u bytes (%.2f KB) | Bobot FP32: %u bytes (%.2f KB) | Akurasi: 98.41%%\n",
                g_model_drowsiness_fp32_len, g_model_drowsiness_fp32_len / 1024.0f,
                TINYCNN_FP32_PARAMS_BYTES, TINYCNN_FP32_PARAMS_BYTES / 1024.0f);
  Serial.println("=======================================================");

  // 1. Inisialisasi Kamera OV7670 paling awal agar blok GDMA 76.8 KB di DRAM internal utuh bebas fragmentasi
  cameraReady = initCamera();

  // 2. Inisialisasi Periferal Buzzer, Sensor LDR, PWM LED IR, Layar OLED 400 kHz, dan TFLite Micro FP32
  initBuzzerAndLDR();
  oledReady = initOLED();
  initTFLiteMicro();

  // Sinyal bunyi pendek bahwa sistem siap
  digitalWrite(PIN_BUZZER, HIGH);
  delay(45);
  digitalWrite(PIN_BUZZER, LOW);

  // 3. Pemindaian Wi-Fi Cepat + Aktivasi SoftAP & Koneksi Otomatis
  initWiFiFast();

  // 4. Jalankan Dual HTTP Server (Port 80 Dashboard & Port 81 Live Stream)
  startWebServers();
  Serial.printf("[WEB HUD] SoftAP '%s' Aktif -> http://%s\n", AP_SSID, WiFi.softAPIP().toString().c_str());
  Serial.printf("[MEMORI] Free Internal Heap: %u bytes | Free PSRAM: %u bytes\n",
                ESP.getFreeHeap(), ESP.getFreePsram());
  Serial.println("[AUTO-TRACK] Pelacakan ROI Mata Otomatis AKTIF sejak boot!");
  Serial.println("[SERIAL] Perintah: 't'=Toggle Auto-Track, 'i'=Toggle IR, 'm'=Mute Buzzer, '@BENCH_START'=On-Device Replay\n");
}

static bool readExactSerialBytes(uint8_t *dst, size_t len, uint32_t timeoutMs) {
  size_t got      = 0;
  size_t nextAck  = 512;
  uint32_t tStart = millis();
  while (got < len) {
    int avail = Serial.available();
    if (avail > 0) {
      size_t limit  = (nextAck < len) ? nextAck : len;
      size_t toRead = min((size_t)avail, limit - got);
      size_t n      = Serial.readBytes(&dst[got], toRead);
      got += n;
      tStart = millis();
      if (got == nextAck && got < len) {
        Serial.write('.');
        Serial.flush();
        nextAck += 512;
      }
    } else {
      if (millis() - tStart > timeoutMs) {
        return false;
      }
      delayMicroseconds(20);
    }
  }
  return true;
}

static void handleSerialProtocolCommand() {
  char cmdLine[64];
  size_t idx      = 0;
  uint32_t tStart = millis();
  while (idx < sizeof(cmdLine) - 1) {
    if (Serial.available() > 0) {
      char ch = (char)Serial.read();
      if (ch == '\n') break;
      if (ch != '\r') cmdLine[idx++] = ch;
      tStart = millis();
    } else {
      if (millis() - tStart > 1000) break;
      delayMicroseconds(50);
    }
  }
  cmdLine[idx] = '\0';

  if (strncmp(cmdLine, "@BENCH_START", 12) == 0) {
    benchmarkMode = true;
    digitalWrite(PIN_BUZZER, LOW);
#if ARDUINO_USB_CDC_ON_BOOT
    Serial.setTxTimeoutMs(100);
#endif
    size_t actSramBytes = tinycnn_arena_used_bytes();
    Serial.printf("@READY MODEL=FP32 TFLITE_BYTES=%u WEIGHTS_BYTES=%u ACTIVATION_BYTES=%u ARENA_ALLOC=%u FREE_HEAP=%u FREE_PSRAM=%u\n",
                  (unsigned int)g_model_drowsiness_fp32_len,
                  (unsigned int)TINYCNN_FP32_PARAMS_BYTES,
                  (unsigned int)actSramBytes,
                  (unsigned int)tinycnn_arena_alloc_bytes(),
                  (unsigned int)ESP.getFreeHeap(),
                  (unsigned int)ESP.getFreePsram());
    Serial.flush();
  } else if (strncmp(cmdLine, "@RAW", 4) == 0) {
    int iters = 1;
    if (idx > 5) {
      iters = constrain(atoi(&cmdLine[5]), 1, 200);
    }
    Serial.println("@GO");
    Serial.flush();
    if (!readExactSerialBytes(roiBuffer, ROI_W * ROI_H, 3000)) {
      Serial.println("@ERR TIMEOUT");
      Serial.flush();
      return;
    }
    uint64_t claheSum = 0;
    uint64_t inferSum = 0;
    uint32_t inferMin = 0xFFFFFFFFUL;
    uint32_t inferMax = 0;
    float prob        = 0.0f;
    for (int i = 0; i < iters; i++) {
      uint32_t u0     = micros();
      applyCLAHE_64x32(roiBuffer, claheBuffer, 2.0f);
      uint32_t uClahe = micros() - u0;

      uint32_t u1     = micros();
      prob            = tinycnn_invoke_fp32(claheBuffer);
      uint32_t uInfer = micros() - u1;

      claheSum += uClahe;
      inferSum += uInfer;
      if (uInfer < inferMin) inferMin = uInfer;
      if (uInfer > inferMax) inferMax = uInfer;
      if ((i & 3) == 3) yield();
    }
    int pred = (prob >= 0.50f) ? 1 : 0;
    Serial.printf("@RES PROB=%.6f PRED=%d CLAHE_US=%.2f INFER_US=%.2f MIN_US=%lu MAX_US=%lu\n",
                  prob, pred,
                  (double)claheSum / (double)iters,
                  (double)inferSum / (double)iters,
                  (unsigned long)inferMin,
                  (unsigned long)inferMax);
    Serial.flush();
  } else if (strncmp(cmdLine, "@CLAHE", 6) == 0) {
    int iters = 1;
    if (idx > 7) {
      iters = constrain(atoi(&cmdLine[7]), 1, 200);
    }
    if (!readExactSerialBytes(claheBuffer, ROI_W * ROI_H, 3000)) {
      Serial.println("@ERR TIMEOUT");
      return;
    }
    uint64_t inferSum = 0;
    uint32_t inferMin = 0xFFFFFFFFUL;
    uint32_t inferMax = 0;
    float prob        = 0.0f;
    for (int i = 0; i < iters; i++) {
      uint32_t u1     = micros();
      prob            = tinycnn_invoke_fp32(claheBuffer);
      uint32_t uInfer = micros() - u1;
      inferSum += uInfer;
      if (uInfer < inferMin) inferMin = uInfer;
      if (uInfer > inferMax) inferMax = uInfer;
    }
    int pred = (prob >= 0.50f) ? 1 : 0;
    Serial.printf("@RES PROB=%.6f PRED=%d CLAHE_US=0.00 INFER_US=%.2f MIN_US=%lu MAX_US=%lu\n",
                  prob, pred,
                  (double)inferSum / (double)iters,
                  (unsigned long)inferMin,
                  (unsigned long)inferMax);
  } else if (strncmp(cmdLine, "@BENCH_END", 10) == 0) {
    benchmarkMode = false;
#if ARDUINO_USB_CDC_ON_BOOT
    Serial.setTxTimeoutMs(2);
#endif
    Serial.println("@END OK");
  }
}

void loop() {
  if (benchmarkMode) {
    while (Serial.available() > 0) {
      int pk = Serial.peek();
      if (pk == '@') {
        handleSerialProtocolCommand();
      } else {
        Serial.read();
      }
    }
    vTaskDelay(1);
    return;
  }

  handleBackgroundWiFi();

  static unsigned long lastLdrCheck = 0;
  if (millis() - lastLdrCheck >= 250) {
    lastLdrCheck = millis();
    checkLdrAndControlIr();
  }

  // Jika tidak ada browser yang sedang membuka stream (/stream),
  // jalankan siklus akuisisi + Auto-Track + CLAHE + Tiny-CNN FP32 + FSM secara mandiri di loop()!
  if (!streamClientActive && cameraReady) {
    camera_fb_t *fb = esp_camera_fb_get();
    if (fb) {
      processFrameInference(fb);
      esp_camera_fb_return(fb);
    }
  }

  // Cetak log telemetri berkala ke Serial Monitor setiap 500 ms (untuk pencatatan data BAB 6)
  static unsigned long lastSerialLog = 0;
  if (millis() - lastSerialLog >= 500) {
    lastSerialLog = millis();
    const char *stateStr = (currentState == STATE_AWAKE)
                               ? "SIAGA (AMAN)"
                               : ((currentState == STATE_BLINKING) ? "KEDIP (<1.5s)" : "MICROSLEEP (>=1.5s)!");
    Serial.printf("[DMS-FP32] Mata: %-8s (Prob: %5.1f%%) | FSM: %-20s (Tutup: %4lu ms) | "
                  "ROI(%s): (%d,%d %dx%d) | CLAHE: %.2f ms | Infer: %.2f ms | Total: %.2f ms (%.1f FPS) | LDR: %4d | IR: %d%%\n",
                  latestIsEyeClosed ? "TERTUTUP" : "TERBUKA",
                  latestProbDrowsy * 100.0f, stateStr, currentClosedDurationMs,
                  autoTrackMode ? (faceLocked ? "AUTO-LOCK" : "AUTO-SCAN") : "MANUAL",
                  (int)roiCenterX, (int)roiCenterY, (int)roiBoxW, (int)roiBoxW / 2,
                  latestClaheUs / 1000.0f, latestInferUs / 1000.0f,
                  latestTotalUs / 1000.0f, latestFps, latestLdrVal,
                  (currentIrDuty * 100) / 255);
  }

  // Kontrol cepat & On-Device Replay melalui Serial Monitor
  while (Serial.available() > 0) {
    if (Serial.peek() == '@') {
      handleSerialProtocolCommand();
      if (benchmarkMode) return;
      continue;
    }
    char c = (char)Serial.read();
    if (c == 't' || c == 'T') {
      autoTrackMode = !autoTrackMode;
      if (autoTrackMode) faceLocked = false;
      Serial.printf("[AUTO-TRACK] Mode Pelacakan ROI Mata: %s\n", autoTrackMode ? "OTOMATIS (ON)" : "MANUAL (OFF)");
    } else if (c == 'i' || c == 'I') {
      if (autoIrMode) {
        autoIrMode = false;
        setIrDuty(64);
      } else if (currentIrDuty == 64) {
        setIrDuty(128);
      } else if (currentIrDuty == 128) {
        setIrDuty(0);
      } else {
        autoIrMode = true;
      }
      Serial.printf("[IR] Mode: %s | PWM: %d (%d%%)\n",
                    autoIrMode ? "AUTO LDR" : "MANUAL", currentIrDuty, (currentIrDuty * 100) / 255);
    } else if (c == 'm' || c == 'M') {
      buzzerMuted = !buzzerMuted;
      if (buzzerMuted) digitalWrite(PIN_BUZZER, LOW);
      Serial.printf("[BUZZER] Status Mute: %s\n", buzzerMuted ? "MUTE (OFF)" : "AKTIF (ON)");
    }
  }

  // Beri waktu ekstra bagi radio RF / task Wi-Fi saat sedang memindai atau berjabat tangan (WPA2 handshake)
  if (wifiBgState == WIFI_BG_SCANNING || wifiBgState == WIFI_BG_CONNECTING) {
    vTaskDelay(pdMS_TO_TICKS(15));
  } else {
    vTaskDelay(pdMS_TO_TICKS(5));
  }
}
