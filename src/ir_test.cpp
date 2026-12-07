#include <Arduino.h>

// Konfigurasi Pin PWM IR LED
const int PIN_PWM_IR = 48;


// Konfigurasi Frekuensi & Resolusi PWM
const int PWM_FREQ = 5000; // Frekuensi 5 kHz
const int PWM_RES = 8;     // Resolusi 8-bit (rentang nilai 0 - 255)

void setup() {
  Serial.begin(115200);
  delay(1000);

  Serial.println("=== PENGUJIAN PWM LED IR SFH 4715AS ===");
  Serial.println("Memulai inisialisasi pin...");

  pinMode(PIN_PWM_IR, OUTPUT);
  analogWriteFrequency(PWM_FREQ);
  analogWriteResolution(PWM_RES);
  analogWrite(PIN_PWM_IR, 0); // Pastikan kondisi awal mati

  Serial.println("Sistem siap. Uji coba dimulai.");
}

void loop() {
  // 1. Uji Tingkat Kecerahan Bertahap (Step Test)
  Serial.println(">> Level: MATI (0%)");
  analogWrite(PIN_PWM_IR, 0);
  delay(2000);

  Serial.println(">> Level: REDUP (25% - PWM 64)");
  analogWrite(PIN_PWM_IR, 64);
  delay(2500);

  Serial.println(">> Level: SEDANG (50% - PWM 128)");
  analogWrite(PIN_PWM_IR, 128);
  delay(2500);

  Serial.println(">> Level: TERANG (75% - PWM 192)");
  analogWrite(PIN_PWM_IR, 192);
  delay(2500);

  Serial.println(">> Level: MAKSIMAL (100% - PWM 255)");
  analogWrite(PIN_PWM_IR, 255);
  delay(2500);

  // 2. Uji Transisi Halus (Fading In & Out)
  Serial.println(">> Transisi Halus: Meredup...");
  for (int duty = 255; duty >= 0; duty -= 5) {
    analogWrite(PIN_PWM_IR, duty);
    delay(25);
  }

  Serial.println(">> Transisi Halus: Menguat kembali...");
  for (int duty = 0; duty <= 255; duty += 5) {
    analogWrite(PIN_PWM_IR, duty);
    delay(25);
  }

  analogWrite(PIN_PWM_IR, 0);
  Serial.println(">> Siklus pengujian selesai. Jeda 3 detik...\n");
  delay(3000);
}