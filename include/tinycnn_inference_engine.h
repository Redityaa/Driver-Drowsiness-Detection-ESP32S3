#pragma once
#include <Arduino.h>
#include <stdint.h>
#include <stdlib.h>
#include <string.h>
#include <ESP_TF.h>
#include "model_drowsiness_int8.h"
#include "tensorflow/lite/micro/micro_interpreter.h"
#include "tensorflow/lite/micro/micro_mutable_op_resolver.h"
#include "tensorflow/lite/schema/schema_generated.h"

// =========================================================================
// MESIN INFERENSI TENSORFLOW LITE FOR MICROCONTROLLERS (TFLM) + ESP-NN INT8
// Arsitektur : Tiny-CNN Full Integer Quantization (INT8 [-128..127])
// Akselerasi : Kernel Assembly SIMD PIE 128-bit ESP-NN pada ESP32-S3 (LX7)
// Sumber     : g_model_drowsiness_int8_data (19.864 bytes FlatBuffer)
// =========================================================================

// Scratchpad tabel Integral Image Auto-Tracker (dialokasikan di Octal PSRAM)
static int32_t *s_bufA = nullptr;

// Tensor Arena SRAM internal untuk TFLite Micro INT8 + scratchpad ESP-NN
constexpr size_t kTensorArenaSize = 32 * 1024;
alignas(16) static uint8_t tensor_arena[kTensorArenaSize];

static const tflite::Model *s_tflModel            = nullptr;
static tflite::MicroInterpreter *s_interpreter    = nullptr;
static TfLiteTensor *s_inputTensor                = nullptr;
static TfLiteTensor *s_outputTensor               = nullptr;
static bool s_tflReady                            = false;
static size_t s_arenaUsedBytes                    = 0;

static inline bool ensureTrackerBuffer() {
  if (s_bufA) return true;
  // Manfaatkan kelegaan Internal SRAM hasil kompresi INT8 (>42 KB bebas setelah Wi-Fi & Kamera aktif)
  if (ESP.getFreeHeap() > 42000) {
    s_bufA = (int32_t *)malloc(4960 * sizeof(int32_t));
  }
  if (!s_bufA && psramFound()) {
    s_bufA = (int32_t *)ps_malloc(4960 * sizeof(int32_t));
  }
  return (s_bufA != nullptr);
}

static bool initTFLiteMicro() {
  if (s_tflReady) return true;

  s_tflModel = tflite::GetModel(g_model_drowsiness_int8_data);
  if (!s_tflModel || s_tflModel->version() != TFLITE_SCHEMA_VERSION) {
    Serial.println("[TFLM-INT8] GAGAL: Versi skema FlatBuffer tidak sesuai!");
    return false;
  }

  static tflite::MicroMutableOpResolver<8> resolver;
  static bool opsRegistered = false;
  if (!opsRegistered) {
    resolver.AddConv2D();
    resolver.AddMaxPool2D();
    resolver.AddShape();
    resolver.AddStridedSlice();
    resolver.AddPack();
    resolver.AddReshape();
    resolver.AddFullyConnected();
    resolver.AddLogistic();
    opsRegistered = true;
  }

  static tflite::MicroInterpreter static_interpreter(
      s_tflModel, resolver, tensor_arena, kTensorArenaSize);
  s_interpreter = &static_interpreter;

  if (s_interpreter->AllocateTensors() != kTfLiteOk) {
    Serial.println("[TFLM-INT8] GAGAL AllocateTensors() pada tensor_arena!");
    return false;
  }

  s_inputTensor    = s_interpreter->input(0);
  s_outputTensor   = s_interpreter->output(0);
  s_arenaUsedBytes = s_interpreter->arena_used_bytes();
  s_tflReady       = true;

  Serial.printf("[TFLM-INT8 + ESP-NN] Siap! Tensor Arena Terpakai: %u / %u bytes\n",
                (unsigned int)s_arenaUsedBytes, (unsigned int)kTensorArenaSize);
  return true;
}

static inline size_t tinycnn_arena_used_bytes() {
  return s_arenaUsedBytes;
}

static inline size_t tinycnn_arena_alloc_bytes() {
  return kTensorArenaSize;
}

// Eksekusi Inferensi TFLite Micro INT8 + ESP-NN dari Citra CLAHE 64x32 (uint8_t [0..255])
static inline float tinycnn_invoke_int8(const uint8_t *clahe64x32, int8_t *quantizedInputOut = nullptr) {
  if (!s_tflReady && !initTFLiteMicro()) return 0.0f;

  // Kuantisasi cepat uint8 [0..255] -> int8 [-128..127] (4 piksel sekaligus via XOR 0x80808080)
  int8_t *inData = s_inputTensor->data.int8;
  if ((((uintptr_t)clahe64x32 | (uintptr_t)inData) & 3U) == 0U) {
    const uint32_t *src32 = (const uint32_t *)clahe64x32;
    uint32_t *dst32       = (uint32_t *)inData;
    for (int i = 0; i < (32 * 64) / 4; i++) {
      dst32[i] = src32[i] ^ 0x80808080U;
    }
  } else {
    for (int i = 0; i < (32 * 64); i++) {
      inData[i] = (int8_t)((int)clahe64x32[i] - 128);
    }
  }

  if (quantizedInputOut) {
    memcpy(quantizedInputOut, inData, 32 * 64);
  }

  if (s_interpreter->Invoke() != kTfLiteOk) return 0.0f;

  const int8_t qOut = s_outputTensor->data.int8[0];
  const float scale = s_outputTensor->params.scale;
  const int zeroPt  = s_outputTensor->params.zero_point;
  return (float)((int)qOut - zeroPt) * scale;
}
