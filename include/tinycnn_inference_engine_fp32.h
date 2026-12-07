#pragma once
#include <Arduino.h>
#include <stdint.h>
#include <stdlib.h>
#include <ESP_TF.h>
#include "model_drowsiness_fp32.h"
#include "tensorflow/lite/micro/micro_interpreter.h"
#include "tensorflow/lite/micro/micro_mutable_op_resolver.h"
#include "tensorflow/lite/schema/schema_generated.h"

// =========================================================================
// MESIN INFERENSI TENSORFLOW LITE FOR MICROCONTROLLERS (TFLM) BASELINE FP32
// Arsitektur : Tiny-CNN Full Precision (Float32 IEEE-754)
// Sumber     : g_model_drowsiness_fp32_data (53.084 bytes FlatBuffer)
// =========================================================================

static const unsigned int TINYCNN_FP32_PARAMS_COUNT = 11793;
static const unsigned int TINYCNN_FP32_PARAMS_BYTES = 47172;

// Scratchpad tabel Integral Image Auto-Tracker (dialokasikan di Octal PSRAM)
static int32_t *s_bufA = nullptr;

// Tensor Arena SRAM internal untuk TFLite Micro FP32 (puncak Conv1 32x64x8 float32 + Pool1 16x32x8 float32)
constexpr size_t kTensorArenaSize = 90 * 1024;
alignas(16) static uint8_t tensor_arena[kTensorArenaSize];

static const tflite::Model *s_tflModel            = nullptr;
static tflite::MicroInterpreter *s_interpreter    = nullptr;
static TfLiteTensor *s_inputTensor                = nullptr;
static TfLiteTensor *s_outputTensor               = nullptr;
static bool s_tflReady                            = false;
static size_t s_arenaUsedBytes                    = 0;

static bool initTFLiteMicro() {
  if (!s_bufA) {
    if (psramFound()) {
      s_bufA = (int32_t *)ps_malloc(4960 * sizeof(int32_t));
    }
    if (!s_bufA) {
      s_bufA = (int32_t *)malloc(4960 * sizeof(int32_t));
    }
  }
  if (s_tflReady) return true;

  s_tflModel = tflite::GetModel(g_model_drowsiness_fp32_data);
  if (!s_tflModel || s_tflModel->version() != TFLITE_SCHEMA_VERSION) {
    Serial.println("[TFLM-FP32] GAGAL: Versi skema FlatBuffer tidak sesuai!");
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
    Serial.println("[TFLM-FP32] GAGAL AllocateTensors() pada tensor_arena!");
    return false;
  }

  s_inputTensor    = s_interpreter->input(0);
  s_outputTensor   = s_interpreter->output(0);
  s_arenaUsedBytes = s_interpreter->arena_used_bytes();
  s_tflReady       = true;

  Serial.printf("[TFLM-FP32] Siap! Tensor Arena Terpakai: %u / %u bytes\n",
                (unsigned int)s_arenaUsedBytes, (unsigned int)kTensorArenaSize);
  return true;
}

static inline size_t tinycnn_arena_used_bytes() {
  return s_arenaUsedBytes;
}

static inline size_t tinycnn_arena_alloc_bytes() {
  return kTensorArenaSize;
}

// Eksekusi Inferensi TFLite Micro FP32 dari Citra CLAHE 64x32 (uint8_t [0..255])
static inline float tinycnn_invoke_fp32(const uint8_t *clahe64x32, float *fp32InputBuf = nullptr) {
  if (!s_tflReady && !initTFLiteMicro()) return 0.0f;

  float *inData       = s_inputTensor->data.f;
  const float inv255  = 1.0f / 255.0f;
  for (int i = 0; i < (32 * 64); i++) {
    inData[i] = (float)clahe64x32[i] * inv255;
  }

  if (s_interpreter->Invoke() != kTfLiteOk) return 0.0f;

  return s_outputTensor->data.f[0];
}
