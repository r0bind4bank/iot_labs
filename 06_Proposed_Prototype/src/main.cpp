#include <Arduino.h>
#include <Adafruit_MPU6050.h>
#include <Adafruit_Sensor.h>
#include <Wire.h>
#include <math.h>

#include "model.h"

#include <TensorFlowLite_ESP32.h>
#include <tensorflow/lite/micro/all_ops_resolver.h>
#include <tensorflow/lite/micro/micro_mutable_op_resolver.h>
#include <tensorflow/lite/micro/micro_error_reporter.h>
#include <tensorflow/lite/micro/micro_interpreter.h>
#include <tensorflow/lite/schema/schema_generated.h>

Adafruit_MPU6050 mpu;

// 2 LED pins (6.2)
const int LED1_PIN = 17; // Left
const int LED2_PIN = 16; // Right

// Thresholds for shock / drop detection (6.3)
constexpr float ACCEL_SHOCK_DIFF = 6.5f; // deviation from ~9.81 m/s^2 (impact or freefall)
constexpr float GYRO_SHOCK_LIMIT = 4.5f; // rad/s sudden rotation

// Z-score normalization values from 4-orientation training dataset
constexpr float x_mean = 0.52472f;
constexpr float y_mean = -0.42791f;
constexpr float z_mean = 1.13822f;
constexpr float x_std = 6.92138f;
constexpr float y_std = 0.80505f;
constexpr float z_std = 7.06518f;

const char *labels[4] = {"Up", "Down", "Right", "Left"};

// TensorFlow Lite for Microcontroller global variables
const tflite::Model *tflu_model = nullptr;
tflite::MicroInterpreter *tflu_interpreter = nullptr;
TfLiteTensor *tflu_i_tensor = nullptr;
TfLiteTensor *tflu_o_tensor = nullptr;
tflite::MicroErrorReporter tflu_error;

constexpr int tensor_arena_size = 4 * 1024;
byte tensor_arena[tensor_arena_size] __attribute__ ((aligned(16)));
float tflu_i_scale = 0.0f;
float tflu_o_scale = 0.0f;
int32_t tflu_i_zero_point = 0;
int32_t tflu_o_zero_point = 0;

unsigned long lastPrintTime = 0;

inline int8_t quantize(float x, float scale, float zero_point)
{
  return (x / scale) + zero_point;
}

inline float dequantize(int8_t x, float scale, float zero_point)
{
  return ((float)x - zero_point) * scale;
}

void setOrientationLeds(int orientation)
{
  if (orientation == 0) // Up: both ON
  {
    digitalWrite(LED1_PIN, HIGH);
    digitalWrite(LED2_PIN, HIGH);
  }
  else if (orientation == 1) // Down: both OFF
  {
    digitalWrite(LED1_PIN, LOW);
    digitalWrite(LED2_PIN, LOW);
  }
  else if (orientation == 2) // Right: LED 2 ON, LED 1 OFF
  {
    digitalWrite(LED1_PIN, LOW);
    digitalWrite(LED2_PIN, HIGH);
  }
  else if (orientation == 3) // Left: LED 1 ON, LED 2 OFF
  {
    digitalWrite(LED1_PIN, HIGH);
    digitalWrite(LED2_PIN, LOW);
  }
}

void flashShockAlert()
{
  for (int i = 0; i < 4; i++)
  {
    digitalWrite(LED1_PIN, HIGH);
    digitalWrite(LED2_PIN, HIGH);
    delay(80);
    digitalWrite(LED1_PIN, LOW);
    digitalWrite(LED2_PIN, LOW);
    delay(80);
  }
}

void tflu_initialization()
{
  Serial.println("TFLu initialization - start");

  tflu_model = tflite::GetModel(orientation_model_tflite);
  if (tflu_model->version() != TFLITE_SCHEMA_VERSION)
  {
    Serial.print(tflu_model->version());
    Serial.println("");
    Serial.print(TFLITE_SCHEMA_VERSION);
    Serial.println("");
    while (1)
      ;
  }

  tflite::AllOpsResolver tflu_ops_resolver;

  tflu_interpreter = new tflite::MicroInterpreter(tflu_model,
                                                  tflu_ops_resolver, tensor_arena, tensor_arena_size, &tflu_error);
  tflu_interpreter->AllocateTensors();

  tflu_i_tensor = tflu_interpreter->input(0);
  tflu_o_tensor = tflu_interpreter->output(0);

  const auto *i_quantization = reinterpret_cast<TfLiteAffineQuantization *>(tflu_i_tensor->quantization.params);
  const auto *o_quantization = reinterpret_cast<TfLiteAffineQuantization *>(tflu_o_tensor->quantization.params);

  tflu_i_scale = i_quantization->scale->data[0];
  tflu_i_zero_point = i_quantization->zero_point->data[0];

  tflu_o_scale = o_quantization->scale->data[0];
  tflu_o_zero_point = o_quantization->zero_point->data[0];

  Serial.println("TFLu initialization - completed");
}

void setup()
{
  Serial.begin(115200);

  pinMode(LED1_PIN, OUTPUT);
  pinMode(LED2_PIN, OUTPUT);
  digitalWrite(LED1_PIN, LOW);
  digitalWrite(LED2_PIN, LOW);

  if (!mpu.begin())
  {
    Serial.println("Failed to find MPU6050 chip");
    while (1)
    {
      delay(10);
    }
  }

  Serial.println("Setup complete.");

  tflu_initialization();
}

void loop()
{
  sensors_event_t a, g, temp;
  mpu.getEvent(&a, &g, &temp);

  float x = a.acceleration.x;
  float y = a.acceleration.y;
  float z = a.acceleration.z;

  // Extra functionality (6.3): Shock / drop detection
  float accel_mag = sqrtf(x * x + y * y + z * z);
  float gyro_mag = sqrtf(g.gyro.x * g.gyro.x + g.gyro.y * g.gyro.y + g.gyro.z * g.gyro.z);

  if (fabsf(accel_mag - 9.81f) > ACCEL_SHOCK_DIFF || gyro_mag > GYRO_SHOCK_LIMIT)
  {
    Serial.print("ALERT: Shock/drop detected! (accel=");
    Serial.print(accel_mag, 2);
    Serial.print(" m/s^2, gyro=");
    Serial.print(gyro_mag, 2);
    Serial.println(" rad/s)");
    flashShockAlert();
    return;
  }

  // Z-score normalization
  float x_norm = (x - x_mean) / x_std;
  float y_norm = (y - y_mean) / y_std;
  float z_norm = (z - z_mean) / z_std;

  // Quantize inputs
  tflu_i_tensor->data.int8[0] = quantize(x_norm, tflu_i_scale, tflu_i_zero_point);
  tflu_i_tensor->data.int8[1] = quantize(y_norm, tflu_i_scale, tflu_i_zero_point);
  tflu_i_tensor->data.int8[2] = quantize(z_norm, tflu_i_scale, tflu_i_zero_point);

  // Run inference
  TfLiteStatus invoke_status = tflu_interpreter->Invoke();
  if (invoke_status != kTfLiteOk)
  {
    Serial.println("Error invoking the TFLu interpreter");
    return;
  }

  // Dequantize all 4 softmax outputs and pick highest probability
  int best_class = 0;
  float best_score = dequantize(tflu_o_tensor->data.int8[0], tflu_o_scale, tflu_o_zero_point);
  for (int i = 1; i < 4; i++)
  {
    float score = dequantize(tflu_o_tensor->data.int8[i], tflu_o_scale, tflu_o_zero_point);
    if (score > best_score)
    {
      best_score = score;
      best_class = i;
    }
  }

  // Update LEDs immediately (6.2)
  setOrientationLeds(best_class);

  // Print orientation every 1 second (6.1)
  if (millis() - lastPrintTime >= 1000)
  {
    lastPrintTime = millis();
    Serial.println(labels[best_class]);
  }

  delay(100);
}
