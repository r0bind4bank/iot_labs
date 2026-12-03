#include <Arduino.h>
#include <Adafruit_MPU6050.h>
#include <Adafruit_Sensor.h>
#include <Wire.h>

#include "model.h"

#include <TensorFlowLite_ESP32.h>
#include <tensorflow/lite/micro/all_ops_resolver.h>
#include <tensorflow/lite/micro/micro_mutable_op_resolver.h>
#include <tensorflow/lite/micro/micro_error_reporter.h>
#include <tensorflow/lite/micro/micro_interpreter.h>
#include <tensorflow/lite/schema/schema_generated.h>

Adafruit_MPU6050 mpu;

constexpr float x_mean = 0.23967f;
constexpr float y_mean = -0.51003f;
constexpr float z_mean = 0.82224f;
constexpr float x_std = 0.41565f;
constexpr float y_std = 0.20965f;
constexpr float z_std = 9.97583f;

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

inline int8_t quantize(float x, float scale, float zero_point)
{
  return (x / scale) + zero_point;
}

inline float dequantize(int8_t x, float scale, float zero_point)
{
  return ((float)x - zero_point) * scale;
}

void tflu_initialization()
{
  Serial.println("TFLu initialization - start");

  // Load the TFLITE model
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

  // Initialize the TFLu interpreter. Using an array of tensor_arena_size bytes.
  tflu_interpreter = new tflite::MicroInterpreter(tflu_model,
                                                  tflu_ops_resolver, tensor_arena, tensor_arena_size, &tflu_error);
  // Allocate TFLu internal memory
  tflu_interpreter->AllocateTensors();

  // Get the pointers for the input and output tensors
  tflu_i_tensor = tflu_interpreter->input(0);
  tflu_o_tensor = tflu_interpreter->output(0);

  const auto *i_quantization = reinterpret_cast<TfLiteAffineQuantization *>(tflu_i_tensor->quantization.params);
  const auto *o_quantization = reinterpret_cast<TfLiteAffineQuantization *>(tflu_o_tensor->quantization.params);

  // Get the quantization parameters (per-tensor quantization)
  tflu_i_scale = i_quantization->scale->data[0];
  tflu_i_zero_point = i_quantization->zero_point->data[0];

  tflu_o_scale = o_quantization->scale->data[0];
  tflu_o_zero_point = o_quantization->zero_point->data[0];

  Serial.println("TFLu initialization - completed");
}

void setup()
{
  Serial.begin(115200);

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
  /* Get new sensor events with the readings */
  sensors_event_t a, g, temp;
  mpu.getEvent(&a, &g, &temp);

  float x = a.acceleration.x;
  float y = a.acceleration.y;
  float z = a.acceleration.z;

  float x_norm = (x - x_mean) / x_std;
  float y_norm = (y - y_mean) / y_std;
  float z_norm = (z - z_mean) / z_std;

  int8_t quantized_x = quantize(x_norm, tflu_i_scale, tflu_i_zero_point);
  int8_t quantized_y = quantize(y_norm, tflu_i_scale, tflu_i_zero_point);
  int8_t quantized_z = quantize(z_norm, tflu_i_scale, tflu_i_zero_point);

  tflu_i_tensor->data.int8[0] = quantized_x;
  tflu_i_tensor->data.int8[1] = quantized_y;
  tflu_i_tensor->data.int8[2] = quantized_z;

  // Run inference
  TfLiteStatus invoke_status = tflu_interpreter->Invoke();
  if (invoke_status != kTfLiteOk)
  {
    Serial.println("Error invoking the TFLu interpreter");
    return;
  }

  int8_t out_int8 = tflu_o_tensor->data.int8[0];
  float out_f = dequantize(out_int8, tflu_o_scale, tflu_o_zero_point);

  if (out_f < 0.5f)
  {
    Serial.println("Up");
  }
  else
  {
    Serial.println("Down");
  }

  delay(1000);
}
