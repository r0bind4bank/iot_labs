# Lab 1 Report: Machine Learning on Low-Power Devices (ESP32 + MPU6050)

**Course:** Intelligent IoT – Master in Artificial Intelligence (UDC), 2026/2027  
**Group members:** *[Add your names here]*

---

## 1. Overview of Tasks 1–5 (Initial Setup & Binary Model)

Before building the final prototype, we completed the five guided exercises using a Wemos D1 Mini ESP32, an MPU6050 IMU sensor, and PlatformIO:

1. **Hello World ESP32 (`01_HelloWorld`):** Verified USB-serial communication at `115200` baud (`Hello World` / `Hi!` loop).
2. **Hello World LED (`02_HelloWorld_LED`):** Wired an external LED in series with a 220 Ω resistor to `GPIO2` and `GND` and implemented the `pinMode` / `digitalWrite` blink loop.
3. **Hello World Accelerometer (`03_HelloWorld_Accelerometer`):** Connected the MPU6050 over I2C (`VCC -> 3V3`, `GND -> GND`, `SDA -> GPIO21`, `SCL -> GPIO22`) and read 3-axis acceleration, gyroscope, and temperature using `Adafruit_MPU6050`. During testing, the sensor initially returned `Failed to find MPU6050 chip`; running a quick I2C scan helped us isolate a loose breadboard row contact, after which the chip responded normally at `0x68` (`WHO_AM_I = 0x68`).
4. **Accelerometer Data CSV (`04_Accelerometer_Data_CSV`):** Logged `accel_x,accel_y,accel_z,orientation` over serial at 10 Hz (`delay(100)`) and cleaned the raw captures into `dataset.csv`.
5. **Prediction UpDown (`05_Prediction_UpDown`):** Trained and INT8-quantized the binary TensorFlow Lite model (`Dense(12, relu) -> Dropout(0.2) -> Dense(1, sigmoid)` with `binary_crossentropy`), exported `model.h`, and ran on-device inference on the ESP32. Two small build issues came up here: we had to restore the double underscores in `__attribute__ ((aligned(16)))` for `tensor_arena`, and pin `platform = espressif32@6.9.0` in `platformio.ini` because `TensorFlowLite_ESP32@1.0.0` does not compile against the newer ESP-IDF 6.x headers. After that, the ESP32 predicted `Up` and `Down` reliably in real time (100% test accuracy).

---

## 2. Proposed Prototype: Smart Fragile Package Monitor (Task 6)

### 2.1 Use Case & Motivation

For the main prototype, we framed the system as a **Smart Fragile Package Monitor** for shipping sensitive items (glass, electronics, lab equipment) that have "This Side Up" handling requirements and must avoid hard impacts.

In real logistics, simply knowing whether a box is upright at the end of a trip is not enough:
- A package might be tilted on its side (`Left` / `Right`) or flipped upside down (`Down`) during handling.
- Even if a box ends up sitting `Up`, it could have been dropped or hit hard along the way.

Our prototype addresses both problems directly on the ESP32 without needing an external server: a quantized 4-class TensorFlow Lite model tracks the package orientation continuously (shown both on Serial and via 2 LEDs), while an added real-time **shock/drop detector** uses the accelerometer and gyroscope to catch sudden impacts or freefall events immediately.

---

### 2.2 Four-Orientation Model: Up, Down, Left, Right (Task 6.1)

#### Dataset Collection & Balancing
We recorded ~2 minutes of accelerometer readings at 10 Hz for each of the four orientations (`0 = Up`, `1 = Down`, `2 = Left`, `3 = Right`). After removing 1 truncated line at the start of `training_right.csv`, we had **4,750 valid samples**:
- `Up (0)`: 1,204 samples (25.35%)
- `Down (1)`: 1,147 samples (24.15%)
- `Left (2)`: 1,207 samples (25.41%)
- `Right (3)`: 1,192 samples (25.09%)

Using undersampling (`sample(min_samples, random_state=42)` with `min_samples = 1147`), we balanced the dataset to **4,588 samples** (25.0% per class).

#### Z-Score Normalization
We standardized all three input axes before training and saved the exact mean and standard deviation to apply the same scaling on the ESP32:
- `accel_x`: mean = `0.52472`, std = `6.92138`
- `accel_y`: mean = `-0.42791`, std = `0.80505`
- `accel_z`: mean = `1.13822`, std = `7.06518`

Notice that `accel_y` has a much smaller standard deviation (`0.805`) than `accel_x` (`6.921`) and `accel_z` (`7.065`), because the four orientations (`Up`/`Down` along Z and `Left`/`Right` along X) mainly shift gravity between the X and Z axes while Y stays close to zero.

#### Model Changes & Evaluation
Starting from the 4-class notebook (`notebook_4orientations.ipynb`), we made the following changes relative to the binary Up/Down model:
- Converted integer labels into 4-element one-hot vectors using `tf.keras.utils.to_categorical(balanced_data[l_name], num_classes=4)`.
- Replaced the final layer with `layers.Dense(4, activation='softmax')`.
- Changed the loss function from `binary_crossentropy` to `categorical_crossentropy` (keeping `optimizer='adam'`, 30 epochs, batch size 64).
- Updated the evaluation cell to use `np.argmax(..., axis=1)` for the 4×4 confusion matrix and macro-averaged precision, recall, and F1-score.

On the held-out test set (344 samples: 91 Up, 80 Down, 81 Left, 92 Right), the model reached **100% accuracy** (precision = 1.00, recall = 1.00, F1 = 1.00 across all 4 classes). Full INT8 post-training quantization produced a **2.5 KB** `.tflite` file (`model.h` = 15 KB).

![Training and Validation Loss](report_figures/train_loss.png)
![Training and Validation Accuracy](report_figures/train_acc.png)
![4-Class Confusion Matrix](report_figures/confusion_matrix.png)

#### ESP32 Inference Changes (`06_Proposed_Prototype/src/main.cpp`)
Instead of reading a single sigmoid output byte (`tflu_o_tensor->data.int8[0]`), the firmware loops over all 4 output neurons, dequantizes each score with `tflu_o_scale` and `tflu_o_zero_point`, and selects the class index with the highest score (`argmax`). Because our physical breadboard on the desk was rotated 180° relative to the capture orientation along the X axis, we matched the label/LED mapping for indices 2 and 3 so that tilting physically left prints `Left` and tilting right prints `Right`.

---

### 2.3 Hardware Wiring & 2-LED Orientation Indicator (Task 6.2)

We kept the MPU6050 on the I2C bus and added two LEDs with 220 Ω current-limiting resistors on the breadboard:

| Component | Pin on Component | Pin on Wemos D1 Mini ESP32 |
|---|---|---|
| MPU6050 | `VCC` | `3V3` |
| MPU6050 | `GND` | `GND` |
| MPU6050 | `SDA` | `GPIO21` |
| MPU6050 | `SCL` | `GPIO22` |
| LED 1 (Left) | Anode (`+`) via 220 Ω resistor | `GPIO17` |
| LED 2 (Right) | Anode (`+`) via 220 Ω resistor | `GPIO16` |
| LED 1 & LED 2 | Cathodes (`-`) | Common `GND` |

The `setOrientationLeds()` function maps the predicted class directly to the required LED pattern:
- **Up (package upright):** LED 1 ON, LED 2 ON
- **Down (package upside down):** LED 1 OFF, LED 2 OFF
- **Left (tilted left):** LED 1 ON, LED 2 OFF
- **Right (tilted right):** LED 1 OFF, LED 2 ON

*[Insert photo of the breadboard prototype with MPU6050 + 2 LEDs here]*

---

### 2.4 Extra Functionality: Real-Time Shock / Drop Detection (Task 6.3)

#### Purpose & Rationale
For a fragile package monitor, orientation alone misses a major failure mode: a sharp drop or knock where the box bounces back upright. Since the MPU6050 already gives us both 3-axis linear acceleration and 3-axis angular velocity in `mpu.getEvent(&a, &g, &temp)`, we can detect impacts and drops directly on the ESP32 with zero extra hardware and almost no extra RAM/CPU cost.

#### Implementation Details
1. **Faster sampling without spamming Serial:** The original template used `delay(1000)`, which is too slow to reliably catch a brief impact. We changed the main loop to sample every `100 ms` (`delay(100)`) and used `millis()` (`lastPrintTime`) so that the predicted orientation is still printed once per second while shock detection runs at 10 Hz.
2. **Orientation-independent shock & freefall check:** In any static orientation (`Up`, `Down`, `Left`, `Right`), the 3D acceleration vector magnitude
   $$a_{\text{mag}} = \sqrt{a_x^2 + a_y^2 + a_z^2}$$
   stays close to gravity ($\approx 9.81\text{ m/s}^2$). A hard knock spikes $a_{\text{mag}}$ well above $9.81$, while a drop (freefall) pulls it toward $0$. We therefore trigger an alert whenever:
   - $|a_{\text{mag}} - 9.81| > 6.5\text{ m/s}^2$ (`ACCEL_SHOCK_DIFF`), **or**
   - the 3D gyroscope magnitude $\omega_{\text{mag}} = \sqrt{g_x^2 + g_y^2 + g_z^2} > 4.5\text{ rad/s}$ (`GYRO_SHOCK_LIMIT`), which catches violent shaking or sudden twisting.
3. **Immediate Visual & Serial Alert:** When a shock or drop is detected, the ESP32 prints an alert with the measured values:
   ```
   ALERT: Shock/drop detected! (accel=18.42 m/s^2, gyro=5.13 rad/s)
   ```
   and calls `flashShockAlert()`, which rapidly flashes both LEDs 4 times (80 ms ON / 80 ms OFF) so the impact is immediately visible, then returns to normal orientation tracking.

#### Testing & Limitations
Testing on the desk confirmed that normal gentle rotation between `Up`, `Down`, `Left`, and `Right` switches the LEDs cleanly without false shock alerts, while tapping/dropping or shaking the breadboard reliably triggers the rapid LED flash and Serial alert.

One practical limitation is that the thresholds (`6.5 m/s²` and `4.5 rad/s`) are fixed heuristics chosen for desk testing; in a real deployment, they would be calibrated to the fragility of the specific cargo, and shock events could be persisted to non-volatile flash memory (NVS) so a recipient can inspect past impacts after delivery.

---

## 3. Submitted Files

- `projects/01_HelloWorld/` – ESP32 Serial Hello World
- `projects/02_HelloWorld_LED/` – Blinking LED on GPIO2
- `projects/03_HelloWorld_Accelerometer/` – Raw MPU6050 readings
- `projects/04_Accelerometer_Data_CSV/` – CSV logger + Up/Down captures
- `projects/05_Prediction_UpDown/` – Binary TFLite notebook, `model.h`, and ESP32 firmware
- `projects/06_Proposed_Prototype/` – 4-class dataset (`dataset.csv`), `notebook_4orientations.ipynb`, INT8 `model.h`, and final Smart Fragile Package Monitor firmware (4 orientations + 2 LEDs + shock/drop detection)
