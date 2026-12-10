# Lab 2 Report: Intelligent IoT – Edge AI on NVIDIA Jetson Nano

**Course:** Intelligent IoT – Master in Artificial Intelligence (UDC), 2026/2027  
**Group members:** *[Add your names here]*

> **Draft status (initial report).** All numbers below come from the files in `results/`. Items marked **TODO** need information that only the people who ran the trials have (exact test conditions, names). The figures (trial frames, landmark overlays) are not in this repository because they show our faces; they are still on the Jetson in `~/nvdli-data/results/` if we decide to include some.

---

## 1. Platform and Setup

- **Hardware:** NVIDIA Jetson Nano Developer Kit (4 GB), Raspberry Pi Camera v2 on the MIPI CSI connector, 4 GB swap file configured on the microSD card.
- **Software:** JetPack L4T R32.7.1, NVIDIA DLI container `nvcr.io/nvidia/dli/dli-nano-ai:v2.0.2-r32.7.1` (Python 3.6.9, PyTorch 1.10.0, torchvision 0.11), JupyterLab on port 8888.
- **Camera fix:** our camera module is mounted upside down, so we subclassed `jetcam.CSICamera` (`FlippedCSICamera`) to add `nvvidconv flip-method=2` (180° rotation) to the GStreamer pipeline. The stock regression notebook defaults to a USB camera, so we added the same class there.
- **Evaluation tooling (`ml/`):** the DLI notebooks collect data, train and show live predictions, but they do not record any metrics. We added `ml/edge_eval.py` (live-trial logger, latency/FPS benchmark, offline regression error) and `ml/tegrastats_summary.py` (averages a `tegrastats` log). `ml/make_ml_notebooks.py` generates copies of the two DLI notebooks with these cells appended (`ml/notebooks/`). The originals were left untouched.
- **Notebook changes in the copies:** the *Train* button always trains on dataset `A`, so selecting `B` in the dropdown cannot accidentally train on the test set. We also removed the stock regression notebook's automatic `save model` call, which overwrote any saved model with an untrained one every time the cell ran.

**Model (both tasks):** ResNet-18 pretrained on ImageNet (`torchvision.models.resnet18(pretrained=True)`) with the final layer replaced: `Linear(512, 2)` for thumbs and `Linear(512, 6)` for FaceXY (x, y for three landmarks). Training settings are the DLI defaults: Adam (lr = 1e-3), batch size 8, `ColorJitter(0.2, 0.2, 0.2, 0.2)` augmentation, 224×224 input, all layers fine-tuned. The loss is cross-entropy for classification and MSE on coordinates normalised to [-1, 1] for regression.

---

## 2. Thumbs Classification and Generalisation

### 2.1 Dataset

All images were collected with the notebook's data-collection widget (224×224):

| Subset | Images / class | Content |
|---|---:|---|
| First 30 | 30 | One person, close to the camera, same background and illumination, varied thumb angle and hand (left/right) |
| Next 20 | 20 | A second person, further from the camera (upper body visible), same room |
| **Total** | **50** (100 images) | |

### 2.2 Training protocol

We collected all 50 images per class before training, so we built the two models of the guide's comparison as follows:

- **Improved model:** all 50 images/class, trained from the ImageNet weights.
- **Initial model:** only the first 30 images/class (oldest by timestamp), trained from fresh ImageNet weights with a fresh optimiser. We restricted the dataset in memory without deleting any files.

Both models were trained for **2 epochs**, not the 10 (+5) in the guide. The training accuracy shown by the notebook was already saturated after 1–2 epochs, and keeping the same number of epochs for both models means the only difference between them is the data. With batch size 8, this is about 16 optimiser steps for the initial model and 26 for the improved one. (Chronologically, the improved model was trained and tested first.)

### 2.3 Generalisation experiment (20 live trials per condition)

For each condition, we did 10 thumbs-up and 10 thumbs-down live trials. For every trial, the operator clicked the true class and `TrialLogger` classified the current camera frame and logged the prediction (`results/thumbs/trials.csv`).

| Experiment | Training samples / class | Test condition | Accuracy |
|---|---:|---|---:|
| Initial thumbs model | 30 | Baseline | 15/20 = **75%** |
| Initial thumbs model | 30 | Different background | 10/20 = **50%** |
| Initial thumbs model | 30 | Distance/position shift | 10/20 = **50%** |
| Initial thumbs model | 30 | Illumination or different user | 14/20 = **70%** |
| **Initial – overall** | 30 | 80 trials | 49/80 = **61.3%** |
| Improved thumbs model | 50 | Baseline | 19/20 = **95%** |
| Improved thumbs model | 50 | Different background | 20/20 = **100%** |
| Improved thumbs model | 50 | Distance/position shift | 18/20 = **90%** |
| Improved thumbs model | 50 | Illumination or different user | 18/20 = **90%** |
| **Improved – overall** | 50 | 80 trials | 75/80 = **93.8%** |

**TODO:** describe what "different background" and "illumination or different user" were exactly (which background, which light change, and whether the user was one of the two in the training set).

**Error analysis:**

- **The initial model is biased towards `thumbs_up`.** It got 37/40 thumbs-up trials right but only 12/40 thumbs-down. With a different background or at a different distance, it predicted `thumbs_up` for **all** 10 thumbs-down trials, so its 50% there is chance level for a balanced test.
- **The initial model's mistakes were confident.** The mean softmax score of its wrong predictions was 0.97, as high as for the correct ones (0.95). The output score therefore gives no warning when the input is out of distribution.
- **The improved model fixed most of these errors.** It got 40/40 thumbs-up and 35/40 thumbs-down. All 5 remaining errors were thumbs-down classified as thumbs-up (distance/position: 2, illumination/user: 2, baseline: 1), and their mean confidence dropped to 0.88.

**Interpretation:** The 30-image model was trained on one person, close to the camera, against one background. It learnt features that are correlated with those acquisition conditions, such as the size and position of the hand in the frame and the background, rather than the orientation of the thumb. As soon as these conditions changed, it fell back to one class. The 20 extra images of a second person at a larger distance did not add new classes or change the architecture, but they decorrelated the label from the person, scale and position. That raised the accuracy under every shifted condition (to 90–100%). The largest gains were for the background change (+50 pp) and the distance/position change (+40 pp).

---

## 3. Edge-AI Experiment: MAXN vs 5 W

**Method:**

- We ran the improved thumbs model in live mode, with a hand in front of the camera alternating gestures.
- **Power and load:** `sudo tegrastats --interval 1000` for 60 s per mode. `sudo` is needed, otherwise the `POM_*` power rails are not reported. The logs are averaged with `ml/tegrastats_summary.py`.
- **Latency:** `edge_eval.measure_latency()` timed 200 iterations of preprocessing, forward pass and copy to the CPU on a camera frame, after 20 warm-up iterations, with the live loop stopped.
- **Power modes:** `sudo nvpmodel -m 0` (MAXN) and `sudo nvpmodel -m 1` (5 W). The script also records the board state from sysfs to confirm the mode (CPUs online, maximum GPU frequency).

| Power mode | CPUs online / GPU max | GPU utilisation | CPU utilisation | Memory use | GPU / CPU temp. | Power (5 V in) | Latency (mean / p95) | FPS |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| MAXN | 4 cores / 921.6 MHz | 78% | 47% | 3.62 / 3.96 GB | 77.3 / 78.3 °C | **8.87 W** (GPU 3.89 W, CPU 1.84 W) | **38.9 / 42.7 ms** | **25.7** |
| 5 W | 2 cores / 614.4 MHz | 62% | 91% | 3.62 / 3.96 GB | 70.3 / 71.3 °C | **5.16 W** (GPU 1.56 W, CPU 0.88 W) | **68.2 / 78.2 ms** | **14.7** |

Raw data: `results/power/tegra_MAXN.log`, `results/power/tegra_5W.log`, `results/thumbs/latency.csv`. The CSV has three MAXN runs (38.2, 40.2 and 38.9 ms). The first two ran before training, but the computation does not depend on the weights; the table uses the last one, measured right before switching to 5 W.

**Analysis:**

- **Speed vs power.** MAXN is **1.75× faster** (latency 38.9 → 68.2 ms) and draws **1.72× more power** (5.16 → 8.87 W).
- **Energy per inference is practically identical:** 8.87 W / 25.7 FPS ≈ **345 mJ/frame** in MAXN vs 5.16 W / 14.7 FPS ≈ **351 mJ/frame** in 5 W. The 5 W mode does not make inference more efficient; it caps the instantaneous power and gives up throughput.
- **In 5 W the CPU becomes the bottleneck.** With only 2 cores online, CPU load rises to 91%, while the GPU is less busy than in MAXN (62% vs 78%). The Python live loop, the camera pipeline and the preprocessing (PIL conversion, normalisation) do not fit on two cores. Part of the slowdown is therefore CPU-bound, not GPU-bound.
- **5 W mode runs about 7 °C cooler** on both the GPU and the CPU.
- **Memory is nearly full in both modes** (3.6 of 4 GB, with about 0.5 GB in swap) because JupyterLab, the camera pipeline and PyTorch/CUDA share the 4 GB of RAM.
- **Caveat:** `POM_5V_IN` measures the whole board (including the camera), not only the SoC, which is why the "5 W" mode reads 5.2 W at the input.

**Is MAXN worth it?** It depends on the application:

- **Continuous real-time monitoring** (for example gesture control at ≥ 20 FPS): only MAXN meets the requirement, so the extra 3.7 W is justified.
- **Battery-powered or thermally constrained node** where a few frames per second are enough (presence or gesture events): the 5 W mode keeps the instantaneous power and the temperature lower with no penalty in energy per inference.
- **Duty-cycled operation** (wake up, classify, sleep): since the energy per frame is the same, the faster mode finishes sooner and the board can return to idle earlier, so MAXN is not a disadvantage there either.

---

## 4. FaceXY Regression

### 4.1 Data and protocol

- **Annotation convention:** `left_eye` / `right_eye` are the **subject's** left/right eye, so `left_eye` appears on the right side of the image. We checked that this was consistent in every saved sample.
- **Training set (dataset `A`):**
  - Initial: **20 images per landmark** (one person, various head poses).
  - Improved: **+20 per landmark** (40 in total), with the face at different positions in the frame and at different distances. **TODO:** confirm whether a second person or other conditions were included.
- **Test set (dataset `B`):** **10 images per landmark** (30 in total), taken after the initial training and never used for training. Same person, different poses, and the face generally lower in the frame than in the initial training set.
- **Training:**
  - Initial model: 10 epochs. We first trained 5, judged the live result to be poor, and continued for 5 more.
  - Improved model: the initial model fine-tuned for **5 additional epochs** on the extended dataset (15 in total), as in the guide.
- **Metric:** `edge_eval.regression_eval()` computes the Euclidean error between the predicted and the clicked position on each test image. It loads images exactly like the training dataset (OpenCV BGR array passed to PIL), without augmentation. It reports the error in pixels on the 224×224 image and normalised by the diagonal ($\sqrt{224^2+224^2}=316.8$ px).

### 4.2 Results

| Model | Training samples / landmark | Epochs | nose | left_eye | right_eye | **Mean localisation error** | Normalised | Test conditions |
|---|---:|---:|---:|---:|---:|---:|---:|---|
| Initial FaceXY | 20 | 10 | 75.5 px | 58.8 px | 88.2 px | **74.2 px** | 0.234 | Dataset B (30 unseen poses) |
| Improved FaceXY | 40 | 10 + 5 | 16.1 px | 27.3 px | 9.7 px | **17.7 px** | 0.056 | Same dataset B |

Per-image errors: `results/face/errors_initial.csv`, `results/face/errors_improved.csv`. The medians are 73.9 / 55.1 / 85.7 px (initial) and 13.6 / 26.7 / 7.8 px (improved).

**Analysis:**

- **The initial model overfitted.** On a subset of its own training images, its error was only about 6–10 px, but on the test poses it was 74 px. Visually, it predicted almost the same point (the upper right part of the head) for every test image and every landmark. In practice, it had memorised where the face usually was in the 20 training images, rather than learning to locate the landmarks. The test set had the face lower in the frame, which is the position shift that broke it.
- **The improved model reduced the mean error 4.2×, to 17.7 px (5.6% of the diagonal).** The extra samples covered more face positions and distances, so the landmark is now tracked across the image. `right_eye` (9.7 px) and `nose` (16.1 px) are within roughly one eye-width of the target.
- **`left_eye` is the weakest landmark (27.3 px).** Its predictions are systematically shifted down, towards the nose. It is the next candidate for targeted data collection.
- **Known label issue:** one `nose` training image (`137_41_bcc4e022-….jpg`) was clicked on the eye instead of the nose. We left it in the dataset. With 20–40 samples per landmark, a single wrong label can bias the prediction noticeably.

**TODO (optional):** live test of the improved model with a person who is not in any dataset (step 5 of the guide). One or two sentences on how well it followed their landmarks.

---

## 5. Optional Extension: Facial-Expression Classification

We also trained the four-class facial-expression classifier from the guide's optional exercise, with `CATEGORIES = ['none', 'happy', 'sad', 'angry']`. It is the same ResNet-18 transfer-learning set-up as the thumbs model, with `fc = Linear(512, 4)`, trained in the stock `classification_interactive.ipynb`. As the guide notes, the model classifies visible facial expressions only, not emotional state.

- **Training set (`emotions_A`):** 20 images per class (80 in total). **TODO:** number of epochs, who posed, and how exaggerated the expressions were.
- **Test set (`emotions_B`):** 10 images per class (11 for `sad`, 41 in total), collected after the training set and never used for training. **TODO:** describe the test conditions (same person? other background or distance?).
- **Evaluation:** offline on both sets with the saved model (`models/emotions/model.pth`), using the same image loading as the training dataset (`results/emotions/eval.csv`). The 93.8% accuracy on `emotions_A` confirms that the model was trained on A, so B is a genuine held-out test.

| Dataset | none | happy | sad | angry | **Accuracy** |
|---|---:|---:|---:|---:|---:|
| `emotions_A` (training) | 17/20 | 19/20 | 20/20 | 19/20 | 75/80 = **93.8%** |
| `emotions_B` (held-out test) | 6/10 | 8/10 | 11/11 | 3/10 | 28/41 = **68.3%** |

Confusion matrix on the test set (rows = true class, columns = prediction):

| true \ pred | none | happy | sad | angry |
|---|---:|---:|---:|---:|
| none | **6** | 0 | 4 | 0 |
| happy | 0 | **8** | 2 | 0 |
| sad | 0 | 0 | **11** | 0 |
| angry | 1 | 0 | 6 | **3** |

**Analysis:**

- **Overall result.** 68.3% on unseen images is well above chance (25% for four classes), but 25.5 pp below the training-set accuracy. With 20 images per class, the model generalises only partially, the same pattern as in the thumbs and FaceXY experiments.
- **Errors collapse into `sad`.** 12 of the 13 test errors were predicted as `sad`: 6 `angry`, 4 `none` and 2 `happy`. `sad` has perfect recall (11/11) because the model uses it as the default class when it is unsure. This is the same kind of bias that the 30-image thumbs model showed towards `thumbs_up`.
- **`angry` is the hardest class (3/10).** `angry`, `sad` and `none` mostly differ in subtle cues (eyebrows, mouth corners) that are only a few pixels in a 224×224 image of the whole head and shoulders. `happy` (a visible smile) is the easiest of the non-default classes (8/10).
- **Low confidence signals the errors.** The mean confidence of the wrong test predictions was 0.68, against 0.83 for the correct ones. Unlike the initial thumbs model, this model's softmax score does carry some signal about its errors.
- **Next step (as in the guide):** add images of `angry` and `none` under the test conditions, ideally from a second person, and retrain for a few more epochs.

---

## 6. Final Discussion

1. **Which changes in the acquisition conditions had the largest effect on classification performance?**  
   The **background change** and the **distance/position change**. Both dropped the initial model to 50% (chance level): it predicted `thumbs_up` for every thumbs-down trial. The illumination/user change was less harmful (70%), and even the baseline was only 75% because thumbs-down was the weaker class. In regression, the same kind of change (the face appearing lower in the frame than in training) multiplied the error by about 8 compared with the training images.

2. **Why can adding diverse training data improve generalisation even if the architecture is unchanged?**  
   With 30 images taken under one set of conditions, the label is perfectly correlated with nuisance factors (person, scale, position, background). The network can minimise the training loss by using those factors, which do not transfer. Adding examples where those factors vary while the label stays the same breaks the correlation. The cheapest features that still fit the data then become the ones that describe the gesture or landmark itself. We saw this as +32.5 pp overall accuracy in thumbs (61.3% → 93.8%) and a 4.2× lower localisation error in FaceXY, with the same ResNet-18 in both cases.

3. **What is the main trade-off observed between MAXN and 5 W modes?**  
   Throughput and latency versus instantaneous power and heat. MAXN gives 1.75× higher FPS (25.7 vs 14.7) for 1.72× higher power (8.9 vs 5.2 W) and about 7 °C higher temperature. The energy per inference is essentially the same (≈ 345–351 mJ/frame). In 5 W, the bottleneck also moves from the GPU to the two remaining CPU cores.

4. **For an IoT application, when would you prioritise lower power consumption over lower inference latency?**  
   When the node runs from a battery, solar panel or a power supply with a limited budget, or is passively cooled in an enclosure, and the application only needs occasional decisions or a few frames per second. Examples are presence or gesture triggers, periodic inspection, or wildlife and occupancy counting. In those cases, the power ceiling and the temperature limit the design, and latency below about 70 ms brings no benefit. MAXN is preferable when the decision must keep up with a fast-changing scene (interactive control, robotics, safety monitoring).

5. **Did the regression model generalise to poses, distances, or users that were not well represented in the training dataset?**  
   The initial model did not: with 20 images per landmark, it produced nearly constant predictions on unseen poses (74 px mean error, against about 8 px on its training images). After adding 20 samples per landmark with more varied face positions and distances, it generalised to the same unseen test poses with a 17.7 px mean error. It remains weakest on `left_eye`. **TODO:** add the result of the live test with an unseen user, if done.

**Conclusion:** On the Jetson Nano, the limiting factor was the dataset rather than the model. The same pretrained ResNet-18 went from chance level to 90–100% accuracy and from 74 px to 18 px error only by changing the training data. The hardware side brought its own constraint: the choice of power mode trades frame rate against power and heat, not energy efficiency. Deploying AI at the edge therefore requires designing the dataset, the model and the energy budget together.

---

## 7. Submitted Files

| Path | Content |
|---|---|
| `report.md` | This report |
| `ml/edge_eval.py` | Trial logger, latency/FPS benchmark, offline classification and regression evaluation |
| `ml/tegrastats_summary.py` | Averages `tegrastats` logs into the MAXN/5 W table |
| `ml/make_ml_notebooks.py` | Generates the notebook copies below from the DLI notebooks |
| `ml/notebooks/*_ml.ipynb` | DLI notebooks with our camera class, training fixes and evaluation cells |
| `models/thumbs/model_{initial,improved}.pth` | Thumbs ResNet-18 state dicts (`fc = Linear(512, 2)`; initial = 30 img/class, improved = 50 img/class) |
| `models/face/model_{initial,improved}.pth` | FaceXY ResNet-18 state dicts (`fc = Linear(512, 6)`; initial = 20 img/landmark, improved = 40) |
| `models/emotions/model.pth` | Facial-expression ResNet-18 state dict (`fc = Linear(512, 4)`, classes `['none', 'happy', 'sad', 'angry']`) |
| `results/emotions/eval.csv` | Per-image predictions of the emotions model on `emotions_A` and `emotions_B` |
| `results/thumbs/trials.csv` | All 160 live trials (model, condition, truth, prediction, confidence) |
| `results/thumbs/latency.csv` | Latency/FPS measurements |
| `results/power/tegra_*.log` | Raw `tegrastats` logs (60 s each) |
| `results/face/errors_*.csv` | Per-image localisation errors on test set B |
