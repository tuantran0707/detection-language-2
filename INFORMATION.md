# INFORMATION — Kiến trúc & Workflow chi tiết

Tài liệu này mô tả sâu về cách hệ thống **Điều khiển xe ô tô bằng cử chỉ bàn tay** hoạt động: từ pixel camera đến tín hiệu GPIO ra relay. Đọc kèm [README.md](README.md) (hướng dẫn sử dụng).

---

## Mục lục
1. [Tổng quan hệ thống](#1-tổng-quan-hệ-thống)
2. [Sơ đồ kiến trúc](#2-sơ-đồ-kiến-trúc)
3. [Pipeline dữ liệu chi tiết](#3-pipeline-dữ-liệu-chi-tiết)
4. [Mô hình AI](#4-mô-hình-ai)
5. [Workflow phát triển (3 giai đoạn)](#5-workflow-phát-triển-3-giai-đoạn)
6. [Workflow runtime (chạy thật)](#6-workflow-runtime-chạy-thật)
7. [Mô đun phần mềm](#7-mô-đun-phần-mềm)
8. [Phần cứng & đấu nối](#8-phần-cứng--đấu-nối)
9. [Cơ chế an toàn & chống nhiễu](#9-cơ-chế-an-toàn--chống-nhiễu)
10. [Hiệu năng & tối ưu](#10-hiệu-năng--tối-ưu)
11. [Mở rộng](#11-mở-rộng)

---

## 1. Tổng quan hệ thống

Hệ thống nhận hình ảnh từ **Camera CSI** gắn trên trần xe (hoặc gần táp-lô), phát hiện bàn tay người lái, phân loại cử chỉ thành 1 trong 7 hành động (+ lớp nền `none`), rồi điều khiển 4 relay tương ứng với:

- Đèn xi-nhan trái
- Đèn xi-nhan phải
- Còi (xung 1 giây)
- Mô-tơ gạt nước

Toàn bộ chạy **offline trên Raspberry Pi 4**, không cần Internet, không cần đám mây.

### Vì sao chọn cách tiếp cận MediaPipe + MLP?

| Tiêu chí | CNN từ ảnh thô | **MediaPipe + MLP (đã chọn)** |
|---|---|---|
| FPS trên Pi 4 | 2–5 | **20–30** |
| Số mẫu cần thu/lớp | 2 000+ | **300–500** |
| Bất biến ánh sáng / nền / màu da | Kém | **Rất tốt** |
| Dung lượng model | 5–50 MB | **~30 KB** |
| Thời gian train | 30 phút – vài giờ | **30 giây – 2 phút** |

MediaPipe Hands của Google đã được train trên hàng triệu ảnh; ta chỉ tận dụng output (21 điểm 3-D) làm đặc trưng đầu vào cho một mạng MLP rất nhỏ.

---

## 2. Sơ đồ kiến trúc

### 2.1 Sơ đồ tổng quan

```
┌────────────────────────────────────────────────────────────────────────────┐
│                            Raspberry Pi 4                                  │
│                                                                            │
│  ┌──────────┐  BGR frame  ┌──────────────┐  21 landmarks  ┌─────────────┐  │
│  │ Camera   │ ──────────► │  MediaPipe   │ ─────────────► │  Normalize  │  │
│  │   CSI    │  640x480    │    Hands     │    (x,y,z)*21  │  → vec(42)  │  │
│  └──────────┘             └──────────────┘                └──────┬──────┘  │
│                                                                  │         │
│                                                                  ▼         │
│  ┌──────────────┐  action  ┌──────────────┐  label,conf  ┌─────────────┐  │
│  │   Debounce   │ ◄─────── │ CarController│ ◄─────────── │  TFLite MLP │  │
│  │  + Cooldown  │          │   (GPIO)     │              │  (32 KB)    │  │
│  └──────┬───────┘          └──────┬───────┘              └─────────────┘  │
│         │                         │                                        │
└─────────┼─────────────────────────┼────────────────────────────────────────┘
          │                         │ GPIO 17/27/22/23
          ▼                         ▼
    Hiển thị overlay         ┌──────────────┐    ┌──────────────────────┐
    (cv2.imshow)             │ Module Relay │ ─► │  Đèn / Còi / Gạt     │
                             │  4 kênh 5V   │    │  (qua nguồn 12V xe)  │
                             └──────────────┘    └──────────────────────┘
```

### 2.2 Các tầng (layer)

| Tầng | Thành phần | Trách nhiệm |
|---|---|---|
| **Sensing** | Camera CSI + `picamera2` | Thu khung hình ổn định 30 FPS |
| **Perception** | `hand_tracker.py` (MediaPipe) | Phát hiện tay, trả về 21 landmark |
| **Feature** | `_landmarks_to_features()` | Chuẩn hóa landmark → vector 42-D |
| **Classification** | `gesture_classifier.py` (TFLite) | Vec(42) → (label, confidence) |
| **Decision** | `main.py` (debounce + cooldown) | Chuyển dự đoán thành lệnh ổn định |
| **Actuation** | `car_controller.py` (RPi.GPIO) | Điều khiển relay |
| **Physical** | Relay + nguồn 12V xe | Đóng/ngắt mạch tải thật |

---

## 3. Pipeline dữ liệu chi tiết

Cho mỗi khung hình (~33 ms / frame ở 30 FPS):

```
[1] Capture           BGR uint8 (480, 640, 3)
       │
       ▼
[2] Flip horizontal   – để người dùng nhìn như gương → cử chỉ trực quan
       │
       ▼
[3] BGR → RGB         – MediaPipe yêu cầu RGB
       │
       ▼
[4] MediaPipe Hands   – CNN nội bộ → 21 landmark (x, y, z) ∈ [0,1]
       │              – Mỗi landmark là 1 khớp ngón tay (cổ tay, đốt, đầu ngón)
       ▼
[5] Normalize         – Dịch về cổ tay (landmark 0)
       │              – Scale theo khoảng cách max
       │              – Flatten (x, y) của 21 điểm → vector 42-D
       │              ⇒ BẤT BIẾN với vị trí & kích thước bàn tay trong khung hình
       ▼
[6] MLP TFLite        – 42 → 128 → 64 → 32 → 8 (softmax)
       │              – Output: xác suất cho 8 lớp
       ▼
[7] Argmax + threshold  – Nếu max < 0.80 → "none"
       │
       ▼
[8] Debounce          – Đếm số frame liên tiếp cùng nhãn
       │              – Đủ 6 frame → coi là cử chỉ thật
       ▼
[9] Cooldown          – Sau khi kích hoạt, chờ 1.0s mới nhận lệnh kế
       │
       ▼
[10] Dispatch         – CarController gọi hàm tương ứng → set GPIO
```

### 3.1 21 landmark của MediaPipe Hands

```
          8   12  16  20      ← đầu ngón
          │   │   │   │
       7  11  15  19          ← đốt thứ 2
       │   │   │   │
       6  10  14  18          ← đốt thứ 1
       │   │   │   │
   4   5   9   13  17         ← khớp đốt-bàn (MCP)
   │
   3                          ← ngón cái
   │
   2
   │
   1
   │
   0  ← CỔ TAY (gốc tọa độ sau khi normalize)
```

### 3.2 Vì sao phải normalize?

- Bàn tay xa/gần camera → kích thước khác nhau → cùng cử chỉ ra vector khác.
- Vị trí khác nhau trong khung → cùng cử chỉ ra vector khác.
- Sau khi dịch về cổ tay + scale theo max-distance, **mọi bàn tay có cùng cử chỉ đều cho vector gần giống nhau** → MLP học dễ hơn rất nhiều, cần ít dữ liệu hơn.

---

## 4. Mô hình AI

### 4.1 Kiến trúc MLP

```
Input(42)
  │
  ├─► Dense(128, ReLU) ─► Dropout(0.3)
  │
  ├─► Dense(64,  ReLU) ─► Dropout(0.2)
  │
  ├─► Dense(32,  ReLU)
  │
  └─► Dense(8,   Softmax)   ← 8 lớp cử chỉ
```

- **Tổng tham số**: ~14 000 (rất nhẹ).
- **Loss**: `sparse_categorical_crossentropy`.
- **Optimizer**: Adam, learning rate 1e-3.
- **Early stopping**: theo `val_accuracy`, patience 15, restore best weights.
- **Quantization**: `tf.lite.Optimize.DEFAULT` → giảm ~4 lần kích thước, tăng tốc inference.

### 4.2 Chia tập dữ liệu

```
Toàn bộ dữ liệu (landmarks.csv)
       │
       ├── 70% Train   ── fit
       ├── 15% Val     ── early stopping
       └── 15% Test    ── đánh giá cuối + confusion matrix
```

Sử dụng `stratify=y` để đảm bảo tỉ lệ nhãn cân bằng trong cả 3 tập.

### 4.3 Kỳ vọng

Với 300–500 mẫu/lớp, chất lượng dữ liệu tốt (đa dạng góc tay, vị trí, người làm):

- Test accuracy: **96–99%**
- Inference time trên Pi 4: **< 2 ms / frame**

---

## 5. Workflow phát triển (3 giai đoạn)

```
┌─────────────────┐    ┌─────────────────┐    ┌─────────────────┐
│   GIAI ĐOẠN 1   │ -► │   GIAI ĐOẠN 2   │ -► │   GIAI ĐOẠN 3   │
│  THU DỮ LIỆU    │    │     TRAIN AI    │    │   DEPLOY & RUN  │
└─────────────────┘    └─────────────────┘    └─────────────────┘
   collect_data.py        train.py              main.py
        │                     │                     │
        ▼                     ▼                     ▼
  data/landmarks.csv    model/*.tflite         GPIO output
```

### Giai đoạn 1 — Thu thập dữ liệu (`collect_data.py`)

```
START
  │
  ▼
Mở camera ──► Mở MediaPipe ──► Mở CSV (append mode)
  │
  ▼
┌───── LOOP từng frame ─────────────────────┐
│  Đọc frame                                │
│     │                                     │
│     ▼                                     │
│  MediaPipe → 21 landmark hay None         │
│     │                                     │
│     ▼                                     │
│  Có tay? ── Yes ──► Normalize → vec(42)   │
│     │                  │                  │
│     │ No               ▼                  │
│     │              Recording? ── Yes ──►  │
│     │                  │       Ghi 1 dòng│
│     │                  │ No     [label, f0…f41]
│     │                  │           │      │
│     ▼                  ▼           ▼      │
│  Vẽ overlay, hiển thị, đọc phím (s/q/c)  │
└───────────────────────────────────────────┘
  │
  ▼
Đóng file, đóng camera
END
```

**Mục tiêu chất lượng**: với MỖI nhãn, thu các điều kiện sau:
- 3–4 vị trí tay khác nhau trong khung hình
- 3–4 khoảng cách camera khác nhau
- 2–3 góc xoay cổ tay
- Nếu được, 2–3 người làm
- Cả tay trái và tay phải (nếu cử chỉ không phụ thuộc tay)

### Giai đoạn 2 — Train (`train.py`)

```
START
  │
  ▼
Đọc landmarks.csv ─► DataFrame
  │
  ▼
LabelEncoder fit theo config.GESTURES (giữ thứ tự cố định)
  │
  ▼
Train/Val/Test split (stratify)
  │
  ▼
Build MLP (Keras Sequential)
  │
  ▼
model.fit(... callbacks=[EarlyStopping])
  │
  ▼
Đánh giá trên Test: accuracy, classification_report, confusion_matrix
  │
  ▼
TFLiteConverter (+ quantization) ─► model/gesture_model.tflite
  │
  ▼
Ghi labels.txt + confusion_matrix.png
END
```

### Giai đoạn 3 — Deploy

Copy 2 file từ PC sang Pi (nếu train trên PC để nhanh hơn):
```
model/gesture_model.tflite
model/labels.txt
```
Sau đó chạy [main.py](main.py) trên Pi.

---

## 6. Workflow runtime (chạy thật)

```
                ┌─────────────────────────────────────┐
                │  main.py                            │
                │                                     │
   Camera CSI ──┼──► HandTracker ──► GestureClassifier│
                │         │                  │        │
                │         ▼                  ▼        │
                │   Overlay vẽ     (gesture, conf)    │
                │                          │          │
                │                          ▼          │
                │              ┌── streak counter ──┐ │
                │              │ streak ≥ 6 ?       │ │
                │              │ cooldown hết ?     │ │
                │              └─────────┬──────────┘ │
                │                        │ yes        │
                │                        ▼            │
                │              CarController.dispatch │
                │                        │            │
                └────────────────────────┼────────────┘
                                         ▼
                                  RPi.GPIO → Relay
```

### Sequence điển hình: Người lái giơ ngón trỏ chỉ trái

| Time (ms) | Sự kiện | Trạng thái |
|---:|---|---|
| 0   | Frame #1: thấy cử chỉ `left_on`, conf 0.92 | streak=1 |
| 33  | Frame #2: `left_on` 0.94 | streak=2 |
| 66  | Frame #3: `left_on` 0.91 | streak=3 |
| 99  | Frame #4: `left_on` 0.95 | streak=4 |
| 132 | Frame #5: `left_on` 0.93 | streak=5 |
| 165 | Frame #6: `left_on` 0.96 | **streak=6 → DISPATCH** → GPIO17 LOW → đèn trái BẬT |
| 198 | Frame #7: `left_on` 0.95 | streak=7, cooldown đang chạy, không lặp |
| ... | Người lái hạ tay | streak reset khi đổi nhãn |
| 1165| Cooldown hết, sẵn sàng nhận lệnh mới | |

### Hành động đặc biệt: `horn` (còi)

```
dispatch("horn")
   │
   ▼
threading.Thread(_pulse)
   │
   ├── set("horn", True)   → GPIO22 LOW → còi kêu
   ├── sleep(1.0)
   └── set("horn", False)  → GPIO22 HIGH → còi tắt
```

Thread riêng nên vòng lặp camera không bị chặn 1 giây.

---

## 7. Mô đun phần mềm

```
detect-language/
│
├── config.py                 ← Cấu hình tập trung
│
├── hand_tracker.py           ← Tầng PERCEPTION
│     class HandTracker
│       .process(frame) → (features, raw_results)
│       .draw(frame, raw_results)
│
├── gesture_classifier.py     ← Tầng CLASSIFICATION
│     class GestureClassifier
│       .predict(features) → (label, confidence)
│
├── car_controller.py         ← Tầng ACTUATION
│     class CarController(simulate=False)
│       .dispatch(gesture)
│       .left_on()/.left_off()/.right_on()/.right_off()
│       .horn()        # xung 1s trên thread riêng
│       .wiper_on()/.wiper_off()
│       .cleanup()
│
├── collect_data.py           ← Tool thu dữ liệu
├── train.py                  ← Tool train + xuất TFLite
└── main.py                   ← Orchestrator runtime
```

### Phụ thuộc giữa các module

```
main.py
  ├─► hand_tracker.HandTracker
  │       └─► mediapipe
  ├─► gesture_classifier.GestureClassifier
  │       └─► tflite_runtime (Pi) | tensorflow (PC)
  ├─► car_controller.CarController
  │       └─► RPi.GPIO (Pi) | (none nếu simulate)
  └─► config

collect_data.py
  ├─► hand_tracker.HandTracker
  └─► config

train.py
  ├─► tensorflow / sklearn / pandas
  └─► config
```

---

## 8. Phần cứng & đấu nối

### 8.1 Linh kiện

| # | Linh kiện | Số lượng | Ghi chú |
|---|---|---|---|
| 1 | Raspberry Pi 4 (2GB+) | 1 | OS: Raspberry Pi OS 64-bit Bookworm |
| 2 | Camera CSI (Pi Cam v2 / v3) | 1 | Cắm vào cổng CSI, bật trong `raspi-config` |
| 3 | Module relay 4 kênh 5V (có opto-cách ly) | 1 | Active LOW |
| 4 | Nguồn 5V/3A cho Pi | 1 | USB-C |
| 5 | Dây dupont female-female | ~10 | |
| 6 | (Tải thật) đèn 12V / còi xe / mô-tơ gạt | | Trên xe thật, qua cầu chì riêng |

### 8.2 Sơ đồ đấu nối

```
Raspberry Pi 4 (BCM)              Module Relay 4 kênh
┌────────────────┐                ┌───────────────────┐
│ 5V       (pin 2)├──────────────►│ VCC               │
│ GND      (pin 6)├──────────────►│ GND               │
│ GPIO17  (pin 11)├──────────────►│ IN1  → Đèn trái   │
│ GPIO27  (pin 13)├──────────────►│ IN2  → Đèn phải   │
│ GPIO22  (pin 15)├──────────────►│ IN3  → Còi        │
│ GPIO23  (pin 16)├──────────────►│ IN4  → Gạt nước   │
└────────────────┘                └─────┬─────────────┘
                                        │
                                        │ COM ──── (+12V xe, qua cầu chì)
                                        │ NO  ──── (+ của tải)
                                        │ (- tải) ──── GND xe
```

> **CẢNH BÁO**: Mạch điện xe ô tô là 12V DC dòng lớn (còi 5–10A, đèn 1–3A). Phải dùng relay có dòng ≥ tải và cầu chì riêng. Không bao giờ nối trực tiếp Pi vào điện xe.

### 8.3 Lắp đặt camera trong xe

- Vị trí lý tưởng: gắn cố định trên cụm gương chiếu hậu, hướng xuống vùng vô-lăng / cần số.
- Tránh ngược sáng (camera đối diện kính lái buổi trưa).
- Khung hình nên thấy được vùng tay người lái ~0.3–0.8m từ camera.

---

## 9. Cơ chế an toàn & chống nhiễu

| Cơ chế | Tham số | Mục đích |
|---|---|---|
| **Confidence threshold** | `CONFIDENCE_THRESHOLD = 0.80` | Bỏ dự đoán mơ hồ |
| **Debounce N-frame** | `CONFIRM_FRAMES = 6` | Phải thấy cử chỉ ổn định ~200ms |
| **Cooldown** | `ACTION_COOLDOWN_S = 1.0` | Tránh kích nhiều lần liên tiếp |
| **Lớp `none`** | Train rõ ràng với nhiều mẫu nền | Tránh false positive khi không có cử chỉ |
| **Horn pulse trên thread** | `HORN_DURATION_S = 1.0` | Không chặn vòng lặp camera |
| **Cleanup GPIO** | `finally:` trong main.py | Đảm bảo relay OFF khi thoát |
| **Active-LOW handling** | `RELAY_ACTIVE_LOW = True` | Đúng với module relay phổ biến |

### 9.1 Khuyến nghị an toàn vận hành

- **Không** dùng trên đường công cộng nếu chưa qua kiểm định.
- Có công tắc cơ khí (hardware switch) để **ngắt nguồn relay** trong trường hợp khẩn cấp.
- Giữ chức năng điều khiển truyền thống (vô-lăng, cần số) **độc lập** với hệ thống cử chỉ.
- Log mọi action ra file (mở rộng) để truy vết khi sự cố.

---

## 10. Hiệu năng & tối ưu

### Đo trên Pi 4 (4GB), Pi OS 64-bit

| Bước | Thời gian / frame |
|---|---|
| Capture (picamera2) | ~3 ms |
| MediaPipe Hands | ~25 ms |
| Normalize | <0.1 ms |
| TFLite inference | ~1 ms |
| Vẽ overlay + imshow | ~5 ms |
| **Tổng** | **~35 ms ≈ 28 FPS** |

### Cách tăng FPS thêm

- Chạy với `--no-display` → bỏ phần `imshow`, lên ~33 FPS.
- Giảm độ phân giải camera xuống 320×240 → MediaPipe nhanh ~1.4 lần.
- Dùng `model_complexity=0` cho MediaPipe Hands (sửa `hand_tracker.py`).
- Bật quantization INT8 trong `train.py` (cần representative dataset).

---

## 11. Mở rộng

Một số hướng phát triển tiếp:

1. **Thêm cử chỉ** — chỉ cần bổ sung vào `config.GESTURES`, thu thêm dữ liệu, train lại, thêm handler trong `car_controller.py`.
2. **Dynamic gesture** (vẫy tay, vuốt) — thay MLP bằng LSTM/Transformer trên chuỗi landmark theo thời gian.
3. **2 tay đồng thời** — đổi `MP_MAX_HANDS = 2` và thiết kế feature concat.
4. **Voice fallback** — kết hợp Vosk (offline ASR) để xác nhận lệnh nguy hiểm.
5. **Driver attention monitoring** — thêm MediaPipe FaceMesh để phát hiện buồn ngủ.
6. **Web dashboard** — Flask + WebSocket stream để debug từ điện thoại.
7. **Logging & telemetry** — ghi mọi sự kiện ra SQLite + đồng bộ MQTT.

---

## Bảng tham chiếu nhanh

| Khái niệm | Vị trí trong code |
|---|---|
| Danh sách cử chỉ | [config.py — `GESTURES`](config.py) |
| Mapping GPIO | [config.py — `GPIO_PINS`](config.py) |
| Chuẩn hóa landmark | [hand_tracker.py — `_landmarks_to_features`](hand_tracker.py) |
| Kiến trúc MLP | [train.py — `build_model`](train.py) |
| Logic debounce | [main.py — vòng lặp chính](main.py) |
| Xung còi 1s | [car_controller.py — `horn`](car_controller.py) |
