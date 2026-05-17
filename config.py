"""Cấu hình tập trung cho hệ thống điều khiển xe bằng cử chỉ."""
from pathlib import Path

# ---------- Đường dẫn ----------
ROOT = Path(__file__).resolve().parent
DATA_DIR = ROOT / "data"
MODEL_DIR = ROOT / "model"
CSV_PATH = DATA_DIR / "landmarks.csv"
TFLITE_PATH = MODEL_DIR / "gesture_model.tflite"
LABELS_PATH = MODEL_DIR / "labels.txt"

DATA_DIR.mkdir(exist_ok=True)
MODEL_DIR.mkdir(exist_ok=True)

# ---------- Tập nhãn ----------
GESTURES = [
    "none",        # nền – không hành động
    "left_on",
    "left_off",
    "right_on",
    "right_off",
    "horn",
    "wiper_on",
    "wiper_off",
]

# ---------- Camera ----------
CAM_WIDTH = 640
CAM_HEIGHT = 480
CAM_FPS = 30

# ---------- GPIO (BCM) ----------
# Sửa theo sơ đồ đấu nối thực tế của bạn
GPIO_PINS = {
    "left_light":  17,
    "right_light": 27,
    "horn":        22,
    "wiper":       23,
}
# True nếu module relay kích hoạt mức LOW (thường gặp với module 4-relay China)
RELAY_ACTIVE_LOW = True

# ---------- Logic điều khiển ----------
HORN_DURATION_S = 1.0        # bật còi 1 giây
# Số khung hình liên tiếp cùng cử chỉ trước khi kích hoạt (chống nhiễu)
CONFIRM_FRAMES = 6
# Khoảng cooldown sau mỗi lần kích hoạt (giây) — tránh lặp
ACTION_COOLDOWN_S = 1.0
# Ngưỡng xác suất tối thiểu để chấp nhận dự đoán
CONFIDENCE_THRESHOLD = 0.80

# ---------- MediaPipe ----------
MP_MAX_HANDS = 1
MP_DETECTION_CONF = 0.6
MP_TRACKING_CONF = 0.5

# ---------- Train ----------
TRAIN_EPOCHS = 80
TRAIN_BATCH = 32
TRAIN_VAL_SPLIT = 0.15
TRAIN_TEST_SPLIT = 0.15
RANDOM_SEED = 42
