"""Pipeline real-time: Camera → MediaPipe → MLP TFLite → CarController.

Sử dụng:
    python main.py                 # Trên Pi: camera CSI + GPIO thật
    python main.py --simulate      # Trên PC : webcam + log GPIO
    python main.py --source webcam # ép dùng webcam
    python main.py --no-display    # không mở cửa sổ (chạy headless)
"""
from __future__ import annotations

import argparse
import sys
import time

import cv2

import config
from car_controller import CarController
from gesture_classifier import GestureClassifier
from hand_tracker import HandTracker


def open_camera(source: str):
    if source == "pi":
        try:
            from picamera2 import Picamera2  # type: ignore
        except ImportError:
            print("[!] picamera2 không có, fallback webcam.")
            return open_camera("webcam")
        picam = Picamera2()
        cfg = picam.create_video_configuration(
            main={"size": (config.CAM_WIDTH, config.CAM_HEIGHT), "format": "RGB888"}
        )
        picam.configure(cfg)
        picam.start()

        def read():
            import cv2 as _cv2
            rgb = picam.capture_array()
            return True, _cv2.cvtColor(rgb, _cv2.COLOR_RGB2BGR)

        return picam, read

    cap = cv2.VideoCapture(0)
    cap.set(cv2.CAP_PROP_FRAME_WIDTH, config.CAM_WIDTH)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, config.CAM_HEIGHT)
    return cap, cap.read


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--simulate", action="store_true",
                        help="Mô phỏng GPIO (chạy trên PC).")
    parser.add_argument("--source", choices=["pi", "webcam"], default=None,
                        help="Nguồn camera. Mặc định: pi nếu không --simulate.")
    parser.add_argument("--no-display", action="store_true",
                        help="Không mở cửa sổ hiển thị.")
    args = parser.parse_args()

    source = args.source or ("webcam" if args.simulate else "pi")

    tracker = HandTracker()
    classifier = GestureClassifier()
    car = CarController(simulate=args.simulate)
    cam, read_frame = open_camera(source)

    last_gesture = None
    streak = 0
    last_action_ts = 0.0
    fps_t0 = time.time()
    fps_n = 0
    fps = 0.0

    print("[i] Khởi động xong. Nhấn 'q' để thoát (nếu có cửa sổ) hoặc Ctrl+C.")
    try:
        while True:
            ok, frame = read_frame()
            if not ok:
                continue
            frame = cv2.flip(frame, 1)

            features, results = tracker.process(frame)
            gesture, conf = "none", 0.0
            if features is not None:
                gesture, conf = classifier.predict(features)
                if conf < config.CONFIDENCE_THRESHOLD:
                    gesture = "none"

            # Debounce: chỉ kích hoạt khi cùng cử chỉ xuất hiện CONFIRM_FRAMES lần liên tiếp
            if gesture == last_gesture:
                streak += 1
            else:
                last_gesture = gesture
                streak = 1

            now = time.time()
            triggered = False
            if (gesture != "none"
                    and streak == config.CONFIRM_FRAMES
                    and now - last_action_ts >= config.ACTION_COOLDOWN_S):
                if car.dispatch(gesture):
                    last_action_ts = now
                    triggered = True

            # FPS
            fps_n += 1
            if now - fps_t0 >= 1.0:
                fps = fps_n / (now - fps_t0)
                fps_n = 0
                fps_t0 = now

            if not args.no_display:
                tracker.draw(frame, results)
                color = (0, 255, 0) if triggered else (255, 255, 255)
                cv2.putText(frame, f"{gesture}  {conf*100:.0f}%",
                            (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.8, color, 2)
                cv2.putText(frame, f"FPS: {fps:.1f}",
                            (10, 60), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 200, 255), 2)
                cv2.imshow("Car Gesture Control (q=quit)", frame)
                if cv2.waitKey(1) & 0xFF == ord("q"):
                    break

    except KeyboardInterrupt:
        print("\n[i] Ctrl+C, dừng.")
    finally:
        tracker.close()
        car.cleanup()
        if hasattr(cam, "release"):
            cam.release()
        elif hasattr(cam, "stop"):
            cam.stop()
        cv2.destroyAllWindows()
    return 0


if __name__ == "__main__":
    sys.exit(main())
