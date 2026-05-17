"""Thu thập dữ liệu cử chỉ → ghi vào CSV.

Sử dụng:
    python collect_data.py --label left_on
    python collect_data.py --label none --source pi
Phím nóng trong cửa sổ:
    s  : bật/tắt chế độ ghi (mặc định AUTO – ghi mọi frame có tay)
    q  : thoát
    c  : xóa N mẫu cuối cùng của nhãn này trong phiên hiện tại
"""
from __future__ import annotations

import argparse
import csv
import sys
import time
from pathlib import Path

import cv2

import config
from hand_tracker import FEATURE_DIM, HandTracker


def open_camera(source: str):
    """Trả về (cap_object, read_fn). read_fn() -> (ok, bgr_frame)."""
    if source == "pi":
        try:
            from picamera2 import Picamera2  # type: ignore
        except ImportError:
            print("[!] picamera2 chưa cài. Fallback sang webcam (cv2.VideoCapture(0)).")
            return open_camera("webcam")

        picam = Picamera2()
        cfg = picam.create_video_configuration(
            main={"size": (config.CAM_WIDTH, config.CAM_HEIGHT), "format": "RGB888"}
        )
        picam.configure(cfg)
        picam.start()

        def read():
            rgb = picam.capture_array()
            bgr = cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR)
            return True, bgr

        return picam, read

    # webcam / USB
    cap = cv2.VideoCapture(0)
    cap.set(cv2.CAP_PROP_FRAME_WIDTH, config.CAM_WIDTH)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, config.CAM_HEIGHT)

    def read():
        return cap.read()

    return cap, read


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--label", required=True, choices=config.GESTURES,
                        help="Tên cử chỉ đang thu")
    parser.add_argument("--source", default="webcam", choices=["webcam", "pi"],
                        help="webcam (mặc định) hoặc pi (Camera CSI qua picamera2)")
    parser.add_argument("--max", type=int, default=600,
                        help="Số mẫu tối đa thu trong phiên này")
    args = parser.parse_args()

    label = args.label
    csv_path: Path = config.CSV_PATH
    is_new = not csv_path.exists()

    tracker = HandTracker()
    cam, read_frame = open_camera(args.source)

    f = csv_path.open("a", newline="")
    writer = csv.writer(f)
    if is_new:
        header = ["label"] + [f"f{i}" for i in range(FEATURE_DIM)]
        writer.writerow(header)

    recording = True  # auto-record khi phát hiện tay
    count = 0
    print(f"[i] Thu nhãn '{label}' → {csv_path}. Phím: s=toggle, q=quit, c=clear last 30")

    try:
        while count < args.max:
            ok, frame = read_frame()
            if not ok:
                continue
            frame = cv2.flip(frame, 1)  # gương để dễ làm cử chỉ

            features, results = tracker.process(frame)
            tracker.draw(frame, results)

            status = "REC" if recording else "PAUSE"
            color = (0, 0, 255) if recording else (0, 255, 255)
            cv2.putText(frame, f"{status}  label={label}  n={count}",
                        (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.7, color, 2)

            wrote = False
            if recording and features is not None:
                writer.writerow([label] + features.tolist())
                count += 1
                wrote = True

            # Với nhãn 'none' cho phép ghi cả frame không có tay
            if recording and features is None and label == "none":
                import numpy as np
                writer.writerow([label] + [0.0] * FEATURE_DIM)
                count += 1
                wrote = True

            if wrote and count % 30 == 0:
                f.flush()

            cv2.imshow("Collect gesture (q=quit)", frame)
            key = cv2.waitKey(1) & 0xFF
            if key == ord("q"):
                break
            elif key == ord("s"):
                recording = not recording
            elif key == ord("c"):
                # đóng & cắt 30 dòng cuối
                f.close()
                _trim_last_lines(csv_path, 30)
                f = csv_path.open("a", newline="")
                writer = csv.writer(f)
                count = max(0, count - 30)
                print("[i] Đã xóa 30 mẫu cuối.")

    finally:
        f.close()
        tracker.close()
        if hasattr(cam, "release"):
            cam.release()
        elif hasattr(cam, "stop"):
            cam.stop()
        cv2.destroyAllWindows()
        print(f"[✓] Đã ghi {count} mẫu cho nhãn '{label}'.")

    return 0


def _trim_last_lines(path: Path, n: int) -> None:
    lines = path.read_text().splitlines()
    if len(lines) <= n:
        return
    path.write_text("\n".join(lines[:-n]) + "\n")


if __name__ == "__main__":
    sys.exit(main())
