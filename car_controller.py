"""Lớp điều khiển GPIO cho relay (đèn, còi, gạt nước). Có chế độ simulate cho PC."""
from __future__ import annotations

import threading
import time
from typing import Dict

import config


class CarController:
    def __init__(self, simulate: bool = False) -> None:
        self.simulate = simulate
        self._lock = threading.Lock()
        self._state: Dict[str, bool] = {k: False for k in config.GPIO_PINS}

        if simulate:
            self.GPIO = None
            print("[SIM] CarController khởi tạo ở chế độ simulate.")
            return

        try:
            import RPi.GPIO as GPIO  # type: ignore
        except ImportError as e:
            raise RuntimeError(
                "Không import được RPi.GPIO. Dùng --simulate khi chạy trên PC."
            ) from e

        self.GPIO = GPIO
        GPIO.setwarnings(False)
        GPIO.setmode(GPIO.BCM)
        for pin in config.GPIO_PINS.values():
            GPIO.setup(pin, GPIO.OUT)
            GPIO.output(pin, self._off_level())
        print(f"[GPIO] Đã setup {len(config.GPIO_PINS)} chân: {config.GPIO_PINS}")

    # ------------------------------------------------------------------
    def _off_level(self):
        if self.simulate:
            return 0
        return self.GPIO.HIGH if config.RELAY_ACTIVE_LOW else self.GPIO.LOW

    def _on_level(self):
        if self.simulate:
            return 1
        return self.GPIO.LOW if config.RELAY_ACTIVE_LOW else self.GPIO.HIGH

    def _set(self, name: str, on: bool) -> None:
        with self._lock:
            if self._state[name] == on:
                return
            self._state[name] = on
            pin = config.GPIO_PINS[name]
            level = self._on_level() if on else self._off_level()
            verb = "ON " if on else "OFF"
            if self.simulate:
                print(f"[SIM] {verb} {name:<12} (pin {pin})")
            else:
                self.GPIO.output(pin, level)
                print(f"[GPIO] {verb} {name:<12} (pin {pin})")

    # ------------------------------------------------------------------
    # API tương ứng với từng cử chỉ
    def left_on(self):    self._set("left_light", True)
    def left_off(self):   self._set("left_light", False)
    def right_on(self):   self._set("right_light", True)
    def right_off(self):  self._set("right_light", False)
    def wiper_on(self):   self._set("wiper", True)
    def wiper_off(self):  self._set("wiper", False)

    def horn(self) -> None:
        """Bật còi 1 giây trong thread riêng để không chặn vòng lặp camera."""
        def _pulse():
            self._set("horn", True)
            time.sleep(config.HORN_DURATION_S)
            self._set("horn", False)
        threading.Thread(target=_pulse, daemon=True).start()

    # ------------------------------------------------------------------
    def dispatch(self, gesture: str) -> bool:
        """Gọi hành động theo tên cử chỉ. Trả về True nếu có hành động được thực thi."""
        handler = {
            "left_on":   self.left_on,
            "left_off":  self.left_off,
            "right_on":  self.right_on,
            "right_off": self.right_off,
            "horn":      self.horn,
            "wiper_on":  self.wiper_on,
            "wiper_off": self.wiper_off,
        }.get(gesture)
        if handler is None:
            return False
        handler()
        return True

    # ------------------------------------------------------------------
    def cleanup(self) -> None:
        if self.simulate or self.GPIO is None:
            return
        for pin in config.GPIO_PINS.values():
            self.GPIO.output(pin, self._off_level())
        self.GPIO.cleanup()
        print("[GPIO] cleanup xong.")
