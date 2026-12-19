"""タスクトレイ常駐。pystrayが使えない環境では TrayUnavailable を投げる。"""

from __future__ import annotations

import threading
from collections.abc import Callable
from typing import Any


class TrayUnavailable(Exception):
    """タスクトレイを使えないときの例外。"""


class Worker:
    """アシスタントのループを別スレッドで開始・停止する。"""

    def __init__(
        self,
        target: Callable[[threading.Event], None],
        on_error: Callable[[Exception], None],
        on_finish: Callable[[], None] = lambda: None,
    ) -> None:
        self._target = target
        self._on_error = on_error
        self._on_finish = on_finish
        self._thread: threading.Thread | None = None
        self._stop = threading.Event()

    @property
    def running(self) -> bool:
        return self._thread is not None and self._thread.is_alive() and not self._stop.is_set()

    def start(self) -> None:
        if self.running:
            return
        previous = self._thread
        stop = self._stop = threading.Event()

        def run() -> None:
            # 停止直後に開始した場合、前の処理（回答の生成など）が終わるのを待つ。
            # 同じマイクやモデルを2つのスレッドで同時に使わないため。
            if previous is not None:
                previous.join()
            try:
                if not stop.is_set():
                    self._target(stop)
            except Exception as e:
                self._on_error(e)
            finally:
                stop.set()
                self._on_finish()

        self._thread = threading.Thread(target=run, name="assistant", daemon=True)
        self._thread.start()

    def stop(self) -> None:
        self._stop.set()


def _create_image(active: bool) -> Any:
    """アイコンを描く。待機中は麦色、停止中は灰色。"""
    from PIL import Image, ImageDraw

    image = Image.new("RGBA", (64, 64), (0, 0, 0, 0))
    draw = ImageDraw.Draw(image)
    draw.ellipse((2, 2, 62, 62), fill=(214, 158, 46) if active else (130, 130, 130))
    # マイクの形
    draw.rounded_rectangle((25, 12, 39, 36), radius=7, fill="white")
    draw.arc((18, 20, 46, 44), start=0, end=180, fill="white", width=4)
    draw.line((32, 44, 32, 52), fill="white", width=4)
    return image


def run_tray(name: str, target: Callable[[threading.Event], None]) -> None:
    """トレイに常駐する。「終了」が選ばれるまで戻らない。"""
    try:
        import pystray

        quit_event = threading.Event()

        def refresh() -> None:
            if quit_event.is_set():
                return  # 終了処理中のアイコンには触らない
            icon.icon = _create_image(worker.running)
            icon.title = f"{name}（{'待機中' if worker.running else '停止中'}）"
            icon.update_menu()

        def on_error(error: Exception) -> None:
            print(f"[エラー] {error}")
            try:
                icon.notify(str(error)[:200], name)
            except Exception:
                pass  # 通知に対応しない環境でも、画面には表示済み

        def on_start() -> None:
            worker.start()
            refresh()

        def on_stop() -> None:
            worker.stop()
            refresh()

        # pystrayは引数の数を調べて呼び方を変えるため、普通の関数として渡す
        def on_quit() -> None:
            quit_event.set()

        worker = Worker(target, on_error, refresh)
        icon = pystray.Icon(
            "voice-assistant",
            _create_image(False),
            name,
            menu=pystray.Menu(
                pystray.MenuItem("開始", on_start, enabled=lambda _: not worker.running),
                pystray.MenuItem("停止", on_stop, enabled=lambda _: worker.running),
                pystray.MenuItem("終了", on_quit),
            ),
        )
        # run() だとCtrl+Cが効かなくなるため、別スレッドで動かして終了の合図を待つ
        icon.run_detached()
    except Exception as e:  # 画面のないLinuxではimportの時点で失敗する
        raise TrayUnavailable(str(e) or type(e).__name__) from e

    try:
        on_start()
        print("タスクトレイに常駐しました。アイコンの右クリックで停止・終了できます。")
        while not quit_event.wait(0.5):  # 短く区切り、Ctrl+Cを受け付ける
            pass
    finally:
        quit_event.set()
        worker.stop()
        icon.stop()
