"""openWakeWordによるウェイクワード検出。

プライバシー設計:
- 検出はすべてこのPCの中で行う。
- 検出前の音声は80ミリ秒ずつメモリ上で判定し、すぐに捨てる。
  ファイルへの保存も、外部への送信も、文字起こしもしない。
"""

from __future__ import annotations

import threading
from pathlib import Path
from typing import Any

from .audio import AudioIO
from .config import WakewordConfig


class WakewordError(Exception):
    """ウェイクワード検出を準備できないときの例外。"""


class WakewordDetector:
    def __init__(self, config: WakewordConfig) -> None:
        self.config = config
        self._model: Any = None

    def load(self) -> None:
        """モデルを読み込む。初回だけモデルファイルをダウンロードする。"""
        if self._model is not None:
            return
        name = self.config.model
        is_file = name.lower().endswith(".onnx")
        if is_file and not Path(name).is_file():
            raise WakewordError(f"ウェイクワードのモデルが見つかりません: {name}")
        try:
            from openwakeword.model import Model
            from openwakeword.utils import download_models

            # 自作モデルでも共通の特徴抽出モデルが要るので、既製モデルを1つ指定して取得する。
            # 取得済みのファイルは再ダウンロードされない。
            download_models(model_names=["hey_jarvis" if is_file else name])
            # tfliteはWindowsで使えないため、onnxを明示する
            self._model = Model(wakeword_models=[name], inference_framework="onnx")
        except Exception as e:  # ライブラリ内の例外の種類が定まっていないため広く受ける
            raise WakewordError(
                f"ウェイクワードを準備できません: {e}\n"
                "初回はインターネット接続が必要です。--no-wake ならウェイクワードなしで使えます。"
            ) from e

    def wait(self, audio: AudioIO, stop: threading.Event) -> bool:
        """ウェイクワードが聞こえるまで待つ。検出したらTrue、停止指示ならFalse。"""
        self.load()
        self._reset()
        blocks = audio.microphone_blocks(stop)
        try:
            for block in blocks:
                scores = self._model.predict(block)
                if max(scores.values(), default=0.0) >= self.config.threshold:
                    return True
        finally:
            blocks.close()  # マイクをすぐに解放する
        return False

    def _reset(self) -> None:
        """前回の音声の影響で続けて誤検出しないよう、内部状態を消す。"""
        self._model.reset()
        reset_features = getattr(getattr(self._model, "preprocessor", None), "reset", None)
        if callable(reset_features):
            reset_features()
