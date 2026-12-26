"""openWakeWordによるウェイクワード検出。

プライバシー設計:
- 検出はすべてこのPCの中で行う。
- 検出前の音声は80ミリ秒ずつメモリ上で判定し、すぐに捨てる。
  ファイルへの保存も、外部への送信もしない。
- confirm_words を設定したときは、直近の約2.5秒だけをメモリに置き、モデルが反応したときに限って
  このPCの中で文字にして確かめる。文字は確認だけに使い、表示も保存もしない。
- 確かめるのは、続けて話す声を録ったあと。文字起こしのモデルを、呼ばれてから読み込むため。
  呼びかけでなかったときは、録った声を文字にせずに捨てる。
"""

from __future__ import annotations

import re
import threading
import unicodedata
from collections import deque
from collections.abc import Callable
from pathlib import Path
from typing import Any

from .audio import AudioIO
from .config import WakewordConfig


BUNDLED_DIR = Path(__file__).parent / "wakewords"  # このアプリ用に学習して同梱したモデル

CONFIRM_BLOCKS = 31  # 確かめるときに聞き直す長さ（約2.5秒）
SETTLE_BLOCKS = 4  # 言い終わりまで入るように、反応してから待つ長さ（約0.3秒）


def model_path(name: str) -> str:
    """同梱したモデルの名前（例: hey_tetra）ならファイルの場所を、それ以外はそのまま返す。"""
    bundled = BUNDLED_DIR / f"{name}.onnx"
    if not name.lower().endswith(".onnx") and bundled.is_file():
        return str(bundled)
    return name


def _latin(c: str) -> str:
    """記号付きの英字（ē、á など）を普通の英字にする。かなの濁点は残す。"""
    base = unicodedata.normalize("NFKD", c)[0]
    return base if base.isascii() and base.isalpha() else c


def _plain(text: str) -> str:
    """表記の揺れをそろえる。カタカナはひらがなに、英字は小文字にし、長音・句読点・空白は除く。

    例:「ヘイ、テトラ！」「へい てとら」「ヘイテートラ」は、どれも「へいてとら」になる。
    """
    text = "".join(chr(ord(c) - 0x60) if "ァ" <= c <= "ヶ" else _latin(c) for c in text).lower()
    return re.sub(r"[\sー〜~、。，．,.!！?？・「」『』\-]", "", text)


def _drop_half_downloads(folder: Path) -> None:
    """前回のダウンロードが途中で切れていたら、取り直せるようにする。

    openWakeWordは .tflite があると、対になる .onnx がなくても、ダウンロード済みとみなす。
    """
    for model in folder.glob("*.tflite"):
        if not model.with_suffix(".onnx").exists():
            model.unlink()


class WakewordError(Exception):
    """ウェイクワード検出を準備できないときの例外。"""


class WakewordDetector:
    def __init__(
        self, config: WakewordConfig, transcribe: Callable[[Any, str], str] | None = None
    ) -> None:
        """transcribeは、音声とヒントを受け取って文字を返す関数。confirm_words の確認に使う。"""
        self.config = config
        self._transcribe = transcribe if config.confirm_words else None
        self._model: Any = None
        self._call: deque[Any] | None = None  # 反応した直前の音。confirm() で確かめたら捨てる

    def load(self) -> None:
        """モデルを読み込む。初回だけモデルファイルをダウンロードする。"""
        if self._model is not None:
            return
        name = model_path(self.config.model)
        is_file = name.lower().endswith(".onnx")
        if is_file and not Path(name).is_file():
            raise WakewordError(f"ウェイクワードのモデルが見つかりません: {name}")
        try:
            import openwakeword
            from openwakeword.model import Model
            from openwakeword.utils import download_models

            # 自作モデルでも共通の特徴抽出モデルが要るので、既製モデルを1つ指定して取得する。
            # 取得済みのファイルは再ダウンロードされない。
            _drop_half_downloads(Path(openwakeword.__file__).parent / "resources" / "models")
            download_models(model_names=["hey_jarvis" if is_file else name])
            # tfliteはWindowsで使えないため、onnxを明示する
            self._model = Model(wakeword_models=[name], inference_framework="onnx")
        except Exception as e:  # ライブラリ内の例外の種類が定まっていないため広く受ける
            raise WakewordError(
                f"ウェイクワードを準備できません: {e}\n"
                "初回はインターネット接続が必要です。--no-wake ならウェイクワードなしで使えます。"
            ) from e

    def wait(self, audio: AudioIO, stop: threading.Event) -> bool:
        """ウェイクワードらしい音が聞こえるまで待つ。反応したらTrue、停止指示ならFalse。

        本当に呼びかけだったかは、あとで confirm() で確かめる。
        """
        self.load()
        self._reset()
        self._call = None
        blocks = audio.microphone_blocks(stop)
        recent: deque[Any] = deque(maxlen=CONFIRM_BLOCKS)
        settle = 0  # 言い終わりまでの残りブロック数。0なら反応を待っている
        try:
            for block in blocks:
                scores = self._model.predict(block)
                heard = max(scores.values(), default=0.0) >= self.config.threshold
                if self._transcribe is None:
                    if heard:
                        return True
                    continue
                recent.append(block.copy())
                if settle:
                    settle -= 1
                    if settle == 0:
                        self._call = recent
                        return True
                elif heard:
                    settle = SETTLE_BLOCKS
        finally:
            blocks.close()  # マイクをすぐに解放する
        return False

    def confirm(self) -> bool:
        """反応した音が、本当に呼びかけだったかを確かめる。confirm_words が空なら、いつもTrue。"""
        recent, self._call = self._call, None
        return recent is None or self._is_called(recent)

    def _is_called(self, recent: deque[Any]) -> bool:
        """直前の音声を文字にして、呼びかけの言葉が含まれるかを見る。"""
        import numpy as np

        samples = np.concatenate(recent).astype(np.float32) / 32768.0
        peak = float(np.abs(samples).max())
        if peak > 0:
            samples = samples / peak * 0.5  # 小さい声でも聞き取れるように音量をそろえる
        text = self._transcribe(samples, self.config.confirm_hint)
        return any(_plain(word) in _plain(text) for word in self.config.confirm_words)

    def _reset(self) -> None:
        """前回の音声の影響で続けて誤検出しないよう、内部状態を消す。"""
        self._model.reset()
        reset_features = getattr(getattr(self._model, "preprocessor", None), "reset", None)
        if callable(reset_features):
            reset_features()
