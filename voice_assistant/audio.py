"""マイク録音と音声再生。

sounddevice / soundfile / numpy は使うときに初めてimportする。
録音データはメモリ上だけで扱い、ファイルには保存しない。
"""

from __future__ import annotations

import io
import threading
import time
from collections.abc import Iterator
from pathlib import Path
from typing import Any

from .config import AudioConfig

SAMPLE_RATE = 16000  # openWakeWord と Whisper が前提とするサンプリング周波数
BLOCK_SIZE = 1280  # 80ミリ秒分。openWakeWord の推奨単位
MAX_STALE_BLOCKS = 125  # 開いた直後に捨てる古い音の上限（10秒分）


class AudioError(Exception):
    """マイクやスピーカーを使えないときの例外。"""


def _import_sounddevice() -> Any:
    try:
        import sounddevice
    except (ImportError, OSError) as e:  # OSErrorはPortAudioが無い環境
        raise AudioError(f"音声機能を読み込めません。「uv sync」を実行してください（{e}）") from e
    return sounddevice


def list_devices() -> str:
    """デバイス一覧を文字列で返す。"""
    sd = _import_sounddevice()
    try:
        return str(sd.query_devices())
    except sd.PortAudioError as e:
        raise AudioError(f"デバイス一覧を取得できません: {e}") from e


class SilenceDetector:
    """音量の列を見て、録音を終えるタイミングを決める。

    update() は、続けるなら None、話し終わったら "done"、
    話し始めないまま時間切れなら "timeout" を返す。
    """

    def __init__(self, config: AudioConfig, block_seconds: float) -> None:
        self._config = config
        self._block = block_seconds
        self._elapsed = 0.0
        self._silence = 0.0
        self._voiced = 0.0

    def update(self, level: float) -> str | None:
        self._elapsed += self._block
        if level >= self._config.silence_threshold:
            self._voiced += self._block
            self._silence = 0.0
        else:
            self._silence += self._block
            # クリック音などの一瞬の音は、話し始めとみなさない
            if self._voiced < 0.2 and self._silence >= 0.5:
                self._voiced = 0.0

        started = self._voiced >= 0.2
        if started and self._silence >= self._config.silence_seconds:
            return "done"
        if not started and self._elapsed >= self._config.start_timeout_seconds:
            return "timeout"
        if self._elapsed >= self._config.max_seconds:
            return "done" if started else "timeout"
        return None


class AudioIO:
    def __init__(self, config: AudioConfig) -> None:
        self.config = config

    @staticmethod
    def _device(value: int | str) -> int | str | None:
        return None if value == "" else value

    def microphone_blocks(self, stop: threading.Event) -> Iterator[Any]:
        """マイクの音声を80ミリ秒ごと（int16の1次元配列）に返す。stopで終了する。"""
        sd = _import_sounddevice()
        try:
            with sd.InputStream(
                samplerate=SAMPLE_RATE,
                channels=1,
                dtype="int16",
                blocksize=BLOCK_SIZE,
                device=self._device(self.config.input_device),
            ) as stream:
                self._skip_stale(stream)
                while not stop.is_set():
                    data, _overflowed = stream.read(BLOCK_SIZE)
                    yield data[:, 0]
        except (sd.PortAudioError, ValueError) as e:  # ValueErrorはデバイス名の誤り
            raise AudioError(
                f"マイクを使えません: {e}\n"
                "Windowsのマイク許可と、--list-devices で表示されるデバイスの設定を確認してください。"
            ) from e

    @staticmethod
    def _skip_stale(stream: Any) -> None:
        """開く前の古い音を捨てる。

        WSLでは、マイクを開き直すと数秒分の古い音がまとめて届くことがある。そのまま使うと、
        録音がすぐ時間切れになったり、自分の読み上げを拾ったりする。
        今の音なら1ブロック（80ミリ秒）ぶん待たされるので、待たずに届く間は古い音とみなす。
        """
        for _ in range(MAX_STALE_BLOCKS):
            start = time.monotonic()
            stream.read(BLOCK_SIZE)
            if time.monotonic() - start >= BLOCK_SIZE / SAMPLE_RATE / 2:
                return

    def record(self, stop: threading.Event) -> Any | None:
        """話し終わるまで録音し、float32（-1〜1）の配列を返す。声がなければNone。"""
        import numpy as np

        detector = SilenceDetector(self.config, BLOCK_SIZE / SAMPLE_RATE)
        blocks = []
        source = self.microphone_blocks(stop)
        try:
            for block in source:
                samples = block.astype(np.float32) / 32768.0
                blocks.append(samples)
                state = detector.update(float(np.sqrt(np.mean(samples**2))))
                if state == "done":
                    return np.concatenate(blocks)
                if state == "timeout":
                    return None
        finally:
            source.close()  # マイクをすぐに解放する
        return None  # 停止が指示された

    def play(self, samples: Any, sample_rate: int, stop: threading.Event | None = None) -> None:
        """再生が終わるまで待つ。stopが指示されたら途中で止める。"""
        sd = _import_sounddevice()
        finished = threading.Event()
        stop = stop or threading.Event()
        data = samples.reshape(len(samples), -1)
        position = 0

        def callback(outdata: Any, frames: int, _time: Any, _status: Any) -> None:
            nonlocal position
            chunk = data[position : position + frames]
            outdata[: len(chunk)] = chunk
            outdata[len(chunk) :] = 0
            position += len(chunk)
            if len(chunk) < frames:
                raise sd.CallbackStop

        try:
            with sd.OutputStream(
                samplerate=sample_rate,
                channels=data.shape[1],
                dtype="float32",
                device=self._device(self.config.output_device),
                callback=callback,
                finished_callback=finished.set,
            ):
                while not finished.wait(0.05):
                    if stop.is_set():
                        break
        except (sd.PortAudioError, ValueError) as e:
            raise AudioError(f"スピーカーで再生できません: {e}") from e

    def play_bytes(self, data: bytes, stop: threading.Event | None = None) -> None:
        """WAVやMP3のデータを再生する。"""
        try:
            import soundfile
        except (ImportError, OSError) as e:
            raise AudioError(f"soundfileを読み込めません: {e}") from e
        try:
            samples, sample_rate = soundfile.read(io.BytesIO(data), dtype="float32")
        except RuntimeError as e:  # soundfileのエラーはRuntimeErrorの派生
            raise AudioError(f"音声データを読み取れません: {e}") from e
        self.play(samples, sample_rate, stop)

    def play_wav(self, path: str | Path, stop: threading.Event | None = None) -> None:
        self.play_bytes(Path(path).read_bytes(), stop)

    def beep(self, stop: threading.Event | None = None) -> None:
        """「話してください」の合図を鳴らす。"""
        if not self.config.beep:
            return
        import numpy as np

        rate = 44100
        t = np.arange(int(rate * 0.12)) / rate
        tone = 0.2 * np.sin(2 * np.pi * 880 * t) * np.hanning(len(t))
        self.play(tone.astype(np.float32), rate, stop)
