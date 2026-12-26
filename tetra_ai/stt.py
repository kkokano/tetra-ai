"""faster-whisperによる文字起こし。処理はすべてこのPCの中で行う。

待っている間はGPUを空けておき、呼ばれたときにモデルを載せて、しばらく使わなければ降ろす。
"""

from __future__ import annotations

import ctypes
import importlib.util
import os
import threading
from ctypes.util import find_library
from pathlib import Path
from typing import Any

from .config import SttConfig

# Windowsで faster-whisper をGPUで動かすのに必要なDLL（CUDA 12 / cuDNN 9）
_CUDA_DLLS = ("cublas64_12.dll", "cudnn_ops64_9.dll")


class SttError(Exception):
    """文字起こしに失敗したときの例外。"""


def _add_nvidia_dlls_to_path() -> None:
    """「uv sync --extra cuda」で入れたDLLを見つけられるようにする。"""
    spec = importlib.util.find_spec("nvidia")
    for root in (spec.submodule_search_locations or []) if spec else []:
        for folder in Path(root).glob("*/bin"):
            if str(folder) not in os.environ["PATH"]:
                os.environ["PATH"] = f"{folder}{os.pathsep}{os.environ['PATH']}"


def _missing_cuda_dlls() -> list[str]:
    """足りないDLLを返す。

    DLLが無いままGPUで動かすと、例外ではなくアプリごと落ちることがあるため先に調べる。
    """
    if os.name != "nt":
        return []
    _add_nvidia_dlls_to_path()
    return [name for name in _CUDA_DLLS if find_library(name) is None]


def _return_memory() -> None:
    """使い終わったメモリをOSに返す。Linuxでは、解放しても1GB以上がアプリに残ることがある。"""
    if os.name == "posix":
        trim = getattr(ctypes.CDLL(None), "malloc_trim", None)
        if trim:
            trim(0)


class SpeechToText:
    def __init__(self, config: SttConfig) -> None:
        self.config = config
        self._model: Any = None
        self._on_gpu = False
        self._lock = threading.RLock()  # 読み込み、文字起こし、降ろすことを、同時に行わない
        self._timer: threading.Timer | None = None

    def prepare(self) -> None:
        """モデルのファイルだけを用意し、GPUにはまだ載せない。初回だけダウンロードする。"""
        try:
            import ctranslate2
            from faster_whisper.utils import download_model

            gpu = self.config.device == "cuda" and not _missing_cuda_dlls() and ctranslate2.get_cuda_device_count()
            name = self.config.model if gpu else self.config.cpu_model
            if not os.path.isdir(name):
                download_model(name)
        except Exception as e:
            raise SttError(
                f"文字起こしのモデルを用意できません: {e}\n"
                "初回はインターネット接続が必要です。"
            ) from e

    def load(self) -> None:
        """モデルを読み込む。使うたびに、降ろすまでの時間を数え直す。"""
        with self._lock:
            self._restart_timer()
            if self._model is None:
                self._load()

    def load_later(self) -> None:
        """話を聞いている間に、裏で読み込む。失敗したら、文字にするときにもう一度試して知らせる。"""

        def run() -> None:
            try:
                self.load()
            except SttError:
                pass

        threading.Thread(target=run, daemon=True).start()

    def release(self) -> None:
        """モデルを降ろして、GPUのメモリを空ける。次に使うときは読み込み直す。"""
        with self._lock:
            if self._timer:
                self._timer.cancel()
                self._timer = None
            if self._model is not None:
                self._model.model.unload_model()
                self._model = None
                self._on_gpu = False
                _return_memory()

    def _restart_timer(self) -> None:
        if self._timer:
            self._timer.cancel()
        self._timer = threading.Timer(self.config.release_minutes * 60, self.release)
        self._timer.daemon = True
        self._timer.start()

    def _load(self) -> None:
        if self.config.device == "cuda":
            missing = _missing_cuda_dlls()
            if not missing:
                try:
                    self._load_model("cuda", self.config.model, self.config.compute_type)
                    self._on_gpu = True
                    return
                except Exception as e:
                    reason = str(e)
            else:
                reason = f"{', '.join(missing)} が見つかりません（uv sync --extra cuda で追加できます）"
            print(f"[情報] 文字起こしをGPUで動かせないため、CPUを使います: {reason}")
        self._load_cpu()

    def _load_cpu(self) -> None:
        self._on_gpu = False
        try:
            self._load_model("cpu", self.config.cpu_model, self.config.cpu_compute_type)
        except Exception as e:
            raise SttError(
                f"文字起こしのモデルを読み込めません: {e}\n"
                "初回はインターネット接続が必要です。"
            ) from e

    def _load_model(self, device: str, model: str, compute_type: str) -> None:
        os.environ.setdefault("HF_HUB_DISABLE_SYMLINKS_WARNING", "1")
        from faster_whisper import WhisperModel

        self._model = WhisperModel(model, device=device, compute_type=compute_type)

    def transcribe(self, samples: Any) -> str:
        """16kHz・float32の音声を文字にする。聞き取れなければ空文字を返す。"""
        with self._lock:
            self.load()
            return self._transcribe(samples)

    def _transcribe(self, samples: Any) -> str:
        try:
            return self._run(samples)
        except Exception as e:
            if not self._on_gpu:
                raise SttError(f"文字起こしに失敗しました: {e}") from e
            # GPUの不具合は、読み込み時ではなく最初の実行時に出ることがある
            print(f"[情報] GPUでの文字起こしに失敗したため、CPUに切り替えます: {e}")
        self._load_cpu()
        try:
            return self._run(samples)
        except Exception as e:
            raise SttError(f"文字起こしに失敗しました: {e}") from e

    def transcribe_call(self, samples: Any, hint: str) -> str:
        """呼びかけの確認用。短い音声を、呼びかけの書き方をヒントにして手早く文字にする。"""
        with self._lock:
            self.load()
            try:
                segments, _info = self._model.transcribe(
                    samples,
                    language=self.config.language or None,
                    beam_size=1,
                    initial_prompt=hint or None,
                    without_timestamps=True,
                    condition_on_previous_text=False,
                )
                return "".join(segment.text for segment in segments).strip()
            except Exception as e:
                raise SttError(f"呼びかけを確かめられません: {e}") from e

    def _run(self, samples: Any) -> str:
        segments, _info = self._model.transcribe(
            samples,
            language=self.config.language or None,  # 空文字なら自動判定
            beam_size=5,
            vad_filter=True,  # 無音部分での誤認識を減らす
            condition_on_previous_text=False,
        )
        # segmentsは遅延評価なので、ここで実際の処理が走る
        return "".join(segment.text for segment in segments).strip()
