"""faster-whisperによる文字起こし。処理はすべてこのPCの中で行う。"""

from __future__ import annotations

import importlib.util
import os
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


class SpeechToText:
    def __init__(self, config: SttConfig) -> None:
        self.config = config
        self._model: Any = None
        self._on_gpu = False

    def load(self) -> None:
        """モデルを読み込む。初回だけモデルファイルをダウンロードする。"""
        if self._model is not None:
            return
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
        self.load()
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
