"""音声合成。edge-tts（クラウド）と VOICEVOX（ローカル）を切り替えられる。"""

from __future__ import annotations

import asyncio
import re
import threading

import requests

from .audio import AudioIO
from .config import TtsConfig


# たまに接続だけ失敗する。画面を出さずに常駐していると黙ったままになるので、早めにあきらめてやり直す
EDGE_ATTEMPTS = 6
EDGE_CONNECT_SECONDS = 1  # edge-ttsは整数しか受け付けない


class TtsError(Exception):
    """音声合成に失敗したときの例外。"""


def to_speech_text(text: str) -> str:
    """読み上げに向かない記号やURLを取り除く。"""
    text = re.sub(r"```.*?```", " ", text, flags=re.DOTALL)
    text = re.sub(r"\[([^\]]+)\]\([^)]+\)", r"\1", text)  # [文字](リンク) → 文字
    text = re.sub(r"https?://[!-~]+", " ", text)
    text = re.sub(r"^\s*(?:[-*+]|#+)\s+", "", text, flags=re.MULTILINE)
    text = re.sub(r"[*`_#|]+", " ", text)
    return re.sub(r"[ \t]+", " ", text).strip()


def synthesize_edge(text: str, config: TtsConfig) -> bytes:
    """edge-ttsで合成する（MP3）。文章はMicrosoftのサーバーに送られる。"""
    try:
        import edge_tts
    except ImportError as e:
        raise TtsError("edge-ttsがありません。「uv sync」を実行してください") from e

    async def collect() -> bytes:
        communicate = edge_tts.Communicate(
            text, config.edge_voice, rate=config.edge_rate, connect_timeout=EDGE_CONNECT_SECONDS
        )
        audio = bytearray()
        async for chunk in communicate.stream():
            if chunk["type"] == "audio":
                audio += chunk["data"]
        return bytes(audio)

    async def collect_with_timeout() -> bytes:
        return await asyncio.wait_for(collect(), config.timeout_seconds)

    reason = "音声が返りませんでした"
    for _ in range(EDGE_ATTEMPTS):
        try:
            audio = asyncio.run(collect_with_timeout())
        except Exception as e:  # 通信エラーの種類が多いため広く受ける
            reason = str(e) or type(e).__name__
            continue
        if audio:
            return audio
    raise TtsError(f"edge-ttsで合成できません: {reason}")


def synthesize_voicevox(text: str, config: TtsConfig) -> bytes:
    """VOICEVOXで合成する（WAV）。処理はこのPCの中で行われる。"""
    base = config.voicevox_url.rstrip("/")
    speaker = {"speaker": config.voicevox_speaker}
    timeout = (3, config.timeout_seconds)
    try:
        query = requests.post(f"{base}/audio_query", params={"text": text, **speaker}, timeout=timeout)
        query.raise_for_status()
        settings = query.json()
        settings["speedScale"] = config.voicevox_speed
        wav = requests.post(f"{base}/synthesis", params=speaker, json=settings, timeout=timeout)
        wav.raise_for_status()
        return wav.content
    except requests.ConnectionError as e:
        raise TtsError("VOICEVOXに接続できません（VOICEVOXを起動してください）") from e
    except (requests.RequestException, ValueError, TypeError) as e:
        raise TtsError(f"VOICEVOXで合成できません: {e}") from e


_ENGINES = {"edge-tts": synthesize_edge, "voicevox": synthesize_voicevox}


class Speaker:
    def __init__(self, config: TtsConfig, audio: AudioIO) -> None:
        self.config = config
        self.audio = audio

    def _engine_order(self) -> list[str]:
        """試すエンジンの順番。

        VOICEVOXを選んだ人の文章を、断りなくクラウドへ送らない。
        edge-ttsへの切り替えは allow_cloud_fallback = true のときだけ行う。
        """
        if self.config.engine == "edge-tts":
            return ["edge-tts", "voicevox"]
        return ["voicevox"] + (["edge-tts"] if self.config.allow_cloud_fallback else [])

    def speak(self, text: str, stop: threading.Event | None = None) -> bool:
        """読み上げる。失敗したらFalseを返す（回答は呼び出し元が画面に表示済み）。"""
        speech = to_speech_text(text)
        if not speech:
            return False
        errors = []
        for name in self._engine_order():
            if stop is not None and stop.is_set():
                return False
            try:
                audio = _ENGINES[name](speech, self.config)
            except TtsError as e:
                errors.append(str(e))
                continue
            self.audio.play_bytes(audio, stop)
            return True
        print("[情報] 読み上げできないため、文字だけで表示します: " + " / ".join(errors))
        return False
