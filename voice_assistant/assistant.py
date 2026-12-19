"""アシスタント本体。各部品をつないで会話のループを回す。"""

from __future__ import annotations

import threading
from datetime import datetime
from typing import Any

from .audio import AudioError, AudioIO
from .config import Config
from .ollama_client import OllamaClient, OllamaError
from .stt import SpeechToText
from .tools import WEEKDAYS, ToolBox
from .tts import Speaker
from .wakeword import WakewordDetector

EXIT_WORDS = {"exit", "quit", "q", "終了"}


class Assistant:
    """部品は引数で差し替えられる（テスト用）。省略すると設定から作る。"""

    def __init__(
        self,
        config: Config,
        *,
        llm: Any = None,
        toolbox: Any = None,
        audio: Any = None,
        stt: Any = None,
        speaker: Any = None,
        wakeword: Any = None,
    ) -> None:
        self.config = config
        self.llm = llm or OllamaClient(config.ollama)
        self.toolbox = toolbox or ToolBox(config.tools)
        self.audio = audio or AudioIO(config.audio)
        self.stt = stt or SpeechToText(config.stt)
        self.speaker = speaker or Speaker(config.tts, self.audio)
        self.wakeword = wakeword or WakewordDetector(config.wakeword)
        self.history: list[dict[str, str]] = []  # userとassistantの発言が交互に並ぶ

    # ------------------------------------------------------------ 会話

    def ask(self, text: str) -> str:
        """質問に答え、会話履歴に残す。失敗した質問は履歴に残さない。"""
        question = {"role": "user", "content": text}
        answer = self.llm.chat(
            [self._system_message(), *self.history, question], self.toolbox, self._show_tool
        )
        self.history += [question, {"role": "assistant", "content": answer}]
        keep = max(self.config.assistant.history_turns, 0) * 2
        self.history = self.history[-keep:] if keep else []
        return answer

    def _system_message(self) -> dict[str, str]:
        now = datetime.now()
        today = f"{now.year}年{now.month}月{now.day}日({WEEKDAYS[now.weekday()]})"
        return {
            "role": "system",
            "content": f"{self.config.assistant.system_prompt}\n\n今日は{today}です。",
        }

    @staticmethod
    def _show_tool(name: str, arguments: dict[str, Any]) -> None:
        detail = "、".join(str(v) for v in arguments.values())
        print(f"  （調べています: {name}{' / ' + detail if detail else ''}）")

    def _ask_and_show(self, text: str) -> str | None:
        """回答を画面に出す。Ollamaのエラーは表示だけして会話を続ける。"""
        try:
            answer = self.ask(text)
        except OllamaError as e:
            print(f"[エラー] {e}")
            return None
        print(f"{self.config.assistant.name}> {answer}")
        return answer

    def _check_llm(self) -> None:
        problem = self.llm.check()
        if problem:
            print(f"[警告] {problem}")

    # ------------------------------------------------------------ テキスト対話

    def run_text(self, once: bool = False) -> None:
        self._check_llm()
        print("文字で話しかけてください。「終了」で終わります。")
        while True:
            try:
                text = input("あなた> ").strip()
            except EOFError:
                return
            if text.lower() in EXIT_WORDS:
                return
            if not text:
                continue
            self._ask_and_show(text)
            if once:
                return

    # ------------------------------------------------------------ 音声対話

    def run_voice(self, stop: threading.Event, use_wakeword: bool = True, once: bool = False) -> None:
        """stopが指示されるまで、呼びかけ→録音→回答を繰り返す。"""
        self._check_llm()
        print("音声モデルを準備しています（初回はダウンロードに数分かかることがあります）...")
        self.stt.load()
        if use_wakeword:
            self.wakeword.load()

        while not stop.is_set():
            if not self._wait_for_call(stop, use_wakeword):
                return
            self._handle_one_turn(stop)
            if once:
                return

    def _wait_for_call(self, stop: threading.Event, use_wakeword: bool) -> bool:
        if use_wakeword:
            print(f"\n待機中: ウェイクワード（{self.config.wakeword.model}）で呼びかけてください")
            return self.wakeword.wait(self.audio, stop)
        try:
            text = input("\nEnterキーで録音を始めます（「終了」で終わります）: ")
        except EOFError:
            return False
        return text.strip().lower() not in EXIT_WORDS

    def _handle_one_turn(self, stop: threading.Event) -> None:
        try:
            self.audio.beep(stop)
        except AudioError as e:
            print(f"[警告] {e}")  # 合図が鳴らなくても録音はできる
        print("聞いています...")
        samples = self.audio.record(stop)
        if stop.is_set():
            return
        if samples is None:
            print("声が聞こえませんでした。")
            return

        text = self.stt.transcribe(samples)
        if not text:
            print("聞き取れませんでした。")
            return
        print(f"あなた> {text}")
        if stop.is_set():
            return

        answer = self._ask_and_show(text)
        if stop.is_set():
            return
        try:
            self.speaker.speak(answer or "すみません、今は答えられません。画面を確認してください。", stop)
        except AudioError as e:
            print(f"[警告] {e}")  # 回答は画面に出ているので続ける
