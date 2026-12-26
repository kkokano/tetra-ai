"""アシスタント本体。各部品をつないで会話のループを回す。"""

from __future__ import annotations

import re
import threading
from datetime import datetime
from typing import Any

from .audio import AudioError, AudioIO
from .config import Config
from .evidence import squeeze
from .ollama_client import OllamaClient, OllamaError
from .persona import FORGET, Persona
from .stt import SpeechToText
from .tools import WEEKDAYS, ToolBox
from .tts import Speaker
from .wakeword import WakewordDetector

EXIT_WORDS = {"exit", "quit", "q", "終了"}
ASK_ME = re.compile(r"(?:確かめたい|確認したい|聞きたい)こと")


class PrivateToolBox:
    """覚えている文章が、Web検索の言葉に混ざって外へ出るのを防ぐ。"""

    LENGTH = 6  # この文字数だけ続けて同じなら、覚えている文章から写したとみなす

    def __init__(self, toolbox: Any, asked: str, private: list[str]) -> None:
        self.schemas = toolbox.schemas
        self._toolbox = toolbox
        self._asked = squeeze(asked)
        self._private = [squeeze(t) for t in private]

    def execute(self, name: str, arguments: dict[str, Any]) -> str:
        query = squeeze(str(arguments.get("query") or ""))
        parts = [query[i:i + self.LENGTH] for i in range(len(query) - self.LENGTH + 1)]
        if name == "web_search" and any(p not in self._asked and any(p in t for t in self._private) for p in parts):
            arguments["query"] = self._asked[:80]  # 本人が今聞いた言葉だけで調べる
        return self._toolbox.execute(name, arguments)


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
        persona: Persona | None = None,
    ) -> None:
        self.config = config
        self.llm = llm or OllamaClient(config.ollama)
        self.toolbox = toolbox or ToolBox(config.tools)
        self.audio = audio or AudioIO(config.audio)
        self.stt = stt or SpeechToText(config.stt)
        self.speaker = speaker or Speaker(config.tts, self.audio)
        self.wakeword = wakeword or WakewordDetector(config.wakeword, self.stt.transcribe_call)
        self.persona = persona  # 省略すると、会話を保存せず、本人のことも覚えない
        self.history: list[list[dict[str, Any]]] = []  # 1往復（質問、ツールの記録、回答）ごとに並ぶ
        self.turn_id = 0  # 直前の会話の番号
        self.learning = 0  # 今、覚える作業をしている数（チャット画面に出す）
        self._talk = threading.RLock()  # 声とチャットの質問に、同時に答えない

    # ------------------------------------------------------------ 会話

    def ask(self, text: str, channel: str = "voice") -> str:
        """質問に答え、会話履歴に残す。失敗した質問は履歴に残さない。"""
        with self._talk:
            return self._ask(text, channel)

    def _ask(self, text: str, channel: str) -> str:
        system, toolbox = self._system_message(), self.toolbox
        if self.persona:
            store, memory = self.persona.store, self.config.memory
            if FORGET.search(text):
                return "さっきの話は忘れました。" if store.forget_last_turn() else "忘れる話は、まだありません。"
            # 声で話した続きをチャットで打てるように、会話は毎回、保存した場所から読む
            self.history = store.recent_history(self.config.assistant.history_turns, memory.history_hours)
            self._trim_history()
            known = self.persona.context(text)
            if known:
                system["content"] += known
                toolbox = PrivateToolBox(toolbox, text, self.persona.private_words())
        question = {"role": "user", "content": text}
        past = [message for turn in self.history for message in turn]
        reply = self.llm.chat([system, *past, question], toolbox, self._show_tool)
        if self.persona:
            self.turn_id = store.add_turn(channel, text, reply.text, [question, *reply.messages])
        # ツールの記録も残す。質問と回答だけを残すと、モデルが「ツールなしで答えた会話」を
        # まねて、次から調べずに答えてしまう。「じゃあ明日は？」に答える材料も消える
        self.history.append([question, *reply.messages])
        self._trim_history()
        return reply.text

    # ------------------------------------------------------------ 覚える

    def learn(self, turn_id: int, text: str) -> dict[str, Any] | None:
        """話した内容から覚える。失敗しても会話は続ける。"""
        if not self.persona:
            return None
        self.learning += 1
        try:
            return self.persona.learn(turn_id, text)
        except (OllamaError, ValueError) as e:
            print(f"[情報] 今の話は整理できませんでした: {e}")
            return None
        finally:
            self.learning -= 1

    def learn_later(self, turn_id: int, text: str) -> None:
        """返事を待たせないように、裏で覚える。"""
        threading.Thread(target=self.learn, args=(turn_id, text), daemon=True).start()

    def _trim_history(self) -> None:
        """古い往復から忘れる。長い検索結果でモデルの文章量の上限を超えないようにする。"""
        turns = max(self.config.assistant.history_turns, 0)
        self.history = self.history[-turns:] if turns else []
        limit = self.config.ollama.num_ctx // 2  # 日本語は1文字がおよそ1トークン
        while len(self.history) > 1 and self._history_length() > limit:
            self.history.pop(0)

    def _history_length(self) -> int:
        return sum(len(m.get("content") or "") for turn in self.history for m in turn)

    def _system_message(self) -> dict[str, str]:
        now = datetime.now()
        current = (
            f"{now.year}年{now.month}月{now.day}日({WEEKDAYS[now.weekday()]}) "
            f"{now.hour}時{now.minute}分"
        )
        return {
            "role": "system",
            "content": f"{self.config.assistant.system_prompt}\n\n現在の日時は{current}です。",
        }

    @staticmethod
    def _show_tool(name: str, arguments: dict[str, Any]) -> None:
        detail = "、".join(str(v) for v in arguments.values())
        print(f"  （調べています: {name}{' / ' + detail if detail else ''}）")

    def _ask_and_show(self, text: str, channel: str = "voice") -> str | None:
        """回答を画面に出す。Ollamaのエラーは表示だけして会話を続ける。"""
        self.turn_id = 0
        try:
            answer = self.ask(text, channel)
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
            self._ask_and_show(text, "chat")
            self.learn(self.turn_id, text)
            if once:
                return

    # ------------------------------------------------------------ 音声対話

    def run_voice(self, stop: threading.Event, use_wakeword: bool = True, once: bool = False) -> None:
        """stopが指示されるまで、呼びかけ→録音→回答を繰り返す。"""
        self._check_llm()
        print("音声モデルを準備しています（初回はダウンロードに数分かかることがあります）...")
        self.stt.prepare()
        if use_wakeword:
            self.wakeword.load()

        while not stop.is_set():
            if not self._wait_for_call(stop, use_wakeword):
                return
            self._handle_one_turn(stop, use_wakeword)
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

    def _handle_one_turn(self, stop: threading.Event, use_wakeword: bool = False) -> None:
        self.stt.load_later()  # 待っている間はGPUを空けてあるので、話を聞いている間に載せる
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
            self.stt.release()
            return
        if use_wakeword and not self.wakeword.confirm():
            print("呼びかけではなかったので、待ちに戻ります。")
            self.stt.release()
            return

        text = self.stt.transcribe(samples)
        if not text:
            print("聞き取れませんでした。")
            return
        print(f"あなた> {text}")
        if stop.is_set():
            return
        if self.persona and ASK_ME.search(text):
            card = self.persona.next_to_tell()
            if card:
                self._confirm(card, stop)
            else:
                self._say("今、確かめたいことはありません。", stop)
            return

        answer = self._ask_and_show(text)
        if stop.is_set():
            return
        self._say(answer or "すみません、今は答えられません。画面を確認してください。", stop)
        if not answer or not self.turn_id or stop.is_set():
            return
        card = self.learn(self.turn_id, text)
        # 言葉だけの話には聞き返さない。したことの理由か、ずれがあるときだけ、その場で聞く
        about_action = card and any(r["side"] == "action" for r in card["records"])
        if about_action and self.config.memory.voice_question:
            self._confirm(card, stop)
        elif self.persona and self.persona.waiting():
            news = self.persona.news()
            if news:
                self._say(news, stop)

    def _say(self, text: str, stop: threading.Event) -> None:
        try:
            self.speaker.speak(text, stop)
        except AudioError as e:
            print(f"[警告] {e}")  # 文章は画面に出ているので続ける

    def _confirm(self, card: dict[str, Any], stop: threading.Event) -> None:
        """選択肢を読み上げて、声で答えてもらう。答えがなければ、チャットに残しておく。"""
        options = "。".join(f"{i}番、{o}" for i, o in enumerate(card["options"], 1))
        question = f"一つ聞かせてください。{card['question']}{options}。番号でも、そのままの言葉でも大丈夫です。"
        print(f"{self.config.assistant.name}> {question}")
        self._say(question, stop)
        if stop.is_set():
            return
        try:
            self.audio.beep(stop)
        except AudioError as e:
            print(f"[警告] {e}")
        samples = self.audio.record(stop)
        said = self.stt.transcribe(samples) if samples is not None and not stop.is_set() else ""
        if not said:
            print("答えが聞こえなかったので、チャットの「確かめたいこと」に残しました。")
            return
        print(f"あなた> {said}")
        try:
            kind, choices, note = self.persona.read_answer(card, said)
            updated = self.persona.answer(card["id"], kind, choices, note)
        except (OllamaError, ValueError) as e:
            print(f"[エラー] {e}")
            self._say("すみません、答えをうまく残せませんでした。チャットから答えられます。", stop)
            return
        if kind == "unknown":
            reply = "分かりました。決めつけずに、そのままにしておきます。"
        else:
            reply = f"分かりました。「{'、'.join(choices) or said}」ですね。覚えておきます。"
            if updated and updated["suggestions"]:
                reply += f"それなら、{updated['suggestions'][0]['title']}、はどうですか。"
        print(f"{self.config.assistant.name}> {reply}")
        self._say(reply, stop)
