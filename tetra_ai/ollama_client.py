"""Ollamaの /api/chat を呼び出すクライアント。"""

from __future__ import annotations

import json
import os
import re
from collections.abc import Callable
from dataclasses import dataclass
from datetime import datetime
from typing import Any

import requests

from .config import OllamaConfig
from .tools import ToolBox


# モデルは「知っているつもり」のことを、調べずに答えてしまう。今の総理大臣のような新しいことは
# 古い知識で、作家の本名のような細かいことは作り話で答え、計算は暗算で間違える。
# 指示文で注意しても直らなかったので、ツールを使わずに答えたときは回答案を点検する
TOOL_CHECK_PROMPT = """\
音声アシスタントの回答案を点検します。アシスタントの知識は何年も前のもので、今のことを知らず、細かい事実もよく間違えます。暗算も間違えます。
回答案を出す前に必要だったことを action から選び、使う言葉を input に入れてください。
- calculate: 答えを出すのに、数の計算が必要な質問（合計、割引、税込み、割り勘、割合、時間や単位の換算など）。input には数と + - * / ( ) だけの計算式を入れる。例: (300 + 500) * 1.1
- search: 答えが事実として決まっている質問（人の名前や本名や経歴、作品、場所、出来事、記録、数値、順位、年号、価格、役職、受賞者、制度、製品、人や会社の近況など）。回答案が「まだ発表されていない」「分からない」と言っている場合も含む。input には日本語の検索キーワードを入れる。今のことを調べるときは、下の「今日」の年を入れる
- none: あいさつ、お礼、雑談、相談、創作、遊び、言葉の意味や仕組みの説明、作り方、現在の日時、アシスタントにできない頼みごと、質問した人にしか分からないこと、「直前の会話」に答えの根拠がある場合。input は空にする
例: 「手塚治虫の出身地は？」は search、「780円を3つ買うといくら？」は calculate、「なんか暇だな」は none"""

# モデルは、学習したころの大会を「一番最近」と思い込み、勝手に古い年を付けて検索することがある
PAST_WORDS = re.compile(r"\d{2}|去年|昨年|おととし|一昨年|前回|前の|昔|以前|年前|歴代|過去|令和|平成")

# ツールが失敗したあとなどに、「調べてみますね」「公式サイトで確認してください」とだけ答えて
# 終わることがある。それらしい言い回しがあれば、答えになっているかを点検する
GIVE_UP = re.compile(
    r"調べ|確認|検索|見つか|見当た|分から|分かりま|わから|わかりま|情報(が|は)|おすすめ|ください|できません|できなか|取得"
)
ANSWER_CHECK_PROMPT = """\
音声アシスタントの回答案を点検します。質問した人が知りたい中身が、回答案に具体的に入っているかを見てください。
- answered が true: 結果、数字、名前、日時など、聞かれたことの答えが入っている。または、質問した人にしか分からないことを聞き返している
- answered が false: 「調べてみます」「確認してください」「見つかりませんでした」「分かりません」などで、聞かれたことの答えが入っていない
false のときは、答えを見つけるための検索キーワードを query に日本語で入れてください。前と同じ言葉は避け、今のことを調べるときは「今日」の年や月を入れます。"""

# モデルによっては、日本語の途中に韓国語などの文字が混ざり、読み上げられなくなる
FOREIGN_TEXT = re.compile(r"[\u0400-\u04ff\u0600-\u06ff\u0e00-\u0e7f\u1100-\u11ff\u3130-\u318f\uac00-\ud7a3]")
REWRITE_PROMPT = "今の回答には、日本語ではない文字が混ざっています。内容は変えずに、日本語だけで言い直してください。"

# 1回の回答の長さの上限（トークン）。まれに文章が止まらなくなり、1分以上待たされるのを防ぐ
MAX_ANSWER_TOKENS = 800

# 答えになっていないときに、検索し直す回数の上限
MAX_SEARCH_RETRIES = 2

ANSWER_CHECK_FORMAT = {
    "type": "object",
    "properties": {"answered": {"type": "boolean"}, "query": {"type": "string"}},
    "required": ["answered", "query"],
}

TOOL_CHECK_FORMAT = {
    "type": "object",
    "properties": {
        "action": {"type": "string", "enum": ["none", "search", "calculate"]},
        "input": {"type": "string"},
    },
    "required": ["action", "input"],
}


class OllamaError(Exception):
    """Ollamaとのやり取りに失敗したときの例外。メッセージはそのまま利用者に見せられる。"""


@dataclass
class Reply:
    """回答の文章と、会話履歴に残すメッセージ（ツールの呼び出し、その結果、回答）。"""

    text: str
    messages: list[dict[str, Any]]


class OllamaClient:
    def __init__(self, config: OllamaConfig) -> None:
        self.config = config
        self._base = config.url.rstrip("/")
        self._send_think = True  # thinkに対応しないモデルだと分かったらFalseにする

    def check(self) -> str | None:
        """起動時の確認。問題があれば説明を返し、なければNoneを返す。"""
        try:
            response = requests.get(f"{self._base}/api/tags", timeout=5)
            response.raise_for_status()
            names = {m.get("name") for m in response.json().get("models") or []}
        except requests.RequestException:
            return self._connection_message()
        except (ValueError, AttributeError):
            return f"{self._base} から想定外の応答がありました。ollama.url の設定を確認してください。"
        model = self.config.model
        if model not in names and f"{model}:latest" not in names:
            return self._missing_model_message()
        return None

    def chat(
        self,
        messages: list[dict[str, Any]],
        toolbox: ToolBox | None = None,
        on_tool: Callable[[str, dict[str, Any]], None] | None = None,
    ) -> Reply:
        """質問に答える。途中でツールを求められたら実行し、結果を渡して続ける。"""
        new: list[dict[str, Any]] = []  # この質問で増えたメッセージ
        retries = MAX_SEARCH_RETRIES
        if toolbox is not None:
            for _ in range(self.config.max_tool_rounds):
                message = self._request([*messages, *new], toolbox.schemas)
                calls = message.get("tool_calls") or []
                if not calls:
                    draft = self._answer(message)
                    call = None
                    if not new:
                        call = self._missing_tool(messages, draft)
                    elif retries:
                        call = self._unfinished(messages, new, draft)
                        retries -= 1
                    if call:
                        calls = [{"function": call}]
                        message = {"role": "assistant", "content": "", "tool_calls": calls}
                if not calls:
                    return self._reply(messages, new, message)
                new.append(message)
                for call in calls:
                    name, arguments = self._parse_call(call)
                    if name == "web_search":
                        self._drop_assumed_year(messages, arguments)
                    if on_tool:
                        on_tool(name, arguments)
                    result = toolbox.execute(name, arguments)
                    new.append({"role": "tool", "tool_name": name, "content": result})
        # ツールの回数が上限に達したら、ツールなしで手持ちの情報から答えさせる
        return self._reply(messages, new, self._request([*messages, *new], None))

    def decide(self, prompt: str, properties: dict[str, Any], temperature: float = 0) -> dict[str, Any]:
        """決めた項目だけを、決めた形で答えさせる。会話ではなく、記憶の整理に使う。"""
        form = {"type": "object", "properties": properties, "required": list(properties)}
        message = self._request([{"role": "user", "content": prompt}], None, form, temperature)
        try:
            result = json.loads(message.get("content") or "")
            if any(key not in result for key in properties):
                raise ValueError
        except (ValueError, TypeError) as e:
            raise OllamaError("AIの答えを読み取れませんでした。もう一度試してください。") from e
        return result

    def _unfinished(
        self, messages: list[dict[str, Any]], new: list[dict[str, Any]], draft: str
    ) -> dict[str, Any] | None:
        """調べたのに答えになっていない回答案なら、次の検索を返す。"""
        if not GIVE_UP.search(draft):
            return None
        question = messages[-1].get("content") or ""
        tried = [
            str(value)
            for m in new
            for call in m.get("tool_calls") or []
            for value in self._parse_call(call)[1].values()
        ]
        check = [
            {"role": "system", "content": ANSWER_CHECK_PROMPT},
            {
                "role": "user",
                "content": f"今日: {datetime.now():%Y年%m月%d日}\n質問: {question}\n調べた言葉: {'、'.join(tried) or 'なし'}\n回答案: {draft}",
            },
        ]
        try:
            result = json.loads(self._request(check, None, ANSWER_CHECK_FORMAT).get("content") or "")
            if not result["answered"]:
                return self._search(result["query"].strip() or question)
        except (OllamaError, ValueError, KeyError, TypeError, AttributeError):
            pass  # 点検できなければ、回答案をそのまま使う
        return None

    def _missing_tool(self, messages: list[dict[str, Any]], draft: str) -> dict[str, Any] | None:
        """ツールを使わずに作った回答案を点検し、検索や計算が必要ならその呼び出しを返す。"""
        question = messages[-1].get("content") or ""
        recent = "\n".join(m.get("content") or "" for m in messages[1:-1][-4:])[-1500:]
        check = [
            {"role": "system", "content": TOOL_CHECK_PROMPT},
            {
                "role": "user",
                "content": f"今日: {datetime.now():%Y年%m月%d日}\n直前の会話:\n{recent or 'なし'}\n\n質問: {question}\n回答案: {draft}",
            },
        ]
        try:
            result = json.loads(self._request(check, None, TOOL_CHECK_FORMAT).get("content") or "")
            text = result["input"].strip()
            if result["action"] == "search":
                return self._search(text or question)
            if result["action"] == "calculate" and text:
                return {"name": "calculate", "arguments": {"expression": text}}
        except (OllamaError, ValueError, KeyError, TypeError, AttributeError):
            pass  # 点検できなければ、回答案をそのまま使う
        return None

    @staticmethod
    def _drop_assumed_year(messages: list[dict[str, Any]], arguments: dict[str, Any]) -> None:
        """聞かれていない過去の年が検索キーワードに入っていたら外す。"""
        asked = " ".join(m.get("content") or "" for m in messages if m.get("role") == "user")
        query = arguments.get("query")
        if not isinstance(query, str) or PAST_WORDS.search(asked):
            return
        this_year = datetime.now().year
        shorter = re.sub(
            r"(20\d\d)年?(度)?の?\s*", lambda m: "" if int(m[1]) < this_year else m[0], query
        ).strip()
        arguments["query"] = shorter or query

    @staticmethod
    def _search(query: str) -> dict[str, Any]:
        return {"name": "web_search", "arguments": {"query": query}}

    def _reply(
        self, messages: list[dict[str, Any]], new: list[dict[str, Any]], message: dict[str, Any]
    ) -> Reply:
        text = self._answer(message)
        if FOREIGN_TEXT.search(text) and not re.search("語|ハングル", messages[-1].get("content") or ""):
            text = self._rewrite([*messages, *new], text)
        # 思考過程は長いうえに次の質問では使わないので、履歴には残さない
        kept = [{k: v for k, v in m.items() if k != "thinking"} for m in new]
        return Reply(text, [*kept, {"role": "assistant", "content": text}])

    def _rewrite(self, messages: list[dict[str, Any]], text: str) -> str:
        """日本語ではない文字が混ざった回答を言い直させる。直らなければ、その文字だけを消す。"""
        request = [{"role": "assistant", "content": text}, {"role": "user", "content": REWRITE_PROMPT}]
        try:
            text = self._answer(self._request([*messages, *request], None))
        except OllamaError:
            pass
        return FOREIGN_TEXT.sub("", text)

    @staticmethod
    def _parse_call(call: dict[str, Any]) -> tuple[str, dict[str, Any]]:
        function = call.get("function") or {}
        arguments = function.get("arguments") or {}
        if isinstance(arguments, str):  # JSON文字列で返すモデルもある
            try:
                arguments = json.loads(arguments)
            except ValueError:
                arguments = {}
        return str(function.get("name", "")), arguments if isinstance(arguments, dict) else {}

    @staticmethod
    def _answer(message: dict[str, Any]) -> str:
        # 思考過程が本文に混ざるモデルへの対策
        text = re.sub(r"<think>.*?</think>", "", message.get("content") or "", flags=re.DOTALL)
        text = text.rsplit("</think>", 1)[-1]  # 閉じる印だけが残り、同じ回答が2回並ぶことがある
        return text.strip() or "すみません、うまく答えられませんでした。"

    def _request(
        self,
        messages: list[dict[str, Any]],
        tools: list[dict[str, Any]] | None,
        answer_format: dict[str, Any] | None = None,
        format_temperature: float = 0,
    ) -> dict[str, Any]:
        payload: dict[str, Any] = {
            "model": self.config.model,
            "messages": messages,
            "stream": False,
            "keep_alive": self.config.keep_alive,
            "options": {"temperature": self.config.temperature, "num_ctx": self.config.num_ctx},
        }
        if not self.config.think:  # 思考モードでは考える文章も数えるので、制限しない
            payload["options"]["num_predict"] = MAX_ANSWER_TOKENS
        if tools:
            payload["tools"] = tools
        if self._send_think:
            payload["think"] = self.config.think
        if answer_format:  # 決まった形のJSONで、毎回同じ判定をさせる
            payload |= {"format": answer_format, "think": False}
            payload["options"] = {**payload["options"], "temperature": format_temperature}

        response = self._post(payload)
        if response.status_code == 400 and self._send_think and "think" in response.text.lower():
            # 思考モードに対応しないモデルは think の指定を拒否することがある
            self._send_think = False
            payload.pop("think", None)
            response = self._post(payload)

        if response.status_code == 404:
            raise OllamaError(self._missing_model_message())
        if response.status_code != 200:
            raise OllamaError(
                f"Ollamaがエラーを返しました（HTTP {response.status_code}）: {response.text[:300]}"
            )
        try:
            message = response.json()["message"]
        except (ValueError, KeyError, TypeError) as e:
            raise OllamaError("Ollamaの応答を読み取れませんでした。") from e
        if not isinstance(message, dict):
            raise OllamaError("Ollamaの応答を読み取れませんでした。")
        return message

    def _post(self, payload: dict[str, Any]) -> requests.Response:
        try:
            return requests.post(
                f"{self._base}/api/chat",
                json=payload,
                timeout=(5, self.config.timeout_seconds),
            )
        except requests.ReadTimeout as e:
            raise OllamaError(
                "Ollamaの応答が時間内に返りませんでした。初回はモデルの読み込みに時間がかかります。"
                "続く場合は軽いモデルに変えるか、ollama.timeout_seconds を増やしてください。"
            ) from e
        except (requests.ConnectionError, requests.Timeout) as e:
            raise OllamaError(self._connection_message()) from e
        except requests.RequestException as e:
            raise OllamaError(f"Ollamaとの通信に失敗しました: {e}") from e

    def _connection_message(self) -> str:
        return (
            f"Ollamaに接続できません（{self._base}）。"
            "Ollamaアプリを起動するか、別のcmdで「ollama serve」を実行してください。"
        )

    def _missing_model_message(self) -> str:
        model = self.config.model
        command = "tetra ollama" if os.environ.get("TETRA") else "ollama"  # TETRAはwsl/tetraから起動したとき
        return f"モデル {model} が見つかりません。「{command} pull {model}」で取得してください。"
