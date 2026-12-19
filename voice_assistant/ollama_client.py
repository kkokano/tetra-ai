"""Ollamaの /api/chat を呼び出すクライアント。"""

from __future__ import annotations

import json
import re
from collections.abc import Callable
from typing import Any

import requests

from .config import OllamaConfig
from .tools import ToolBox


class OllamaError(Exception):
    """Ollamaとのやり取りに失敗したときの例外。メッセージはそのまま利用者に見せられる。"""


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
    ) -> str:
        """回答の文章を返す。途中でツールを求められたら実行し、結果を渡して続ける。"""
        messages = list(messages)  # 呼び出し元のリストは変更しない
        if toolbox is not None:
            for _ in range(self.config.max_tool_rounds):
                message = self._request(messages, toolbox.schemas)
                calls = message.get("tool_calls") or []
                if not calls:
                    return self._answer(message)
                messages.append(message)
                for call in calls:
                    name, arguments = self._parse_call(call)
                    if on_tool:
                        on_tool(name, arguments)
                    result = toolbox.execute(name, arguments)
                    messages.append({"role": "tool", "tool_name": name, "content": result})
        # ツールの回数が上限に達したら、ツールなしで手持ちの情報から答えさせる
        return self._answer(self._request(messages, None))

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
        return text.strip() or "すみません、うまく答えられませんでした。"

    def _request(
        self, messages: list[dict[str, Any]], tools: list[dict[str, Any]] | None
    ) -> dict[str, Any]:
        payload: dict[str, Any] = {
            "model": self.config.model,
            "messages": messages,
            "stream": False,
            "keep_alive": self.config.keep_alive,
            "options": {"temperature": self.config.temperature, "num_ctx": self.config.num_ctx},
        }
        if tools:
            payload["tools"] = tools
        if self._send_think:
            payload["think"] = self.config.think

        response = self._post(payload)
        if response.status_code == 400 and self._send_think and "think" in response.text.lower():
            # 思考モードに対応しないモデルは think の指定を拒否することがある
            self._send_think = False
            del payload["think"]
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
        return f"モデル {model} が見つかりません。「ollama pull {model}」で取得してください。"
