import copy
import unittest
from unittest.mock import Mock, patch

import requests

from tests.helpers import FakeResponse
from voice_assistant.config import OllamaConfig
from voice_assistant.ollama_client import OllamaClient, OllamaError


def answer(text):
    return FakeResponse({"message": {"role": "assistant", "content": text}})


def tool_call(name, arguments):
    call = {"function": {"name": name, "arguments": arguments}}
    return FakeResponse({"message": {"role": "assistant", "content": "", "tool_calls": [call]}})


class OllamaClientTest(unittest.TestCase):
    def setUp(self):
        self.client = OllamaClient(OllamaConfig(max_tool_rounds=2))
        self.toolbox = Mock(schemas=[{"type": "function"}])
        self.toolbox.execute.return_value = "晴れです"
        self.messages = [{"role": "user", "content": "天気は？"}]

    def chat(self, *responses):
        """応答を順に返すOllamaを装い、回答と、送った内容の一覧を返す。"""
        sent = []
        queue = list(responses)

        def post(_url, json, **_):
            sent.append(copy.deepcopy(json))
            response = queue.pop(0)
            if isinstance(response, Exception):
                raise response
            return response

        with patch("voice_assistant.ollama_client.requests.post", side_effect=post):
            return self.client.chat(self.messages, self.toolbox), sent

    def test_tool_loop(self):
        text, sent = self.chat(tool_call("get_weather", {"location": "東京"}), answer("晴れですよ"))
        self.assertEqual(text, "晴れですよ")
        self.toolbox.execute.assert_called_once_with("get_weather", {"location": "東京"})
        self.assertEqual(
            sent[1]["messages"][-1],
            {"role": "tool", "tool_name": "get_weather", "content": "晴れです"},
        )
        self.assertEqual(len(self.messages), 1)  # 呼び出し元のリストは変わらない

    def test_string_arguments(self):
        self.chat(tool_call("web_search", '{"query": "a"}'), answer("ok"))
        self.toolbox.execute.assert_called_once_with("web_search", {"query": "a"})

    def test_limit_then_answers_without_tools(self):
        text, sent = self.chat(tool_call("a", {}), tool_call("a", {}), answer("ここまでの情報です"))
        self.assertEqual(text, "ここまでの情報です")
        self.assertEqual(["tools" in s for s in sent], [True, True, False])

    def test_removes_thinking_and_handles_empty(self):
        self.assertEqual(self.chat(answer("<think>考え中</think>\nはい"))[0], "はい")
        self.assertIn("すみません", self.chat(answer(""))[0])

    def test_retries_without_think(self):
        refused = FakeResponse({"error": "model does not support thinking"}, status_code=400)
        text, sent = self.chat(refused, answer("はい"))
        self.assertEqual(text, "はい")
        self.assertEqual(["think" in s for s in sent], [True, False])

    def test_errors_are_japanese(self):
        for response, expected in (
            (requests.ConnectionError(), "ollama serve"),
            (requests.ReadTimeout(), "時間内"),
            (FakeResponse({"error": "not found"}, status_code=404), "ollama pull qwen3:14b"),
            (FakeResponse({"error": "boom"}, status_code=500), "boom"),
            (FakeResponse(text="<html>"), "読み取れません"),
        ):
            with self.subTest(expected), self.assertRaisesRegex(OllamaError, expected):
                self.chat(response)

    def test_check(self):
        get = "voice_assistant.ollama_client.requests.get"
        with patch(get, return_value=FakeResponse({"models": [{"name": "qwen3:14b"}]})):
            self.assertIsNone(self.client.check())
        with patch(get, return_value=FakeResponse({"models": []})):
            self.assertIn("ollama pull", self.client.check())
        with patch(get, side_effect=requests.ConnectionError):
            self.assertIn("接続できません", self.client.check())


if __name__ == "__main__":
    unittest.main()
