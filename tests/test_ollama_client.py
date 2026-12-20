import copy
import json as jsonlib
import unittest
from datetime import datetime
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

    def chat(self, *responses, check='{"action": "none", "input": ""}'):
        """応答を順に返すOllamaを装い、回答の文章と、送った内容の一覧を返す。"""
        sent, self.checks = [], []
        queue = list(responses)

        def post(_url, json, **_):
            if "format" in json:  # 検索が必要かの点検
                self.checks.append(json["messages"][-1]["content"])
                return answer(check)
            sent.append(copy.deepcopy(json))
            response = queue.pop(0)
            if isinstance(response, Exception):
                raise response
            return response

        with patch("voice_assistant.ollama_client.requests.post", side_effect=post):
            self.reply = self.client.chat(self.messages, self.toolbox)
        return self.reply.text, sent

    def test_tool_loop(self):
        text, sent = self.chat(tool_call("get_weather", {"location": "東京"}), answer("晴れですよ"))
        self.assertEqual(text, "晴れですよ")
        self.toolbox.execute.assert_called_once_with("get_weather", {"location": "東京"})
        self.assertEqual(
            sent[1]["messages"][-1],
            {"role": "tool", "tool_name": "get_weather", "content": "晴れです"},
        )
        self.assertEqual(len(self.messages), 1)  # 呼び出し元のリストは変わらない
        # 履歴用に、ツールの呼び出し、結果、回答がそろっている
        self.assertEqual([m["role"] for m in self.reply.messages], ["assistant", "tool", "assistant"])

    def test_searches_when_answer_may_be_outdated(self):
        check = jsonlib.dumps({"action": "search", "input": "総理大臣 現在"})
        text, sent = self.chat(answer("古い答え"), answer("新しい答え"), check=check)
        self.assertEqual(text, "新しい答え")
        self.assertIn("古い答え", self.checks[0])
        self.toolbox.execute.assert_called_once_with("web_search", {"query": "総理大臣 現在"})
        self.assertNotIn("古い答え", str(sent[1]["messages"]))

    def test_calculates_instead_of_guessing(self):
        check = jsonlib.dumps({"action": "calculate", "input": "(5000 + 1200) * 1.1"})
        text, _ = self.chat(answer("6320円です"), answer("6820円です"), check=check)
        self.assertEqual(text, "6820円です")
        self.toolbox.execute.assert_called_once_with("calculate", {"expression": "(5000 + 1200) * 1.1"})

    def test_drops_year_nobody_asked_for(self):
        """「ワールドカップの決勝は？」を、モデルが勝手に2022年の大会として調べるのを防ぐ。"""
        cases = {
            ("ワールドカップの決勝は？", "2022年 ワールドカップ 決勝"): "ワールドカップ 決勝",
            ("ワールドカップの決勝は？", "ワールドカップ 2022"): "ワールドカップ",
            ("去年のMVPは？", "2025年 MVP"): "2025年 MVP",
            ("2022年のMVPは？", "2022年 MVP"): "2022年 MVP",
            ("今年のMVPは？", f"{datetime.now().year}年 MVP"): f"{datetime.now().year}年 MVP",
        }
        for (question, query), expected in cases.items():
            with self.subTest(question, query=query):
                self.messages = [{"role": "user", "content": question}]
                self.chat(tool_call("web_search", {"query": query}), answer("はい"))
                self.assertEqual(self.toolbox.execute.call_args.args[1], {"query": expected})

    def test_keeps_answer_when_check_is_unreadable(self):
        self.assertEqual(self.chat(answer("はい"), check="こわれた応答")[0], "はい")

    def test_no_check_after_using_tools(self):
        self.chat(tool_call("get_weather", {}), answer("晴れ"))
        self.assertEqual(self.checks, [])

    def test_searches_again_when_answer_has_no_content(self):
        """「調べてみますね」で終わらせず、別の言葉で検索してから答える。"""
        text, sent = self.chat(
            tool_call("get_weather", {"location": "東京"}),
            answer("見つかりませんでした。公式サイトで確認してください。"),
            answer("3対0で勝ちました"),
            check='{"answered": false, "query": "試合 結果"}',
        )
        self.assertEqual(text, "3対0で勝ちました")
        self.assertEqual(self.toolbox.execute.call_args.args, ("web_search", {"query": "試合 結果"}))

    def test_rewrites_foreign_text(self):
        mixed = "山沿いを 중심に雪です"
        cases = {
            "言い直す": ([answer(mixed), answer("山沿いを中心に雪です")], "山沿いを中心に雪です"),
            "直らなければ消す": ([answer(mixed), answer(mixed)], "山沿いを に雪です"),
        }
        for name, (responses, expected) in cases.items():
            with self.subTest(name):
                self.assertEqual(self.chat(*responses)[0], expected)
        self.messages = [{"role": "user", "content": "韓国語でありがとうは？"}]
        self.assertEqual(self.chat(answer("감사です"))[0], "감사です")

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
            (FakeResponse({"error": "not found"}, status_code=404), "ollama pull gemma4:12b-it-qat"),
            (FakeResponse({"error": "boom"}, status_code=500), "boom"),
            (FakeResponse(text="<html>"), "読み取れません"),
        ):
            with self.subTest(expected), self.assertRaisesRegex(OllamaError, expected):
                self.chat(response)

    def test_check(self):
        get = "voice_assistant.ollama_client.requests.get"
        with patch(get, return_value=FakeResponse({"models": [{"name": "gemma4:12b-it-qat"}]})):
            self.assertIsNone(self.client.check())
        with patch(get, return_value=FakeResponse({"models": []})):
            self.assertIn("ollama pull", self.client.check())
        with patch(get, side_effect=requests.ConnectionError):
            self.assertIn("接続できません", self.client.check())


if __name__ == "__main__":
    unittest.main()
