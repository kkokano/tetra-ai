"""記憶、確認、チャット画面、Google、週1回の見直しのテスト。会話と記録はすべて架空。"""

import json
import tempfile
import threading
import unittest
from datetime import datetime
from unittest.mock import Mock, patch

from tests.helpers import FakeResponse
from tetra_ai import evidence
from tetra_ai.assistant import Assistant, PrivateToolBox
from tetra_ai.config import Config
from tetra_ai.google import SCOPES, Google, GoogleError
from tetra_ai.ollama_client import OllamaError, Reply
from tetra_ai.persona import ERRANDS, Persona, _text
from tetra_ai.store import Store
from tetra_ai.web import create_app
from tetra_ai.weekly import Review, last_time

ONSEN = "昨日、友達と温泉に行ったよ。"
TASTE = "温泉は友達に合わせてるだけで、そんなに興味ないんだよね。"


class FakeLLM:
    """頼まれた項目を見て、決まった答えを返す。"""

    def __init__(self):
        self.actions, self.words, self.view = [], [], "食い違って見える"
        self.options = ["温泉が好きだから", "友達に合わせた", "体を休めたかった", "近くにあったから"]
        self.asked, self.fail_suggestions = [], False
        self.mails, self.type, self.about = [], "", ""

    def decide(self, prompt, properties, temperature=0):
        self.asked.append(prompt)
        keys = set(properties)
        if keys == {"actions", "words"}:
            return {"actions": self.actions, "words": self.words}
        if keys == {"type"}:
            return {"type": self.type or properties["type"]["enum"][0]}
        if keys == {"subject", "number", "topic"}:
            return {"subject": "温泉", "number": 1, "topic": "温泉"}
        if "view" in keys:
            return {"guess": "温泉が好きなように見える", "view": self.view, "point": "好みが違って見えます", "title": "温泉旅行"}
        if "options" in keys:
            title = prompt.split("about は、「")[1].split("」")[0]
            return {"about": self.about or f"{title}理由", "options": self.options}
        if "choices" in keys:
            return {"choices": [2]}
        if keys == {"items"} and "趣味や余暇の手がかり" in prompt:
            return {"items": self.mails}
        if keys == {"items"}:
            if self.fail_suggestions:
                raise OllamaError("つながりません")
            kind = "答えの案" if "本人の答え：まだない" not in prompt else "仮の案"
            return {"items": [{"title": f"{kind}1", "reason": "合うからです"}, {"title": f"{kind}2", "reason": "合うからです"}]}
        raise AssertionError(keys)

    def talk(self, persona, text, *, action=None, word=None):
        self.actions = [{"quote": text, "text": action, "topic": "旅行・外出"}] if action else []
        self.words = [{"quote": text, "text": word, "topic": "旅行・外出"}] if word else []
        return persona.learn(persona.store.add_turn("chat", text, "はい", []), text)


class Base(unittest.TestCase):
    def setUp(self):
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.llm = FakeLLM()
        self.store = Store(folder.name)
        self.persona = Persona(self.store, self.llm)

    def titles(self, card):
        return [s["title"] for s in card["suggestions"]]


class EvidenceTest(unittest.TestCase):
    def test_only_finished_things_are_actions(self):
        for text, quote, done in [
            ("昨日、友達と温泉に行ったよ。", "友達と温泉に行ったよ", True),
            ("来週、温泉に行く予定。", "温泉に行く", False),
            ("温泉に行きたかった。", "温泉に行きたかった", False),
            ("温泉には行かなかった。", "温泉には行かなかった", False),
            ("温泉に行ったらよかった。", "温泉に行った", False),
            ("今日は泳いだ、明日は走る。", "今日は泳いだ", True),
            ("サウナに行って、ビールを飲んだ。", "サウナに行って", True),
            ("サウナに行きたくて、店を調べた。", "サウナに行きたくて", False),
        ]:
            with self.subTest(text):
                self.assertEqual(evidence.was_done(text, quote), done)

    def test_questions_are_not_learned(self):
        self.assertTrue(evidence.is_question("明日の天気を教えて"))
        self.assertTrue(evidence.is_question("温泉のおすすめある？"))
        self.assertFalse(evidence.is_question("昨日は温泉に行った。おすすめある？"))

    def test_schedule_is_not_a_word_but_a_wish_is(self):
        self.assertTrue(evidence.is_schedule("来月、陶芸教室に行く予定なんだ"))
        self.assertFalse(evidence.is_schedule("来年は海外に行きたい"))

    def test_other_people_and_plain_facts_are_not_own_words(self):
        for quote, own in [
            ("母が編み物にはまってる", False), ("お父さんが釣り好き", False), ("ラーメンは食べなかった", False), ("美術館に行きたかった", True),
            ("釣りは弟が好きだから合わせてるだけ", True), ("友達は好きだけど俺は興味ない", True),
            ("腰が痛いから参加できない", True),
        ]:
            with self.subTest(quote):
                self.assertEqual(evidence.is_own_word(quote), own)

    def test_stray_letters_at_the_end_are_removed(self):
        self.assertEqual(_text("ゲームをしたнове", 60), "ゲームをした")
        self.assertEqual(_text("SwitchとPS5", 60), "SwitchとPS5")


class PersonaTest(Base):
    def test_one_side_only_is_never_called_a_gap(self):
        """片方しかないときは、AIに比べさせず、材料不足にする。"""
        card = self.llm.talk(self.persona, ONSEN, action="友達と温泉に行った")
        self.assertEqual((card["gap"], self.titles(card)), (0, ["仮の案1", "仮の案2"]))
        self.assertFalse(any("比べてください" in p for p in self.llm.asked))

    def test_invented_quote_is_dropped(self):
        self.llm.actions = [{"quote": "高級旅館に泊まった", "text": "旅館に泊まった", "topic": "旅行・外出"}]
        self.assertIsNone(self.persona.learn(self.store.add_turn("chat", ONSEN, "", []), ONSEN))
        self.assertEqual(self.store.records(), [])

    def test_errands_and_other_people_are_not_kept(self):
        self.llm.type = ERRANDS[1]
        self.assertIsNone(self.llm.talk(self.persona, "歯医者に行ってきた。", action="歯医者に行った"))
        self.assertIsNone(self.llm.talk(self.persona, "母は編み物が好き。", word="編み物が好き"))
        self.assertEqual(self.store.records(), [])

    def test_gap_replaces_one_sided_card(self):
        self.llm.talk(self.persona, ONSEN, action="友達と温泉に行った")
        card = self.llm.talk(self.persona, TASTE, word="温泉は合わせているだけ")
        self.assertEqual([c["id"] for c in self.store.cards()], [card["id"]])
        self.assertEqual((card["gap"], card["word"]), (1, TASTE))

    def test_no_card_when_action_and_word_agree(self):
        self.llm.talk(self.persona, ONSEN, action="友達と温泉に行った")
        self.llm.view = "合っている"
        self.assertIsNone(self.llm.talk(self.persona, "温泉は本当に好きなんだよね。", word="温泉が好き"))
        self.assertEqual(self.store.cards(), [])

    def test_answer_hides_old_suggestions_and_release_restores_them(self):
        card = self.llm.talk(self.persona, ONSEN, action="友達と温泉に行った")
        card = self.persona.answer(card["id"], "chosen", ["友達に合わせた"], "たまにならいい")
        self.assertEqual(self.titles(card), ["答えの案1", "答えの案2"])
        card = self.persona.answer(card["id"], "chosen", ["体を休めたかった"])
        self.assertEqual(card["answer"]["choices"], ["体を休めたかった"])
        self.store.release_answer(card["id"])
        card = self.store.card(card["id"])
        self.assertEqual((card["answer"], self.titles(card)), (None, ["仮の案1", "仮の案2"]))
        self.assertEqual(len(self.store.rows("SELECT * FROM answers")), 2)  # 前の答えは消さない

    def test_old_suggestions_stay_hidden_when_ai_fails(self):
        card = self.llm.talk(self.persona, ONSEN, action="友達と温泉に行った")
        self.llm.fail_suggestions = True
        with self.assertRaises(OllamaError):
            self.persona.answer(card["id"], "chosen", ["友達に合わせた"])
        card = self.store.card(card["id"])
        self.assertEqual((card["answer"]["choices"], card["suggestions"]), (["友達に合わせた"], []))
        self.llm.fail_suggestions = False
        self.assertEqual(self.titles(self.persona.refresh_suggestions(card["id"])), ["答えの案1", "答えの案2"])

    def test_undecided_answers_are_not_preferences(self):
        card = self.llm.talk(self.persona, ONSEN, action="友達と温泉に行った")
        for kind in ("unknown", "none"):
            with self.subTest(kind):
                self.persona.answer(card["id"], kind)
                self.assertNotIn("本人の答え：", self.persona.context("休日のおすすめは？"))

    def test_context_puts_answers_first_and_skips_unrelated_questions(self):
        card = self.llm.talk(self.persona, ONSEN, action="友達と温泉に行った")
        self.persona.answer(card["id"], "chosen", ["友達に合わせた"])
        known = self.persona.context("次の休日、おすすめある？")
        self.assertIn("→ 友達に合わせた", known)
        self.assertNotIn("したこと（理由は未確認）", known)  # 答えが出た行動は、行動だけでは渡さない
        self.assertEqual(self.persona.context("明日の東京の天気は？"), "")

    def test_remake_changes_question_and_options_together(self):
        card = self.llm.talk(self.persona, ONSEN, action="友達と温泉に行った")
        self.llm.options = ["気分転換したかった", "誘われて断れなかった", "旅行の途中だった", "お湯が好き"]
        self.assertEqual(self.persona.remake(card["id"])["options"], self.llm.options)

    def test_question_about_another_topic_is_refused(self):
        """別の話題の質問ができてしまったら、カードにせず、次の見直しでやり直す。"""
        self.llm.about = "登山に行った理由"
        with self.assertRaises(ValueError):
            self.llm.talk(self.persona, ONSEN, action="友達と温泉に行った")
        self.assertEqual((self.store.cards(), len(self.store.unchecked_records())), ([], 1))

    def test_question_with_leftover_mark_is_refused(self):
        """指示の文の「〜」が残った質問は、声で読むとおかしいので使わない。"""
        self.llm.about = "温泉に行った〜の理由"
        with self.assertRaises(ValueError):
            self.llm.talk(self.persona, ONSEN, action="友達と温泉に行った")

    def test_question_always_ends_the_same_way(self):
        for about in ("温泉に行った理由", "温泉に行った理由は、", "温泉に行った理由は何ですか？", "温泉に行った理由に近いのはどれですか？"):
            with self.subTest(about):
                self.llm.about = about
                facts = {"title": "温泉", "gap": 0, "hypothesis": "", "word": "", "difference": ""}
                self.assertEqual(self.persona._ask_reason(facts)["question"], "温泉に行った理由に近いのはどれですか？")

    def test_forgetting_the_word_leaves_the_action_to_be_checked_again(self):
        self.llm.talk(self.persona, ONSEN, action="友達と温泉に行った")
        self.llm.talk(self.persona, TASTE, word="温泉は合わせているだけ")
        self.store.forget_last_turn()
        self.assertEqual((self.store.cards(), len(self.store.records())), ([], 1))
        self.assertEqual([c["gap"] for c in self.persona.review()], [0])

    def test_removing_a_record_removes_its_card(self):
        card = self.llm.talk(self.persona, ONSEN, action="友達と温泉に行った")
        self.store.remove_record(card["records"][0]["id"])
        self.assertEqual((self.store.cards(), self.store.records()), ([], []))

    def test_spoken_answers(self):
        card = self.llm.talk(self.persona, ONSEN, action="友達と温泉に行った")
        for said, expected in [
            ("2番", ("chosen", ["友達に合わせた"], "")),
            ("一番と三番です", ("chosen", ["温泉が好きだから", "体を休めたかった"], "")),
            ("まだ分からないな", ("unknown", [], "")),
            ("どれも違う", ("none", [], "")),
            ("友達が行きたがってたから", ("chosen", ["友達に合わせた"], "友達が行きたがってたから")),
        ]:
            with self.subTest(said):
                self.assertEqual(self.persona.read_answer(card, said), expected)

    def test_review_makes_three_cards_at_most(self):
        for i in range(5):
            self.store.add_record("action", f"架空の行動{i}", topic="その他", kind="予定", external_id=f"calendar:{i}")
        self.assertEqual(len(self.persona.review()), 3)
        self.assertEqual(len(self.persona.review()), 2)
        self.assertEqual(self.persona.review(), [])
        self.assertIn("5つ", self.persona.news())
        self.assertEqual(self.persona.news(), "")  # 知らせるのは一度だけ


class ConversationTest(Base):
    def setUp(self):
        super().setUp()
        self.llm.check = Mock(return_value=None)
        self.llm.chat = Mock(side_effect=lambda messages, *_: Reply("はい", [{"role": "assistant", "content": "はい"}]))
        self.assistant = self.new_assistant()

    def new_assistant(self):
        toolbox = Mock(schemas=[])
        return Assistant(Config(), llm=self.llm, toolbox=toolbox, audio=Mock(), stt=Mock(), speaker=Mock(),
                         wakeword=Mock(), persona=self.persona)

    def test_voice_and_chat_share_one_conversation(self):
        """声で話した続きを、起動し直したあとのチャットでも打てる。"""
        self.assistant.ask("温泉の話をしよう", "voice")
        self.new_assistant().ask("さっきの続きだけど", "chat")
        sent = [m["content"] for m in self.llm.chat.call_args.args[0][1:]]
        self.assertEqual(sent, ["温泉の話をしよう", "はい", "さっきの続きだけど"])
        self.assertEqual([t["channel"] for t in self.store.turns()], ["voice", "chat"])

    def test_forget_last_talk(self):
        self.assistant.ask(ONSEN)
        self.llm.actions = [{"quote": ONSEN, "text": "友達と温泉に行った", "topic": "旅行・外出"}]
        self.assistant.learn(self.assistant.turn_id, ONSEN)
        self.assertEqual(len(self.store.cards()), 1)
        self.assertIn("忘れました", self.assistant.ask("今の話は忘れて"))
        self.assertEqual((self.store.turns(), self.store.records(), self.store.cards()), ([], [], []))

    def speak(self, *said):
        self.assistant.stt.transcribe.side_effect = said
        with patch("builtins.print"):
            self.assistant._handle_one_turn(threading.Event())
        return [c.args[0] for c in self.assistant.speaker.speak.call_args_list]

    def test_voice_asks_the_reason_and_saves_the_answer(self):
        self.llm.actions = [{"quote": ONSEN, "text": "友達と温泉に行った", "topic": "旅行・外出"}]
        spoken = self.speak(ONSEN, "2番")
        self.assertIn("2番、友達に合わせた", spoken[1])
        self.assertIn("友達に合わせた", spoken[2])
        self.assertIn("答えの案1", spoken[2])
        self.assertEqual(self.store.cards()[0]["answer"]["choices"], ["友達に合わせた"])

    def test_voice_does_not_ask_back_about_words_only(self):
        self.llm.words = [{"quote": "和菓子が好き", "text": "和菓子が好き", "topic": "食・飲み物"}]
        self.assertEqual(self.speak("和菓子が好きなんだ。"), ["はい"])
        self.assertEqual(len(self.persona.waiting()), 1)

    def test_no_answer_leaves_the_card_for_chat(self):
        self.llm.actions = [{"quote": ONSEN, "text": "友達と温泉に行った", "topic": "旅行・外出"}]
        self.speak(ONSEN, "")
        self.assertIsNone(self.store.cards()[0]["answer"])

    def test_memory_does_not_leak_into_search(self):
        inner = Mock(schemas=[])
        box = PrivateToolBox(inner, "週末のおすすめは？", ["釣りは弟に合わせてるだけで興味ない"])
        box.execute("web_search", {"query": "弟に合わせてるだけ 週末 旅行"})
        self.assertEqual(inner.execute.call_args.args[1]["query"], "週末のおすすめは？")
        box.execute("web_search", {"query": "週末 旅行 おすすめ"})
        self.assertEqual(inner.execute.call_args.args[1]["query"], "週末 旅行 おすすめ")


class WebTest(ConversationTest):
    def setUp(self):
        super().setUp()
        self.review = Review(self.persona, Google(self.store, self.llm))
        self.client = create_app(self.assistant, self.review).test_client()

    def call(self, method, path, data=None, host="localhost:5002", header="1"):
        return self.client.open(path, method=method, json=data, base_url=f"http://{host}", headers={"X-Tetra": header})

    def test_other_sites_cannot_use_it(self):
        self.assertEqual(self.call("GET", "/api/state", host="evil.example").status_code, 403)
        self.assertEqual(self.call("POST", "/api/chat", {"text": "あ"}, header="").status_code, 403)
        self.assertEqual(self.call("GET", "/").status_code, 200)

    def test_chat_and_card_flow(self):
        with patch.object(self.assistant, "learn_later", side_effect=self.assistant.learn):
            self.llm.actions = [{"quote": ONSEN, "text": "友達と温泉に行った", "topic": "旅行・外出"}]
            self.assertTrue(self.call("POST", "/api/chat", {"text": ONSEN}).json["saved"])
        card = self.call("GET", "/api/state").json["cards"][0]
        path = f"/api/cards/{card['id']}"
        self.assertEqual(self.call("POST", path + "/answer", {"kind": "chosen", "choices": []}).status_code, 400)
        answered = self.call("POST", path + "/answer", {"kind": "chosen", "choices": ["友達に合わせた"]}).json
        self.assertEqual(self.titles(answered), ["答えの案1", "答えの案2"])
        self.assertEqual(self.titles(self.call("POST", path + "/release").json), ["仮の案1", "仮の案2"])
        self.call("DELETE", path)
        self.assertEqual(self.call("GET", "/api/state").json["cards"], [])
        self.assertEqual(self.call("POST", path + "/release").status_code, 404)

    def test_empty_message(self):
        self.assertEqual(self.call("POST", "/api/chat", {"text": " "}).status_code, 400)


class GoogleTest(Base):
    CLIENT = json.dumps({"installed": {"client_id": "x.apps.googleusercontent.com", "client_secret": "架空"}})

    def setUp(self):
        super().setUp()
        self.google = Google(self.store, self.llm)

    def connect(self, scope=None):
        url = self.google.start(self.CLIENT, ["gmail", "calendar"], "http://127.0.0.1:5002/google")
        state = url.split("state=")[1].split("&")[0]
        scope = scope or " ".join(SCOPES.values())
        with patch("requests.request", return_value=FakeResponse({"refresh_token": "架空", "scope": scope})):
            self.google.finish(state, "code")

    def test_connection_file_is_private_and_read_only(self):
        self.connect()
        self.assertEqual(self.google.token_file.stat().st_mode & 0o777, 0o600)
        self.assertEqual(self.google.services, ["gmail", "calendar"])
        self.assertTrue(all(s.endswith("readonly") for s in SCOPES.values()))

    def test_extra_permission_is_refused(self):
        with self.assertRaises(GoogleError):
            self.connect("https://mail.google.com/")
        self.assertEqual(self.google.services, [])

    def test_unknown_state_is_refused(self):
        with self.assertRaises(GoogleError):
            self.google.finish("知らない番号", "code")

    def test_sync_keeps_only_short_leisure_notes(self):
        self.connect()

        def respond(method, url, **_):
            if "token" in url:
                return FakeResponse({"access_token": "架空"})
            if "calendar" in url:
                return FakeResponse({"items": [{"id": "e", "summary": "架空の写真展", "start": {"date": "2026-12-20"}}]})
            if url.endswith("/messages"):
                return FakeResponse({"messages": [{"id": "a"}, {"id": "b"}]})
            headers = [{"name": "Subject", "value": "架空の件名" + url[-1]}]
            return FakeResponse({"internalDate": "1797700000000", "snippet": "秘密の抜粋", "payload": {"headers": headers}})

        self.llm.mails = [{"number": 1, "kind": "案内", "summary": "写真展のお知らせ", "topic": "旅行・外出"},
                          {"number": 2, "kind": "関係ない", "summary": "", "topic": "その他"}]
        with patch("requests.request", side_effect=respond) as request:
            self.assertEqual(self.google.sync(), 2)
            calls = request.call_count
            self.assertEqual(self.google.sync(), 0)  # 読んだものは、もう中身を開かない
            self.assertEqual(request.call_count, calls + 3)
        kinds = {r["source"]: r["kind"] for r in self.store.records("action")}
        self.assertEqual(kinds, {"calendar": "予定", "gmail": "案内"})  # 予定を、行ったことにしない
        self.assertNotIn("秘密の抜粋".encode(), self.store.path.read_bytes())
        self.assertNotIn("架空の件名".encode(), self.store.path.read_bytes())


class WeeklyTest(Base):
    def test_sunday_evening(self):
        self.assertEqual(last_time(datetime(2026, 12, 27, 20, 0)), datetime(2026, 12, 27, 20))
        self.assertEqual(last_time(datetime(2026, 12, 27, 19, 59)), datetime(2026, 12, 20, 20))
        self.assertEqual(last_time(datetime(2026, 12, 30, 9, 0)), datetime(2026, 12, 27, 20))

    def test_due_once_a_week(self):
        review = Review(self.persona, Google(self.store, self.llm))
        self.store.set("reviewed", "2026-12-22T02:00:00")
        self.assertFalse(review.due(datetime(2026, 12, 27, 19)))
        self.assertTrue(review.due(datetime(2026, 12, 28, 9)))  # PCを止めていた日曜の分を、あとで行う
        self.assertEqual(review.run()["problem"], "")
        self.assertFalse(review.due())

    def test_google_problem_does_not_stop_the_review(self):
        google = Mock(services=["gmail"])
        google.sync.side_effect = GoogleError("つながりません")
        self.store.add_record("word", "和菓子が好き", topic="食・飲み物", kind="本人の言葉")
        self.assertEqual(Review(self.persona, google).run(), {"added": 0, "cards": 1, "problem": "つながりません"})


if __name__ == "__main__":
    unittest.main()
