import contextlib
import io
import subprocess
import sys
import threading
import unittest
from unittest.mock import Mock, patch

from tests.helpers import FakeResponse
from voice_assistant.__main__ import main
from voice_assistant.assistant import Assistant
from voice_assistant.audio import SilenceDetector
from voice_assistant.config import AudioConfig, Config, TtsConfig
from voice_assistant.ollama_client import OllamaError
from voice_assistant.tray import TrayUnavailable, Worker
from voice_assistant.tts import Speaker, TtsError, to_speech_text


def make_assistant():
    """LLMや音声の部品をすべてモックにしたAssistantを作る。"""
    config = Config()
    config.assistant.history_turns = 2
    llm = Mock()
    llm.check.return_value = None
    llm.chat.side_effect = lambda messages, *_: f"答え{messages[-1]['content']}"
    return Assistant(
        config, llm=llm, audio=Mock(), stt=Mock(), speaker=Mock(), wakeword=Mock()
    )


def capture(function, *args, **kwargs):
    """関数を実行し、戻り値と画面出力を返す。"""
    out = io.StringIO()
    with contextlib.redirect_stdout(out):
        result = function(*args, **kwargs)
    return result, out.getvalue()


class TextModeTest(unittest.TestCase):
    def test_conversation_and_history_limit(self):
        assistant = make_assistant()
        with patch("builtins.input", side_effect=["1", "", "2", "3", "終了"]):
            _, out = capture(assistant.run_text)
        self.assertIn("むぎ> 答え3", out)
        self.assertEqual([m["content"] for m in assistant.history], ["2", "答え2", "3", "答え3"])
        sent = assistant.llm.chat.call_args.args[0]
        self.assertEqual(
            [m["role"] for m in sent],
            ["system", "user", "assistant", "user", "assistant", "user"],
        )
        self.assertIn("むぎ", sent[0]["content"])

    def test_error_keeps_conversation_going(self):
        assistant = make_assistant()
        assistant.llm.chat.side_effect = [OllamaError("接続できません"), "はい"]
        with patch("builtins.input", side_effect=["1", "2", EOFError]):
            _, out = capture(assistant.run_text)
        self.assertIn("接続できません", out)
        self.assertEqual([m["content"] for m in assistant.history], ["2", "はい"])

    def test_cli_end_to_end(self):
        """CLIからOllamaのツール呼び出しまでを、HTTPだけ差し替えて通す。"""
        call = {"function": {"name": "get_current_datetime", "arguments": {}}}
        replies = [
            FakeResponse({"message": {"role": "assistant", "content": "", "tool_calls": [call]}}),
            FakeResponse({"message": {"role": "assistant", "content": "今は昼です"}}),
        ]
        tags = FakeResponse({"models": [{"name": "qwen3:14b"}]})
        with (
            patch("voice_assistant.ollama_client.requests.get", return_value=tags),
            patch("voice_assistant.ollama_client.requests.post", side_effect=replies) as post,
            patch("voice_assistant.__main__.load_config", return_value=Config()),
            patch("builtins.input", side_effect=["今何時？"]),
        ):
            code, out = capture(main, ["--text", "--once"])
        self.assertEqual(code, 0)
        self.assertIn("むぎ> 今は昼です", out)
        self.assertIn("現在は", post.call_args.kwargs["json"]["messages"][-1]["content"])


class VoiceModeTest(unittest.TestCase):
    def test_wakeword_to_speech(self):
        assistant = make_assistant()
        assistant.stt.transcribe.return_value = "こんにちは"
        stop = threading.Event()
        capture(assistant.run_voice, stop, once=True)
        assistant.wakeword.wait.assert_called_once()
        assistant.speaker.speak.assert_called_once_with("答えこんにちは", stop)

    def test_no_voice_skips_transcription(self):
        assistant = make_assistant()
        assistant.audio.record.return_value = None
        with patch("builtins.input", return_value=""):
            capture(assistant.run_voice, threading.Event(), use_wakeword=False, once=True)
        assistant.wakeword.load.assert_not_called()
        assistant.stt.transcribe.assert_not_called()

    def test_stop_while_recording(self):
        assistant = make_assistant()
        stop = threading.Event()
        assistant.audio.record.side_effect = lambda _: stop.set()
        capture(assistant.run_voice, stop)
        assistant.llm.chat.assert_not_called()

    def test_falls_back_when_tray_unavailable(self):
        with (
            patch("voice_assistant.__main__.load_config", return_value=Config()),
            patch("voice_assistant.__main__.run_tray", side_effect=TrayUnavailable("x")),
            patch("voice_assistant.__main__.Assistant") as assistant,
        ):
            code, _ = capture(main, [])
        self.assertEqual(code, 0)
        assistant.return_value.run_voice.assert_called_once()


class SilenceDetectorTest(unittest.TestCase):
    def run_levels(self, levels):
        config = AudioConfig(silence_seconds=0.5, start_timeout_seconds=2, max_seconds=4)
        detector = SilenceDetector(config, 0.1)
        for i, level in enumerate(levels, 1):
            state = detector.update(level)
            if state:
                return state, i
        return None, len(levels)

    def test_stops_after_speech(self):
        self.assertEqual(self.run_levels([0.0] * 5 + [0.1] * 5 + [0.0] * 20)[0], "done")

    def test_times_out_without_speech(self):
        self.assertEqual(self.run_levels([0.0] * 50)[0], "timeout")
        # 一瞬の雑音は話し始めとみなさない
        self.assertEqual(self.run_levels([0.1] + [0.0] * 50)[0], "timeout")

    def test_stops_at_max_seconds(self):
        state, count = self.run_levels([0.1] * 100)
        self.assertEqual(state, "done")
        self.assertLessEqual(count, 41)


class TtsTest(unittest.TestCase):
    def speak(self, config, edge, voicevox):
        audio = Mock()
        engines = {"edge-tts": Mock(side_effect=edge), "voicevox": Mock(side_effect=voicevox)}
        with patch("voice_assistant.tts._ENGINES", engines):
            result, _ = capture(Speaker(config, audio).speak, "こんにちは")
        return result, engines, audio

    def test_falls_back_to_voicevox_then_text(self):
        result, _, audio = self.speak(TtsConfig(), TtsError("x"), [b"wav"])
        self.assertTrue(result)
        audio.play_bytes.assert_called_once_with(b"wav", None)
        self.assertFalse(self.speak(TtsConfig(), TtsError("x"), TtsError("y"))[0])

    def test_voicevox_does_not_use_cloud_without_permission(self):
        _, engines, _ = self.speak(TtsConfig(engine="voicevox"), [b"mp3"], TtsError("x"))
        engines["edge-tts"].assert_not_called()
        allowed = TtsConfig(engine="voicevox", allow_cloud_fallback=True)
        self.assertTrue(self.speak(allowed, [b"mp3"], TtsError("x"))[0])

    def test_removes_symbols(self):
        text = to_speech_text(
            "## 結果\n- **晴れ**です https://example.com/a\n- [詳細](https://example.com)"
        )
        for symbol in ("#", "*", "http", "- ", "["):
            self.assertNotIn(symbol, text)
        self.assertIn("晴れ", text)


class WorkerTest(unittest.TestCase):
    def test_restart_never_overlaps(self):
        lock = threading.Lock()
        overlapped, errors = [], []
        started = threading.Semaphore(0)

        def target(stop):
            if not lock.acquire(blocking=False):
                overlapped.append(True)
                return
            started.release()
            stop.wait(5)
            lock.release()

        worker = Worker(target, errors.append)
        for _ in range(3):
            worker.start()
            worker.start()  # 実行中の2回目は無視される
            self.assertTrue(started.acquire(timeout=5))
            worker.stop()
        worker._thread.join(5)
        self.assertEqual((overlapped, errors), ([], []))

    def test_reports_error(self):
        errors = []
        worker = Worker(Mock(side_effect=ValueError("x")), errors.append)
        worker.start()
        worker._thread.join(5)
        self.assertEqual(len(errors), 1)
        self.assertFalse(worker.running)


class LazyImportTest(unittest.TestCase):
    def test_importing_does_not_load_heavy_packages(self):
        code = (
            "import sys, voice_assistant.__main__\n"
            "heavy = {'numpy', 'sounddevice', 'soundfile', 'openwakeword', 'faster_whisper',"
            " 'edge_tts', 'pystray', 'PIL'}\n"
            "sys.exit(', '.join(heavy & set(sys.modules)) or 0)"
        )
        result = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True)
        self.assertEqual(result.returncode, 0, result.stderr)


if __name__ == "__main__":
    unittest.main()
