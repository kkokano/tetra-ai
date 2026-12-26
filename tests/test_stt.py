import threading
import time
import unittest
from unittest.mock import Mock, patch

from tetra_ai.config import SttConfig
from tetra_ai.stt import SpeechToText, SttError


def make_stt(seconds=0.0, **config):
    """モデルの代わりに、読み込みに seconds 秒かかり、いつも「はい」と聞き取る部品を入れる。"""
    stt = SpeechToText(SttConfig(**config))
    stt.models = []

    def load_model(device, model, compute_type):
        time.sleep(seconds)
        stt._model = Mock()
        stt._model.transcribe.side_effect = lambda *_, **__: ([Mock(text="はい")], None)
        stt.models.append(stt._model)

    stt._load_model = Mock(side_effect=load_model)
    return stt


class SttTest(unittest.TestCase):
    def test_prepare_does_not_load_model(self):
        stt = make_stt(device="cpu")
        with patch("faster_whisper.utils.download_model") as download:
            stt.prepare()
        download.assert_called_once_with("small")
        stt._load_model.assert_not_called()

    def test_loads_behind_and_transcription_waits_for_it(self):
        stt = make_stt(seconds=0.2)
        self.addCleanup(stt.release)
        start = time.monotonic()
        stt.load_later()
        self.assertLess(time.monotonic() - start, 0.1)  # 録音を待たせない
        time.sleep(0.05)
        self.assertEqual(stt.transcribe(None), "はい")
        stt._load_model.assert_called_once()  # 2つ載せない

    def test_release_unloads_and_next_use_loads_again(self):
        stt = make_stt()
        self.addCleanup(stt.release)
        stt.transcribe(None)
        stt.release()
        stt.models[0].model.unload_model.assert_called_once()
        self.assertIsNone(stt._model)
        self.assertEqual(stt.transcribe_call(None, "テトラ"), "はい")
        self.assertEqual(len(stt.models), 2)

    def test_released_when_not_used_for_a_while(self):
        stt = make_stt(release_minutes=0.3 / 60)
        stt.transcribe(None)
        time.sleep(0.2)
        stt.transcribe(None)  # 使うたびに数え直す
        time.sleep(0.2)
        self.assertIsNotNone(stt._model)
        time.sleep(0.3)
        self.assertIsNone(stt._model)

    def test_failure_behind_is_told_when_transcribing(self):
        stt = make_stt(device="cpu")
        self.addCleanup(stt.release)
        stt._load_model.side_effect = OSError("x")
        failed = []
        with patch("threading.excepthook", failed.append):
            stt.load_later()
            for thread in threading.enumerate():
                if thread.name.endswith("(run)"):
                    thread.join(5)
        self.assertEqual(failed, [])
        with self.assertRaises(SttError):
            stt.transcribe(None)


if __name__ == "__main__":
    unittest.main()
