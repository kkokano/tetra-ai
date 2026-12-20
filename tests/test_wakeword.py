import threading
import unittest
from unittest.mock import Mock

import numpy as np

from voice_assistant.config import WakewordConfig
from voice_assistant.wakeword import CONFIRM_BLOCKS, SETTLE_BLOCKS, WakewordDetector


def make_detector(scores, transcribe=None, **config):
    """モデルの代わりに、決まったスコアを順に返す検出器と、その長さのマイク音声を作る。"""
    detector = WakewordDetector(WakewordConfig(**config), transcribe)
    detector._model = Mock()
    detector._model.predict.side_effect = [{"model": score} for score in scores]
    audio = Mock()
    audio.microphone_blocks.return_value = (np.full(1280, 100, "int16") for _ in scores)
    return detector, audio


class WakewordTest(unittest.TestCase):
    def test_returns_at_once_without_confirm_words(self):
        transcribe = Mock()
        detector, audio = make_detector([0.1, 0.9, 0.1], transcribe)
        self.assertTrue(detector.wait(audio, threading.Event()))
        self.assertEqual(detector._model.predict.call_count, 2)
        transcribe.assert_not_called()

    def test_confirms_only_after_model_reacts(self):
        transcribe = Mock(return_value="ヘイ、むぎ。")
        scores = [0.0] * 40 + [0.4] + [0.0] * 20
        detector, audio = make_detector(
            scores, transcribe, threshold=0.2, confirm_words=["むぎ", "麦"], confirm_hint="ヘイ、むぎ。"
        )
        self.assertTrue(detector.wait(audio, threading.Event()))
        transcribe.assert_called_once()
        samples, hint = transcribe.call_args.args
        self.assertEqual(len(samples), CONFIRM_BLOCKS * 1280)
        self.assertEqual(hint, "ヘイ、むぎ。")
        self.assertEqual(detector._model.predict.call_count, 41 + SETTLE_BLOCKS)

    def test_ignores_other_words_and_keeps_waiting(self):
        transcribe = Mock(side_effect=["平日は無理", "ヘイムぎ"])
        scores = [0.9] + [0.0] * 20 + [0.9] + [0.0] * 20
        detector, audio = make_detector(scores, transcribe, confirm_words=["むぎ", "麦"])
        self.assertTrue(detector.wait(audio, threading.Event()))
        self.assertEqual(transcribe.call_count, 2)

    def test_silence_is_never_transcribed(self):
        transcribe = Mock()
        detector, audio = make_detector([0.0] * 50, transcribe, confirm_words=["むぎ"])
        self.assertFalse(detector.wait(audio, threading.Event()))
        transcribe.assert_not_called()


if __name__ == "__main__":
    unittest.main()
