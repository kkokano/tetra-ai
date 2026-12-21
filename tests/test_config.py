import contextlib
import dataclasses
import io
import tempfile
import tomllib
import unittest
from pathlib import Path
from unittest.mock import patch

from voice_assistant.__main__ import main
from voice_assistant.config import (
    DEFAULT_CONFIG_PATHS,
    Config,
    ConfigError,
    config_from_dict,
    find_config_file,
    load_config,
)

EXAMPLE = Path(__file__).parent.parent / "config.example.toml"


class ConfigTest(unittest.TestCase):
    def load(self, content: str, encoding: str = "utf-8") -> Config:
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "config.toml"
            path.write_text(content, encoding=encoding)
            return load_config(path)

    def test_overrides_only_written_items(self):
        config = self.load('[ollama]\nmodel = "qwen3:8b"\ntimeout_seconds = 30\n')
        self.assertEqual(config.wakeword.model, "hey_tetra")  # 書いていない項目はデフォルト値
        self.assertIn("てとら", config.wakeword.confirm_words)
        self.assertEqual(config.ollama.model, "qwen3:8b")
        self.assertEqual(config.ollama.timeout_seconds, 30.0)
        self.assertEqual(config.ollama.url, "http://localhost:11434")
        self.assertEqual(config.tts.edge_voice, "ja-JP-NanamiNeural")

    def test_accepts_bom(self):
        config = self.load('[assistant]\nname = "テスト"\n', encoding="utf-8-sig")
        self.assertEqual(config.assistant.name, "テスト")

    def test_device_accepts_number_and_name(self):
        config = self.load('[audio]\ninput_device = 3\noutput_device = "USB"\n')
        self.assertEqual((config.audio.input_device, config.audio.output_device), (3, "USB"))

    def test_invalid_values_raise(self):
        for content in (
            '[ollama]\nmax_tool_rounds = "5"\n',
            "[audio]\nbeep = 1\n",
            "[audio]\nmax_seconds = 0\n",
            '[tts]\nengine = "unknown"\n',
            "[tools]\nnews_feeds = [1]\n",
            "ollama = 1\n",
            "[ollama\n",
        ):
            with self.subTest(content), self.assertRaises(ConfigError):
                self.load(content)

    def test_threshold_ranges(self):
        for section, key, valid, invalid in (
            ("wakeword", "threshold", (0.01, 1), (0, -0.1, 1.5, float("nan"))),
            ("audio", "silence_threshold", (0, 1), (-0.1, 1.5, float("nan"))),
        ):
            for value in valid:
                with self.subTest(key=key, value=value):
                    config = config_from_dict({section: {key: value}})
                    self.assertEqual(getattr(getattr(config, section), key), value)
            for value in invalid:
                with self.subTest(key=key, value=value), self.assertRaises(ConfigError):
                    config_from_dict({section: {key: value}})

    def test_search_order_and_startup_message(self):
        with tempfile.TemporaryDirectory() as folder:
            current = Path(folder).resolve() / "current.toml"
            repository = Path(folder).resolve() / "repository.toml"
            with (
                patch("voice_assistant.config.DEFAULT_CONFIG_PATHS", (current, repository)),
                patch("voice_assistant.__main__.Assistant"),
            ):

                def start() -> str:
                    out = io.StringIO()
                    with contextlib.redirect_stdout(out):
                        self.assertEqual(main(["--text"]), 0)
                    return out.getvalue()

                self.assertIsNone(find_config_file())
                self.assertEqual(load_config(), Config())
                out = start()
                self.assertIn("設定ファイル: デフォルト設定", out)
                self.assertIn("TTSエンジン: edge-tts", out)

                repository.write_text('[tts]\nengine = "voicevox"\n', encoding="utf-8")
                self.assertEqual(load_config().tts.engine, "voicevox")
                out = start()
                self.assertIn(f"設定ファイル: {repository}", out)
                self.assertIn("TTSエンジン: voicevox", out)

                current.write_text('[tts]\nengine = "edge-tts"\n', encoding="utf-8")
                self.assertEqual(find_config_file(), current)
                self.assertEqual(load_config().tts.engine, "edge-tts")

    def test_default_search_paths(self):
        self.assertEqual(
            DEFAULT_CONFIG_PATHS,
            (Path("config.toml"), EXAMPLE.resolve().parent / "config.toml"),
        )

    def test_missing_explicit_file_raises(self):
        with self.assertRaises(ConfigError):
            load_config("存在しない.toml")

    def test_unknown_items_are_ignored_with_warning(self):
        stderr = io.StringIO()
        with contextlib.redirect_stderr(stderr):
            config = config_from_dict({"nazo": {}, "stt": {"typo": 1}})
        self.assertEqual(config, Config())
        self.assertIn("stt.typo", stderr.getvalue())

    def test_example_matches_defaults_and_covers_all_items(self):
        text = EXAMPLE.read_text(encoding="utf-8")
        data = tomllib.loads(text)
        self.assertEqual(config_from_dict(data), Config())
        for section in dataclasses.fields(Config):
            for item in dataclasses.fields(getattr(Config(), section.name)):
                with self.subTest(f"{section.name}.{item.name}"):
                    if item.name == "system_prompt":  # 例ではコメントにしてある
                        self.assertIn("# system_prompt", text)
                    else:
                        self.assertIn(item.name, data[section.name])


if __name__ == "__main__":
    unittest.main()
