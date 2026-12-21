"""コマンドラインの入口。"""

from __future__ import annotations

import argparse
import sys
import threading
from pathlib import Path

from .assistant import Assistant
from .audio import AudioError, list_devices
from .config import Config, ConfigError, find_config_file, load_config
from .google import Google
from .ollama_client import OllamaClient
from .persona import Persona
from .store import Store
from .stt import SttError
from .tray import TrayUnavailable, run_tray
from .wakeword import WakewordError
from .weekly import Review


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="tetra-ai", description="日本語音声アシスタント「テトラ」"
    )
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--text", action="store_true", help="マイクを使わず文字で対話する（動作確認用）")
    mode.add_argument("--chat", action="store_true", help="マイクを使わず、ブラウザのチャット画面だけを開く")
    mode.add_argument("--no-wake", action="store_true", help="ウェイクワードの代わりにEnterキーで録音する")
    mode.add_argument("--list-devices", action="store_true", help="マイクとスピーカーの一覧を表示する")
    parser.add_argument("--once", action="store_true", help="1回だけ応答して終了する")
    parser.add_argument("--config", metavar="パス", help="設定ファイル（省略時は config.toml）")
    return parser


def make_assistant(config: Config) -> tuple[Assistant, Review | None]:
    """記憶を使う設定なら、本人のことを覚える部品も付ける。"""
    if not config.memory.enabled:
        return Assistant(config), None
    llm = OllamaClient(config.ollama)
    persona = Persona(Store(config.memory.folder), llm)
    return Assistant(config, llm=llm, persona=persona), Review(persona, Google(persona.store, llm))


def open_chat(assistant: Assistant, review: Review | None, stop: threading.Event) -> bool:
    """チャット画面を開く。声の会話を止めないように、開けなくても続ける。"""
    if not (assistant.config.chat.enabled and review):
        return False
    from .web import serve

    try:
        print(f"チャット画面: {serve(assistant, review, stop)}")
        return True
    except (OSError, SystemExit):  # 使用中の番号だと、werkzeugはSystemExitを出す
        print(f"[警告] チャット画面を開けません。{assistant.config.chat.port}番がほかで使われています。")
        return False


def main(argv: list[str] | None = None) -> int:
    # 出力をファイルに流したとき、cp932にない文字で落ちないようにする
    for stream in (sys.stdout, sys.stderr):
        if hasattr(stream, "reconfigure"):
            stream.reconfigure(errors="replace")

    args = build_parser().parse_args(argv)
    try:
        if args.list_devices:
            print(list_devices())
            print("\n先頭の番号か名前を config.toml の [audio] に設定できます（> は既定の入力、< は既定の出力）。")
            return 0

        config_path = args.config if args.config is not None else find_config_file()
        config = load_config(config_path)
        # 意図しない設定（特にクラウドの読み上げ）で動いていないか、起動時に確認できるようにする
        source = "デフォルト設定" if config_path is None else Path(config_path).resolve()
        print(f"設定ファイル: {source}")
        print(f"TTSエンジン: {config.tts.engine}")

        assistant, review = make_assistant(config)
        stop = threading.Event()
        if args.chat:
            if not open_chat(assistant, review, stop):
                print("チャット画面を使うには、memory.enabled と chat.enabled を true にしてください。", file=sys.stderr)
                return 1
            assistant._check_llm()
            stop.wait()  # Ctrl+Cで終わる
            return 0
        if args.text:
            assistant.run_text(once=args.once)
            return 0

        if not args.once:
            open_chat(assistant, review, stop)
        use_wakeword = not args.no_wake
        if use_wakeword and not args.once and config.tray.enabled:
            try:
                run_tray(config.assistant.name, assistant.run_voice)
                return 0
            except TrayUnavailable as e:
                print(f"[情報] タスクトレイを使えないため、通常モードで起動します: {e}")
        assistant.run_voice(stop, use_wakeword=use_wakeword, once=args.once)
        return 0
    except KeyboardInterrupt:
        print("\n終了します。")
        return 0
    except (ConfigError, AudioError, WakewordError, SttError) as e:
        print(f"[エラー] {e}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    sys.exit(main())
