#!/bin/bash
# WSL（Ubuntu）に「テトラ」を入れる。途中で止まっても、もう一度実行すれば続きから進む。
#   bash wsl/setup.sh
#   MODEL=qwen3:8b bash wsl/setup.sh   別のモデルを使うとき
set -euo pipefail
cd "$(dirname "$(readlink -f "$0")")/.."

OLLAMA_VERSION=v0.40.24  # 動作を確認した版
step() { printf '\n== %s\n' "$1"; }

if ! grep -qi microsoft /proc/version || [ "$(uname -m)" != x86_64 ]; then
  echo "WSL2のUbuntu（64ビットのIntel・AMD）で実行してください。" >&2
  exit 1
fi

step "1/6 音声用のライブラリを入れます（Ubuntuのパスワードを聞かれます）"
sudo apt-get update -q
sudo apt-get install -y -q curl zstd libportaudio2 libasound2-plugins

step "2/6 uv を用意します"
export PATH="$HOME/.local/bin:$PATH"
command -v uv > /dev/null || curl -LsSf https://astral.sh/uv/install.sh | sh
uv --version

step "3/6 Pythonと必要な部品を入れます（約3GB）"
if nvidia-smi > /dev/null 2>&1; then
  uv sync --extra cuda
else
  echo "NVIDIAのGPUが見つかりません。CPUで動かしますが、返事はとても遅くなります。"
  uv sync
fi

step "4/6 AIを動かすOllamaを入れます"
if [ ! -x ~/.local/ollama/bin/ollama ]; then
  work=$(mktemp -d)
  trap 'rm -rf "$work"' EXIT
  curl -fL --retry 3 -o "$work/ollama.tar.zst" \
    "https://github.com/ollama/ollama/releases/download/$OLLAMA_VERSION/ollama-linux-amd64.tar.zst"
  mkdir "$work/ollama"
  tar --zstd -xf "$work/ollama.tar.zst" -C "$work/ollama"
  mkdir -p ~/.local
  rm -rf ~/.local/ollama
  mv "$work/ollama" ~/.local/ollama
fi

step "5/6 設定ファイルと tetra コマンドを作ります"
if [ ! -f config.toml ]; then
  cat > config.toml <<TOML
# WSL用の設定。書いていない項目はデフォルト値になる（config.example.toml を参照）
[ollama]
url = "http://127.0.0.1:11435"
model = "${MODEL:-gemma4:12b-it-qat}"

[tray]
# WSLではWindowsのタスクトレイに出せない
enabled = false
TOML
fi
mkdir -p ~/.local/bin
ln -sfn "$PWD/wsl/tetra" ~/.local/bin/tetra

step "6/6 AIのモデルを取得します（約7GB）"
model=$(.venv/bin/python -c 'from tetra_ai.config import load_config; print(load_config().ollama.model)')
if [ -n "${MODEL:-}" ] && [ "$MODEL" != "$model" ]; then
  echo "config.toml では $model を使う設定になっています。替えるときは、config.toml の model を $MODEL に書き換えて、もう一度実行してください。"
fi
~/.local/bin/tetra ollama pull "$model"

cat <<'END'

準備ができました。ターミナルを一度閉じて開き直してから、次の順に試してください。
  tetra --text          文字で話す
  tetra --chat          ブラウザの画面で、文字で話す
  tetra --no-wake       Enterキーを押して、声で話す
  tetra                 「ヘイ、テトラ」と呼びかけて話す
  tetra autostart on    Windowsにサインインしたら自動で待ち受ける
END
