#!/usr/bin/env bash
# Edge deployment setup for Raspberry Pi 4B (8 GB RAM, 64-bit aarch64 OS).
# Sets up swap safety, llama.cpp ARM64 server, Node/forma-3d, and Orvima + Bhaasm directories.
set -euo pipefail

if [[ "$(uname -m)" != "aarch64" ]]; then
  echo "ERROR: Expected 64-bit ARM OS (aarch64), got $(uname -m)."
  echo "Flash Raspberry Pi OS (64-bit) first for full 8 GB RAM & fast GGUF inference."
  exit 1
fi

echo "==> Updating apt and installing build/runtime dependencies..."
sudo apt-get update -y
sudo apt-get install -y git cmake build-essential python3-venv python3-pip curl tmux

# Ensure zram/swap headroom for model loading safety
if ! swapon --show | grep -q '/swapfile'; then
  echo "==> Creating 2G fallback swapfile..."
  sudo fallocate -l 2G /swapfile || sudo dd if=/dev/zero of=/swapfile bs=1M count=2048
  sudo chmod 600 /swapfile
  sudo mkswap /swapfile
  sudo swapon /swapfile
  echo '/swapfile none swap sw 0 0' | sudo tee -a /etc/fstab >/dev/null
fi

# Install Node.js + npm if missing (needed for forma-3d WASM + MCP)
if ! command -v node >/dev/null 2>&1 || ! command -v npm >/dev/null 2>&1; then
  echo "==> Installing Node.js and npm from apt..."
  sudo apt-get install -y nodejs npm || {
    curl -fsSL https://deb.nodesource.com/setup_20.x | sudo -E bash -
    sudo apt-get install -y nodejs
  }
fi

echo "==> Installing forma-3d globally..."
sudo npm install -g forma-3d

mkdir -p "$HOME/orvima-edge/models" "$HOME/orvima-edge/repos"

# Build llama.cpp for ARM64 CPU (NEON/dotprod)
if [[ ! -x "$HOME/orvima-edge/llama.cpp/build/bin/llama-server" ]]; then
  echo "==> Building llama.cpp (ARM64 CPU)..."
  git clone --depth 1 https://github.com/ggml-org/llama.cpp.git "$HOME/orvima-edge/llama.cpp"
  cmake -S "$HOME/orvima-edge/llama.cpp" -B "$HOME/orvima-edge/llama.cpp/build" -DGGML_NATIVE=ON
  cmake --build "$HOME/orvima-edge/llama.cpp/build" --target llama-server llama-cli -j"$(nproc)"
fi

# Clone orvima & bhaasm-transformer
if [[ ! -d "$HOME/orvima-edge/repos/orvima" ]]; then
  git clone https://github.com/Sachitt-AV-08/orvima.git "$HOME/orvima-edge/repos/orvima"
fi
if [[ ! -d "$HOME/orvima-edge/repos/bhaasm-transformer" ]]; then
  git clone https://github.com/Sachitt-AV-08/bhaasm-transformer.git "$HOME/orvima-edge/repos/bhaasm-transformer"
fi

echo "==> Creating edge Python venv..."
python3 -m venv "$HOME/orvima-edge/venv"
"$HOME/orvima-edge/venv/bin/pip" install --upgrade pip
"$HOME/orvima-edge/venv/bin/pip" install -e "$HOME/orvima-edge/repos/orvima"
"$HOME/orvima-edge/venv/bin/pip" install --no-deps -e "$HOME/orvima-edge/repos/bhaasm-transformer"

echo ""
echo "Pi 4B edge node ready!"
echo "Next:"
echo "  1. Copy your GGUF model from Windows PC:"
echo "     scp bhaasm-v2-q4_k_m.gguf $(whoami)@$(hostname -I | awk '{print $1}'):~/orvima-edge/models/"
echo "  2. Start Bhaasm server:"
echo "     ~/orvima-edge/llama.cpp/build/bin/llama-server -m ~/orvima-edge/models/bhaasm-v2-q4_k_m.gguf --host 0.0.0.0 --port 8765 -c 4096 -t 4"
echo "  3. Start Orvima pointing at local Bhaasm:"
echo "     ORVIMA_BHAASM_URL=http://127.0.0.1:8765/v1 ~/orvima-edge/venv/bin/orvima serve --host 0.0.0.0 --port 8301"
