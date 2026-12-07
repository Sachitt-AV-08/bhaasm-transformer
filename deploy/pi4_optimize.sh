#!/usr/bin/env bash
# Persistent Raspberry Pi 4B (8 GB) edge optimizations for Bhaasm + Orvima + Forma.
set -euo pipefail

echo "==> 1. Tuning kernel VM/swap parameters (keep model weights in RAM, spare SD card)..."
sudo tee /etc/sysctl.d/99-orvima-edge.conf >/dev/null <<'EOF'
vm.swappiness=10
vm.vfs_cache_pressure=50
vm.dirty_background_ratio=5
vm.dirty_ratio=10
EOF
sudo /sbin/sysctl --system >/dev/null

echo "==> 2. Disabling Wi-Fi power save for low-latency LAN inference & SSH..."
sudo mkdir -p /etc/NetworkManager/conf.d
sudo tee /etc/NetworkManager/conf.d/99-wifi-powersave-off.conf >/dev/null <<'EOF'
[connection]
wifi.powersave = 2
EOF
if /sbin/iw dev wlan0 info >/dev/null 2>&1; then
  sudo /sbin/iw dev wlan0 set power_save off || true
fi

echo "==> 3. Setting CPU governor to performance (1.8 GHz) persistently..."
sudo tee /etc/systemd/system/orvima-governor.service >/dev/null <<'EOF'
[Unit]
Description=Set CPU scaling governor to performance for edge AI inference
After=multi-user.target

[Service]
Type=oneshot
ExecStart=/bin/sh -c 'for g in /sys/devices/system/cpu/cpu*/cpufreq/scaling_governor; do echo performance > "$g"; done'
RemainAfterExit=yes

[Install]
WantedBy=multi-user.target
EOF
sudo systemctl daemon-reload
sudo systemctl enable --now orvima-governor.service

echo "==> 4. Installing persistent bhaasm.service (llama-server with mlock + Q8_0 KV cache)..."
tmux kill-session -t bhaasm 2>/dev/null || true

if [ -f "$HOME/orvima-edge/models/bhaasm-v2-q4_k_m.gguf" ]; then
  MODEL_PATH="$HOME/orvima-edge/models/bhaasm-v2-q4_k_m.gguf"
else
  MODEL_PATH="$HOME/orvima-edge/models/bhaasm-karna-q4_k_m.gguf"
fi
LLAMA_BIN="$HOME/orvima-edge/llama.cpp/build/bin/llama-server"

sudo tee /etc/systemd/system/bhaasm.service >/dev/null <<EOF
[Unit]
Description=Bhaasm Edge Inference Server (llama.cpp)
After=network-online.target orvima-governor.service
Wants=network-online.target

[Service]
User=$(whoami)
WorkingDirectory=$HOME/orvima-edge
LimitMEMLOCK=infinity
ExecStart=$LLAMA_BIN -m $MODEL_PATH --host 0.0.0.0 --port 8765 -c 4096 -t 4 --threads-batch 4 -fa on -ctk q8_0 -ctv q8_0 --mlock
Restart=always
RestartSec=3

[Install]
WantedBy=multi-user.target
EOF

sudo systemctl daemon-reload
sudo systemctl enable bhaasm.service
sudo systemctl restart bhaasm.service

sleep 5
systemctl is-active bhaasm.service orvima-governor.service
