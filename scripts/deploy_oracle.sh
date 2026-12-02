#!/usr/bin/env bash
# ============================================================================
# Gravity One-Click Oracle Cloud VM Installer (Ubuntu / Debian / Oracle Linux)
# Handles: 2GB Swap (for 1GB Micro VMs) + Docker + OS Firewall(:8000) + Launch
# ============================================================================
set -euo pipefail

APP_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$APP_DIR"

echo "============================================================"
echo " [Gravity] Starting Oracle Cloud 24/7 Server Setup..."
echo "============================================================"

# 1. Ensure 2GB Swap exists on low-RAM instances (e.g. OCI AMD 1GB Micro)
TOTAL_MEM_MB=$(awk '/MemTotal/ {print int($2/1024)}' /proc/meminfo)
SWAP_TOTAL_MB=$(awk '/SwapTotal/ {print int($2/1024)}' /proc/meminfo)
if [ "$TOTAL_MEM_MB" -lt 3500 ] && [ "$SWAP_TOTAL_MB" -lt 1024 ]; then
    echo "[1/5] Low RAM (${TOTAL_MEM_MB}MB) detected. Creating 2GB swapfile for model training..."
    if [ ! -f /swapfile ]; then
        sudo fallocate -l 2G /swapfile || sudo dd if=/dev/zero of=/swapfile bs=1M count=2048
        sudo chmod 600 /swapfile
        sudo mkswap /swapfile
        sudo swapon /swapfile
        if ! grep -q '/swapfile' /etc/fstab; then
            echo '/swapfile none swap sw 0 0' | sudo tee -a /etc/fstab >/dev/null
        fi
    fi
else
    echo "[1/5] Memory check OK (RAM: ${TOTAL_MEM_MB}MB, Swap: ${SWAP_TOTAL_MB}MB)."
fi

# 2. Install Docker & Docker Compose plugin if not installed
if ! command -v docker >/dev/null 2>&1; then
    echo "[2/5] Installing Docker Engine & Compose..."
    curl -fsSL https://get.docker.com | sudo sh
    sudo systemctl enable --now docker
else
    echo "[2/5] Docker is already installed."
    sudo systemctl start docker || true
fi

# 3. Initialize .env with auto-generated Dashboard Password if missing
if [ ! -f .env ]; then
    echo "[3/5] Creating .env with auto-generated dashboard password..."
    cp .env.example .env
    RAND_PASS="grav-$(tr -dc 'A-Za-z0-9' </dev/urandom | head -c 10 || date +%s)"
    sed -i "s/^GRAVITY_DASHBOARD_HOST=.*/GRAVITY_DASHBOARD_HOST=0.0.0.0/" .env
    sed -i "s/^GRAVITY_DASHBOARD_PASSWORD=.*/GRAVITY_DASHBOARD_PASSWORD=${RAND_PASS}/" .env
    echo "GRAVITY_MODE=paper" >> .env
    echo "GRAVITY_CONFIG=configs/upbit_4h_ensemble.yaml" >> .env
else
    echo "[3/5] Existing .env preserved."
fi

DASH_PORT=$(grep -E '^GRAVITY_DASHBOARD_PORT=' .env | cut -d= -f2 | tr -d '[:space:]')
DASH_PORT=${DASH_PORT:-8000}
DASH_USER=$(grep -E '^GRAVITY_DASHBOARD_USER=' .env | cut -d= -f2 | tr -d '[:space:]')
DASH_USER=${DASH_USER:-admin}
DASH_PASS=$(grep -E '^GRAVITY_DASHBOARD_PASSWORD=' .env | cut -d= -f2 | tr -d '[:space:]')

# 4. Open Dashboard Port in Oracle Cloud OS Firewall (iptables / firewalld / ufw)
echo "[4/5] Opening TCP port ${DASH_PORT} in OS firewall..."
if command -v firewall-cmd >/dev/null 2>&1 && sudo systemctl is-active --quiet firewalld; then
    sudo firewall-cmd --permanent --add-port="${DASH_PORT}/tcp" || true
    sudo firewall-cmd --reload || true
fi
if command -v ufw >/dev/null 2>&1 && sudo ufw status | grep -q "Status: active"; then
    sudo ufw allow "${DASH_PORT}/tcp" || true
fi
if command -v iptables >/dev/null 2>&1; then
    if ! sudo iptables -C INPUT -p tcp --dport "${DASH_PORT}" -j ACCEPT 2>/dev/null; then
        sudo iptables -I INPUT 1 -p tcp --dport "${DASH_PORT}" -j ACCEPT || true
        if command -v netfilter-persistent >/dev/null 2>&1; then
            sudo netfilter-persistent save || true
        fi
    fi
fi

# 5. Build and launch 24/7 container with restart: always
echo "[5/5] Building and starting Gravity 24/7 container..."
mkdir -p data artifacts
sudo docker compose up -d --build

PUB_IP=$(curl -fsSL --max-time 5 https://ifconfig.me || curl -fsSL --max-time 5 https://api.ipify.org || echo "<오라클_공인_IP>")

echo ""
echo "============================================================"
echo " 🎉 Gravity 24/7 Oracle Cloud 배포가 완료되었습니다!"
echo "============================================================"
echo " 📌 업비트 API에 등록할 서버 고정 IP : ${PUB_IP}"
echo " 🌱 초보자용 쉬운 대시보드 주소      : http://${PUB_IP}:${DASH_PORT}/easy"
echo " 📊 전문가용 Pro 대시보드 주소       : http://${PUB_IP}:${DASH_PORT}/"
echo " 🔐 대시보드 로그인 아이디           : ${DASH_USER}"
echo " 🔑 대시보드 로그인 비밀번호         : ${DASH_PASS:-(미설정)}"
echo "------------------------------------------------------------"
echo " ⚠️ 오라클 웹 콘솔 -> VCN -> 보안 목록(Security List)에서도"
echo "    수신 규칙(Ingress) TCP ${DASH_PORT}번 포트를 열어주세요!"
echo " 📝 실시간 로그 확인 명령: cd ~/gravity && sudo docker compose logs -f"
echo "============================================================"
