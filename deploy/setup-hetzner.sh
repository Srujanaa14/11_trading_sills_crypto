#!/usr/bin/env bash
# One-time server bootstrap for Bot2 on Hetzner Cloud (Ubuntu 22.04/24.04).
#
# Run ON the server, as the user you will SSH in as (default: root):
#   sudo bash deploy/setup-hetzner.sh [git-branch]
#
# Example:
#   sudo bash deploy/setup-hetzner.sh ScannerUpdate
#
# It is idempotent — safe to re-run. It does NOT touch API keys: put them in
# <repo>/.env on the server (see deploy/env.example), never commit that file.
set -euo pipefail

BRANCH="${1:-ScannerUpdate}"
REPO_URL="https://github.com/Srujanaa14/11_trading_sills_crypto.git"
SERVICE_USER="${SUDO_USER:-$(id -un)}"
if [ "$SERVICE_USER" = "root" ]; then
  echo ">> root login detected: creating dedicated 'algobot' service user..."
  id -u algobot >/dev/null 2>&1 || useradd -m -s /bin/bash algobot
  SERVICE_USER="algobot"
fi
APP_DIR="/home/${SERVICE_USER}/11_trading_sills_crypto"
echo ">> Service user: ${SERVICE_USER} | app dir: ${APP_DIR} | branch: ${BRANCH}"

echo ">> Installing system packages (python3, venv, git)..."
export DEBIAN_FRONTEND=noninteractive
apt-get update -qq
apt-get install -y -qq python3 python3-venv python3-pip git >/dev/null

if [ -d "${APP_DIR}/.git" ]; then
  echo ">> Repo exists — fetching ${BRANCH}..."
  sudo -u "$SERVICE_USER" git -C "$APP_DIR" fetch origin
  sudo -u "$SERVICE_USER" git -C "$APP_DIR" reset --hard "origin/${BRANCH}"
else
  echo ">> Cloning repo..."
  sudo -u "$SERVICE_USER" git clone -b "$BRANCH" "$REPO_URL" "$APP_DIR"
fi

echo ">> Creating venv + installing dependencies..."
if [ ! -d "${APP_DIR}/venv" ]; then
  sudo -u "$SERVICE_USER" python3 -m venv "${APP_DIR}/venv"
fi
sudo -u "$SERVICE_USER" "${APP_DIR}/venv/bin/pip" install --quiet --upgrade pip
sudo -u "$SERVICE_USER" "${APP_DIR}/venv/bin/pip" install --quiet -r "${APP_DIR}/requirements.txt"

mkdir -p "${APP_DIR}/logs" "${APP_DIR}/snapshots" "${APP_DIR}/data/cache"
chown -R "${SERVICE_USER}:${SERVICE_USER}" "${APP_DIR}"

if [ ! -f "${APP_DIR}/.env" ]; then
  cp "${APP_DIR}/deploy/env.example" "${APP_DIR}/.env"
  chmod 600 "${APP_DIR}/.env"
  chown "${SERVICE_USER}:${SERVICE_USER}" "${APP_DIR}/.env"
  echo ">> Created .env from template — edit it on the server with real keys:"
  echo "     nano ${APP_DIR}/.env"
fi

echo ">> Installing systemd unit algo-bot.service..."
sed -e "s|User=algobot|User=${SERVICE_USER}|" \
    -e "s|/home/algobot/|/home/${SERVICE_USER}/|g" \
    "${APP_DIR}/deploy/algo-bot.service" > /etc/systemd/system/algo-bot.service
systemctl daemon-reload
systemctl enable algo-bot >/dev/null 2>&1 || true

echo ">> (Re)starting bot..."
systemctl restart algo-bot
sleep 5
systemctl is-active algo-bot || true
echo "--- last 30 log lines ---"
journalctl -u algo-bot -n 30 --no-pager || true
echo ">> Done. Logs: journalctl -u algo-bot -f   |   file: ${APP_DIR}/logs/algobot.log"
