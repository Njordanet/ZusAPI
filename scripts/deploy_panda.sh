#!/usr/bin/env bash
set -euo pipefail

PANDA_HOST="${PANDA_HOST:-panda}"
REMOTE_DIR="~/zus-api"
SKIP_SNAPSHOT=0

for arg in "$@"; do
  case "${arg}" in
    --skip-snapshot)
      SKIP_SNAPSHOT=1
      ;;
    *)
      echo "Unknown option: ${arg}" >&2
      echo "Usage: $0 [--skip-snapshot]" >&2
      exit 2
      ;;
  esac
done

echo "⚡️ Deploying ZüsAPI to ${PANDA_HOST}:${REMOTE_DIR}..."

# 1. Ensure remote directory exists
ssh "${PANDA_HOST}" "mkdir -p ${REMOTE_DIR} ${REMOTE_DIR}/secrets"

# 1b. Pre-deploy rollback snapshot (code, live container image tag, and DB dump)
if [ "${SKIP_SNAPSHOT}" -eq 0 ]; then
  echo "🛡️ Creating pre-deploy rollback snapshot on ${PANDA_HOST}..."
  ssh "${PANDA_HOST}" 'bash -s' << 'SNAP_EOF'
set -euo pipefail
REMOTE_APP="${HOME}/zus-api"
ROLLBACK_DIR="${HOME}/zus-api-rollback-prev"
if [ -f "${REMOTE_APP}/docker-compose.yml" ]; then
  SNAP_STAMP=$(date -u +"%Y%m%d_%H%M%SZ")
  if [ -x "${REMOTE_APP}/scripts/backup_databases.sh" ] && [ -n "$(docker ps -q --filter name='^zus-db$')" ]; then
    echo "📦 Running pre-deploy database backup..."
    bash "${REMOTE_APP}/scripts/backup_databases.sh"
  else
    echo "ℹ️ Skipping pre-deploy DB dump (zus-db not running or backup script not yet installed)."
  fi

  LIVE_IMG_ID=$(docker inspect --format='{{.Image}}' zus-api 2>/dev/null || true)
  if [ -n "${LIVE_IMG_ID}" ]; then
    docker tag "${LIVE_IMG_ID}" zus-api-zus-api:rollback-prev
    docker tag "${LIVE_IMG_ID}" "zus-api-zus-api:rollback-${SNAP_STAMP}"
    echo "🏷️ Tagged live image ${LIVE_IMG_ID} -> zus-api-zus-api:rollback-prev & rollback-${SNAP_STAMP}"
  fi

  mkdir -p "${ROLLBACK_DIR}"
  rsync -a --delete \
    --exclude '.env' \
    --exclude 'data' \
    --exclude 'secrets' \
    --exclude '__pycache__' \
    --exclude '.pytest_cache' \
    "${REMOTE_APP}/" "${ROLLBACK_DIR}/"
  echo "✅ Snapshotted ${REMOTE_APP} -> ${ROLLBACK_DIR}"
else
  echo "ℹ️ Initial deployment detected; no prior installation to snapshot."
fi
SNAP_EOF
else
  echo "⚠️ Skipping pre-deploy snapshot (--skip-snapshot specified)."
fi

# 2. Sync codebase
rsync -avz --delete \
  --exclude '__pycache__' \
  --exclude '*.pyc' \
  --exclude '.git' \
  --exclude '.pytest_cache' \
  --exclude 'venv' \
  --exclude '.venv' \
  --exclude '.env' \
  --exclude 'data' \
  --exclude 'secrets' \
  ./ "${PANDA_HOST}:${REMOTE_DIR}/"

# 3. Build & start docker compose
ssh "${PANDA_HOST}" "cd ${REMOTE_DIR} && docker compose up -d --build"

# 4. Configure systemd --user boot service, watchdog, and nightly backup timer
echo "⚡️ Configuring systemd --user boot persistence, watchdog, and nightly backup timer on ${PANDA_HOST}..."
ssh "${PANDA_HOST}" "mkdir -p ~/.config/systemd/user && chmod +x ${REMOTE_DIR}/scripts/*.sh ${REMOTE_DIR}/scripts/*.py 2>/dev/null || true

cat << 'EOF' > ~/.config/systemd/user/zus-stack.service
[Unit]
Description=ZüsAPI & PostGIS Telemetry Stack (Docker Compose)
Wants=network-online.target
After=network-online.target

[Service]
Type=oneshot
RemainAfterExit=yes
WorkingDirectory=%h/zus-api
ExecStart=/usr/bin/docker compose up -d
ExecReload=/usr/bin/docker compose up -d

[Install]
WantedBy=default.target
EOF

cat << 'EOF' > ~/.config/systemd/user/zus-watchdog.service
[Unit]
Description=ZüsAPI Health Watchdog & Offline Backfill Trigger
After=network-online.target

[Service]
Type=oneshot
WorkingDirectory=%h/zus-api
ExecStart=/bin/bash -c 'if ! curl -fsS --max-time 5 http://127.0.0.1:8000/api/v1/health >/dev/null 2>&1; then /usr/bin/docker compose up -d && sleep 6 && curl -fsS -X POST \"http://127.0.0.1:8000/api/v1/radar/backfill?lookback_hours=24\" >/dev/null 2>&1 || true; fi'
EOF

cat << 'EOF' > ~/.config/systemd/user/zus-watchdog.timer
[Unit]
Description=Run ZüsAPI Watchdog every 2 minutes and on boot

[Timer]
OnBootSec=45s
OnUnitActiveSec=2min
Persistent=true

[Install]
WantedBy=timers.target
EOF

cat << 'EOF' > ~/.config/systemd/user/zus-backup.service
[Unit]
Description=ZüsAPI Nightly Database & State Backup
Wants=network-online.target
After=network-online.target

[Service]
Type=oneshot
WorkingDirectory=%h/zus-api
ExecStart=/bin/bash %h/zus-api/scripts/backup_databases.sh
EOF

cat << 'EOF' > ~/.config/systemd/user/zus-backup.timer
[Unit]
Description=Run ZüsAPI Database Backup Nightly at 03:15 UTC

[Timer]
OnCalendar=*-*-* 03:15:00
RandomizedDelaySec=10m
Persistent=true

[Install]
WantedBy=timers.target
EOF

systemctl --user daemon-reload
systemctl --user enable --now zus-stack.service zus-watchdog.timer zus-backup.timer
"

# 5. Check status
echo "⚡️ Checking container & systemd status..."
ssh "${PANDA_HOST}" "cd ${REMOTE_DIR} && docker compose ps && systemctl --user is-active zus-stack.service zus-watchdog.timer zus-backup.timer"

echo "⚡️ Verifying health endpoint & triggering initial backfill check..."
ssh "${PANDA_HOST}" "curl -s http://localhost:8000/api/v1/health | grep healthy && curl -s -X POST 'http://localhost:8000/api/v1/radar/backfill?lookback_hours=24' && echo '' && echo '✅ ZüsAPI is UP, HEALTHY, and PERSISTENT!'"
