#!/bin/bash
# Startup script of the search VM (A2). GCE runs it as root at every boot; every
# step is idempotent, so a reboot only re-checks and the service (enabled in
# systemd) comes back by itself.
#   1. venv with the staff package list (+ what the engine imports)
#   2. data: gs://ir-course-6503-data/final/ -> /home/eitankri/data (once; the
#      marker file .complete is written only after a full copy)
#   3. systemd unit ir-search: runs search_frontend.py on :8080, restarts on
#      failure and after reboot. Code is pushed by deploy/deploy.sh push.
set -euo pipefail

APP_USER="eitankri"
APP_HOME="/home/${APP_USER}"
VENV_DIR="${APP_HOME}/venv"
APP_DIR="${APP_HOME}/app"
DATA_DIR="${APP_HOME}/data"
DATA_GCS="gs://ir-course-6503-data/final"

id -u "${APP_USER}" >/dev/null 2>&1 || useradd -m -s /bin/bash "${APP_USER}"
mkdir -p "${APP_DIR}" "${DATA_DIR}"
chown "${APP_USER}:${APP_USER}" "${APP_DIR}" "${DATA_DIR}"

# 1. venv
if [ ! -x "${VENV_DIR}/bin/python" ] || ! "${VENV_DIR}/bin/python" -c 'import flask, numpy, nltk' 2>/dev/null; then
  apt-get update
  apt-get install -y python3-venv python3-pip
  sudo -u "${APP_USER}" bash -lc "
    python3 -m venv '${VENV_DIR}'
    '${VENV_DIR}/bin/pip' install --upgrade pip
    '${VENV_DIR}/bin/pip' install 'Flask==2.0.2' 'Werkzeug==2.3.8' 'flask-restful==0.3.9' \
      'nltk==3.6.3' 'pandas' 'google-cloud-storage' 'numpy>=1.23.2,<3'
  "
fi

# 2. data (parallel copy; rerun after a partial copy resumes, since rsync skips
# files already there)
if [ ! -f "${DATA_DIR}/.complete" ]; then
  sudo -u "${APP_USER}" gcloud storage rsync -r "${DATA_GCS}" "${DATA_DIR}"
  sudo -u "${APP_USER}" touch "${DATA_DIR}/.complete"
fi

# 3. service
cat > /etc/systemd/system/ir-search.service <<EOF
[Unit]
Description=IR final project search frontend
After=network-online.target
Wants=network-online.target

[Service]
User=${APP_USER}
WorkingDirectory=${APP_DIR}
Environment=IR_DATA_DIR=${DATA_DIR}
Environment=IR_PREFETCH=1
Environment=PYTHONUNBUFFERED=1
ExecStart=${VENV_DIR}/bin/python ${APP_DIR}/search_frontend.py
Restart=always
RestartSec=5
StandardOutput=append:${APP_HOME}/frontend.log
StandardError=append:${APP_HOME}/frontend.log

[Install]
WantedBy=multi-user.target
EOF
systemctl daemon-reload
systemctl enable ir-search
if [ -f "${APP_DIR}/search_frontend.py" ]; then
  systemctl restart ir-search
fi
echo "vm_startup.sh done"
