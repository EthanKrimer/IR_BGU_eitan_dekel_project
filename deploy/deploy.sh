#!/bin/bash
# Search VM helper (A2), run from final_project/ on the Mac.
#   deploy/deploy.sh create [machine-type]  create the VM (costs money: ask first)
#   deploy/deploy.sh push                   copy the code, restart the service
#   deploy/deploy.sh smoke                  call all six endpoints from here
#   deploy/deploy.sh status                 service state, memory, last log lines
#   deploy/deploy.sh start | stop           start/stop the VM (stop when idle)
# The VM reuses the static IP and firewall rule made for the skeleton test, so
# the old e2-micro instance-1 must be deleted first (it holds the IP).
set -euo pipefail

PROJECT=ir-course-6503
ZONE=us-central1-c
REGION=us-central1
VM=ir-search
IP_NAME="${PROJECT}-ip"
USER_NAME=eitankri
DISK_GB=50
G="--project=${PROJECT} --zone=${ZONE}"
here="$(cd "$(dirname "$0")/.." && pwd)"

ip() { gcloud compute addresses describe "${IP_NAME}" --project=${PROJECT} --region=${REGION} --format='get(address)'; }

case "${1:-}" in
  create)
    TYPE="${2:-e2-highmem-2}"
    gcloud compute instances create ${VM} ${G} \
      --machine-type="${TYPE}" \
      --image-family=debian-12 --image-project=debian-cloud \
      --boot-disk-size=${DISK_GB}GB --boot-disk-type=pd-balanced \
      --network-interface=address="$(ip)",network-tier=PREMIUM,subnet=default \
      --metadata-from-file startup-script="${here}/deploy/vm_startup.sh" \
      --scopes=https://www.googleapis.com/auth/cloud-platform \
      --tags=http-server
    echo "watch the startup: gcloud compute instances tail-serial-port-output ${VM} ${G}"
    ;;
  push)
    tmp="$(mktemp -d)"
    tar -C "${here}" -czf "${tmp}/app.tgz" --exclude='__pycache__' search_frontend.py engine
    gcloud compute scp ${G} "${tmp}/app.tgz" "${USER_NAME}@${VM}:/tmp/app.tgz"
    gcloud compute ssh ${G} "${USER_NAME}@${VM}" --command='set -e
      rm -rf ~/app.new && mkdir ~/app.new && tar -C ~/app.new -xzf /tmp/app.tgz
      rm -rf ~/app.old && { [ -d ~/app ] && mv ~/app ~/app.old || true; } && mv ~/app.new ~/app
      sudo systemctl restart ir-search && sleep 2 && systemctl is-active ir-search'
    rm -rf "${tmp}"
    ;;
  smoke)
    base="http://$(ip):8080"
    for ep in search search_body search_title search_anchor; do
      curl -s -o /tmp/ir_smoke.json -w "${ep}: HTTP %{http_code} %{time_total}s " "${base}/${ep}?query=stonehenge+prehistoric+monument"
      python3 -c "import json; r=json.load(open('/tmp/ir_smoke.json')); print(len(r), 'results; top:', r[:2])"
    done
    for ep in get_pagerank get_pageview; do
      curl -s -w " ${ep}: HTTP %{http_code} %{time_total}s\n" -X POST -H 'Content-Type: application/json' \
        -d '[27633, 1, 2]' "${base}/${ep}"
    done
    ;;
  status)
    gcloud compute ssh ${G} "${USER_NAME}@${VM}" --command='systemctl is-active ir-search; free -m; df -h ~ | tail -1; ls ~/data; tail -20 ~/frontend.log'
    ;;
  start) gcloud compute instances start ${VM} ${G} ;;
  stop)  gcloud compute instances stop ${VM} ${G} ;;
  *) sed -n 2,9p "$0"; exit 1 ;;
esac
