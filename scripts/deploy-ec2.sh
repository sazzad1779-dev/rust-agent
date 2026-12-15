#!/usr/bin/env bash
set -euo pipefail

app_dir=/opt/sevensix-public-agent
install -d -m 0755 "$app_dir"
install -m 0755 /opt/sevensix-deploy/sevensix-public-agent "$app_dir/sevensix-public-agent.new"
mv -f "$app_dir/sevensix-public-agent.new" "$app_dir/sevensix-public-agent"

systemctl daemon-reload
systemctl enable sevensix-public-agent.service
systemctl restart sevensix-public-agent.service

curl --fail --silent --show-error --max-time 3 \
  --retry 10 --retry-connrefused --retry-delay 2 \
  http://127.0.0.1:8000/ >/dev/null