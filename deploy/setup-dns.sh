#!/usr/bin/env bash
# Print Tailscale MagicDNS access info and remind to remove stale public DNS.
set -euo pipefail

STATE_FILE="${HOME}/.superglue/ec2-instance.env"
if [[ -f "${STATE_FILE}" ]]; then
  # shellcheck source=/dev/null
  source "${STATE_FILE}"
fi

TS_HOSTNAME="${SUPERGLUE_TAILSCALE_HOSTNAME:-superglue-gateway}"
MAGIC_SUFFIX=""
if command -v tailscale >/dev/null 2>&1; then
  MAGIC_SUFFIX="$(tailscale status --json 2>/dev/null | python3 -c 'import json,sys; print(json.load(sys.stdin).get("MagicDNSSuffix",""))' 2>/dev/null || true)"
fi

if [[ -n "${SUPERGLUE_TAILSCALE_DNS:-}" ]]; then
  TARGET_HOST="${SUPERGLUE_TAILSCALE_DNS}"
elif [[ -n "${MAGIC_SUFFIX}" ]]; then
  TARGET_HOST="${TS_HOSTNAME}.${MAGIC_SUFFIX}"
else
  TARGET_HOST="${TS_HOSTNAME}.<tailnet>.ts.net"
fi

echo "Tailscale-only gateway (no public DNS required)."
echo "  Gateway URL: https://${TARGET_HOST}:8080"
echo "  Admin UI:    https://${TARGET_HOST}:8080/admin"
echo ""
echo "Reminder: if gateway.myharn.sh still has a public Cloudflare A record, delete it in Cloudflare DNS."
