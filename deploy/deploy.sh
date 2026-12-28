#!/usr/bin/env bash
# Full deploy: provision t4g.micro EC2 -> join Tailscale -> install gateway + admin -> lock down SG.
set -euo pipefail

export AWS_PROFILE="${AWS_PROFILE:-mine}"

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"

REMOTE="${SUPERGLUE_DEPLOY_REMOTE:-}"

if [[ -z "${REMOTE}" ]]; then
  echo "=== Step 1: Provision EC2 ==="
  if "${SCRIPT_DIR}/provision-ec2.sh"; then
    # shellcheck source=/dev/null
    source "${HOME}/.superglue/ec2-instance.env"
    REMOTE="${SUPERGLUE_EC2_USER:-ubuntu}@${SUPERGLUE_EC2_PUBLIC_IP}"
    echo "Waiting 20s for SSH..."
    sleep 20
    for _ in $(seq 1 24); do
      if ssh -o BatchMode=yes -o ConnectTimeout=5 -o StrictHostKeyChecking=accept-new \
        "${REMOTE}" "echo ok" >/dev/null 2>&1; then
        break
      fi
      sleep 5
    done
  else
    echo ""
    echo "EC2 provision failed (check aws login --profile ${AWS_PROFILE} and IAM permissions)."
    exit 1
  fi
fi

echo ""
echo "=== Step 2: Tailscale MagicDNS note ==="
"${SCRIPT_DIR}/setup-dns.sh"

echo ""
echo "=== Step 3: Setup server on ${REMOTE} ==="
"${SCRIPT_DIR}/setup-server.sh" "${REMOTE}"

echo ""
echo "=== Done ==="
if [[ -f "${HOME}/.superglue/gateway.env" ]]; then
  # shellcheck source=/dev/null
  source "${HOME}/.superglue/gateway.env"
  echo "Gateway URL:  ${SUPERGLUE_GATEWAY_URL}"
  echo "Admin URL:    ${SUPERGLUE_GATEWAY_URL}/admin"
  echo "Operator env: ${HOME}/.superglue/gateway.env"
fi
