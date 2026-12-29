#!/usr/bin/env bash
# Renew the Tailscale HTTPS certificate for the gateway MagicDNS name.
# Restart the gateway only when the certificate or key bytes change.
set -euo pipefail

REMOTE_USER="${SUDO_USER:-${USER:-ubuntu}}"
if [[ "${REMOTE_USER}" == "root" ]]; then
  REMOTE_USER="ubuntu"
fi
REMOTE_HOME="$(getent passwd "${REMOTE_USER}" | cut -d: -f6)"
TLS_DIR="${REMOTE_HOME}/.superglue/tls"
CERT_FILE="${TLS_DIR}/gateway.crt"
KEY_FILE="${TLS_DIR}/gateway.key"

DNS="$(tailscale status --json | python3 -c 'import json,sys; print(json.load(sys.stdin)["Self"]["DNSName"].rstrip("."))')"
if [[ -z "${DNS}" ]]; then
  echo "error: failed to read Tailscale MagicDNS name" >&2
  exit 1
fi

install -d -o "${REMOTE_USER}" -g "${REMOTE_USER}" -m 700 "${TLS_DIR}"

TMP="$(mktemp -d /tmp/ts-cert.XXXXXX)"
chmod 700 "${TMP}"
cleanup() {
  rm -rf "${TMP}"
}
trap cleanup EXIT

tailscale cert --cert-file "${TMP}/gateway.crt" --key-file "${TMP}/gateway.key" "${DNS}"

changed=0
if [[ ! -f "${CERT_FILE}" ]] || ! cmp -s "${TMP}/gateway.crt" "${CERT_FILE}"; then
  changed=1
fi
if [[ ! -f "${KEY_FILE}" ]] || ! cmp -s "${TMP}/gateway.key" "${KEY_FILE}"; then
  changed=1
fi

install -o "${REMOTE_USER}" -g "${REMOTE_USER}" -m 644 "${TMP}/gateway.crt" "${CERT_FILE}"
install -o "${REMOTE_USER}" -g "${REMOTE_USER}" -m 600 "${TMP}/gateway.key" "${KEY_FILE}"

if [[ "${changed}" -eq 1 ]]; then
  systemctl restart superglue-gateway
  echo "renewed TLS certificate for ${DNS}"
else
  echo "TLS certificate for ${DNS} is unchanged"
fi
