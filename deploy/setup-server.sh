#!/usr/bin/env bash
# Configure Tailscale + Superglue gateway + embedded admin UI on an Ubuntu host.
# The gateway binds exclusively to the host Tailscale IPv4 address on port 8080
# and serves HTTPS with a Tailscale MagicDNS certificate.
# After Tailscale SSH and /health succeed, temporary public SSH ingress is revoked.
# Usage: ./setup-server.sh [user@host] [--local-binary /path/to/superglue]
set -euo pipefail

export AWS_PROFILE="${AWS_PROFILE:-mine}"

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
SUPERGLUE_DIR="$(cd "${SCRIPT_DIR}/.." && pwd)"
MONOREPO_ROOT="$(cd "${SUPERGLUE_DIR}/../.." && pwd)"

SSH_OPTS=(-o BatchMode=yes -o StrictHostKeyChecking=accept-new -o ConnectTimeout=10)

REMOTE="${SUPERGLUE_DEPLOY_REMOTE:-}"
LOCAL_BINARY="${SUPERGLUE_LOCAL_BINARY:-}"
while [[ $# -gt 0 ]]; do
  case "$1" in
    --local-binary)
      LOCAL_BINARY="$2"
      shift 2
      ;;
    -*)
      echo "error: unknown option: $1" >&2
      echo "usage: $0 [user@host] [--local-binary /path/to/superglue]" >&2
      exit 1
      ;;
    *)
      REMOTE="$1"
      shift
      ;;
  esac
done

EC2_STATE_FILE="${HOME}/.superglue/ec2-instance.env"
if [[ -f "${EC2_STATE_FILE}" ]]; then
  # shellcheck source=/dev/null
  source "${EC2_STATE_FILE}"
fi

if [[ -z "${REMOTE}" ]]; then
  REMOTE_USER_GUESS="${SUPERGLUE_EC2_USER:-ubuntu}"
  if [[ -n "${SUPERGLUE_TAILSCALE_DNS:-}" ]] && ssh "${SSH_OPTS[@]}" "${REMOTE_USER_GUESS}@${SUPERGLUE_TAILSCALE_DNS}" "echo ok" >/dev/null 2>&1; then
    REMOTE="${REMOTE_USER_GUESS}@${SUPERGLUE_TAILSCALE_DNS}"
  elif [[ -n "${SUPERGLUE_EC2_PUBLIC_IP:-}" ]]; then
    REMOTE="${REMOTE_USER_GUESS}@${SUPERGLUE_EC2_PUBLIC_IP}"
  elif [[ -f "${HOME}/.superglue/gateway.env" ]]; then
    # shellcheck source=/dev/null
    source "${HOME}/.superglue/gateway.env"
    REMOTE="${SUPERGLUE_REMOTE:-}"
  fi
fi

if [[ -z "${REMOTE}" ]]; then
  echo "usage: $0 [user@host] [--local-binary /path/to/superglue]" >&2
  exit 1
fi

REMOTE_USER="${REMOTE%%@*}"
REMOTE_HOST="${REMOTE#*@}"
REMOTE_HOME="/home/${REMOTE_USER}"
if [[ "${REMOTE_USER}" == "root" ]]; then
  REMOTE_HOME="/root"
fi
TS_HOSTNAME="${SUPERGLUE_TAILSCALE_HOSTNAME:-superglue-gateway}"
PORT="${SUPERGLUE_GATEWAY_PORT:-8080}"

echo "Setting up Tailscale-only Superglue gateway on ${REMOTE} (hostname ${TS_HOSTNAME}, port ${PORT})..."

# Reuse the live master key. Generate only on first install.
MASTER_KEY=""
if [[ -f "${HOME}/.superglue/gateway.env" ]]; then
  # shellcheck source=/dev/null
  source "${HOME}/.superglue/gateway.env"
  MASTER_KEY="${GATEWAY_MASTER_KEY:-}"
fi
if [[ -z "${MASTER_KEY}" ]]; then
  MASTER_KEY="$(
    ssh "${SSH_OPTS[@]}" "${REMOTE}" \
      "awk -F= '/^GATEWAY_MASTER_KEY=/{print substr(\$0, index(\$0,\"=\")+1)}' ${REMOTE_HOME}/.superglue/server.env 2>/dev/null" \
      || true
  )"
  MASTER_KEY="${MASTER_KEY//$'\r'/}"
  MASTER_KEY="${MASTER_KEY//$'\n'/}"
fi
if [[ -z "${MASTER_KEY}" && -n "${GATEWAY_MASTER_KEY:-}" ]]; then
  MASTER_KEY="${GATEWAY_MASTER_KEY}"
fi
if [[ -z "${MASTER_KEY}" ]]; then
  MASTER_KEY="$(openssl rand -base64 32 | tr -d '/+=' | head -c 40)"
  echo "Generated GATEWAY_MASTER_KEY (first-time install; saved to remote env + local state)"
else
  echo "Reusing existing GATEWAY_MASTER_KEY"
fi

# Keep existing remote provider keys, then overlay local env files (never print).
plausible_key() {
  local k="${1:-}"
  [[ ${#k} -ge 16 && "${k}" != "sk-..." ]]
}

pick_key() {
  local local_val="${1:-}"
  local remote_val="${2:-}"
  if plausible_key "${local_val}"; then
    printf '%s' "${local_val}"
  else
    printf '%s' "${remote_val}"
  fi
}

REMOTE_ENV_TMP="$(mktemp)"
if scp -q "${SSH_OPTS[@]}" "${REMOTE}:${REMOTE_HOME}/.superglue/server.env" "${REMOTE_ENV_TMP}" 2>/dev/null; then
  set -a
  # shellcheck source=/dev/null
  source "${REMOTE_ENV_TMP}"
  set +a
fi
rm -f "${REMOTE_ENV_TMP}"
REMOTE_OPENAI="${OPENAI_API_KEY:-}"
REMOTE_ANTHROPIC="${ANTHROPIC_API_KEY:-}"
REMOTE_XAI="${XAI_API_KEY:-}"
REMOTE_GROQ="${GROQ_API_KEY:-}"
REMOTE_OPENROUTER="${OPENROUTER_API_KEY:-${OPENROUTER_GATEWAY_KEY:-}}"
REMOTE_RUNINFRA="${RUNINFRA_GATEWAY_KEY:-}"
REMOTE_VERCEL="${VERCEL_GATEWAY_KEY:-${AI_GATEWAY_API_KEY:-}}"
REMOTE_TYPESAFE="${TYPESAFE_API_KEY:-}"

for f in \
  "${SUPERGLUE_DIR}/.env" \
  "${MONOREPO_ROOT}/.env" \
  "${MONOREPO_ROOT}/projects/porque/.env" \
  "${MONOREPO_ROOT}/projects/harn/.env" \
  "${HOME}/.superglue/server.env"; do
  if [[ -f "${f}" ]]; then
    set -a
    # shellcheck source=/dev/null
    source "${f}"
    set +a
  fi
done

if [[ -z "${TAILSCALE_AUTHKEY:-}" && -f "${HOME}/.superglue/tailscale.env" ]]; then
  TS_FIRST_LINE="$(grep -vE '^[[:space:]]*(#|$)' "${HOME}/.superglue/tailscale.env" | head -n1 | tr -d '[:space:]' || true)"
  if [[ "${TS_FIRST_LINE}" == tskey-* ]]; then
    TAILSCALE_AUTHKEY="${TS_FIRST_LINE}"
  else
    set -a
    # shellcheck source=/dev/null
    source "${HOME}/.superglue/tailscale.env"
    set +a
  fi
fi

OPENAI_KEY="$(pick_key "${OPENAI_API_KEY:-}" "${REMOTE_OPENAI}")"
ANTHROPIC_KEY="$(pick_key "${ANTHROPIC_API_KEY:-}" "${REMOTE_ANTHROPIC}")"
XAI_KEY="$(pick_key "${XAI_API_KEY:-}" "${REMOTE_XAI}")"
GROQ_KEY="$(pick_key "${GROQ_API_KEY:-}" "${REMOTE_GROQ}")"
OPENROUTER_KEY="$(pick_key "${OPENROUTER_API_KEY:-${OPENROUTER_GATEWAY_KEY:-}}" "${REMOTE_OPENROUTER}")"
RUNINFRA_KEY="$(pick_key "${RUNINFRA_GATEWAY_KEY:-}" "${REMOTE_RUNINFRA}")"
VERCEL_KEY="$(pick_key "${VERCEL_GATEWAY_KEY:-${AI_GATEWAY_API_KEY:-}}" "${REMOTE_VERCEL}")"
TYPESAFE_KEY="$(pick_key "${TYPESAFE_API_KEY:-}" "${REMOTE_TYPESAFE}")"

if [[ -z "${OPENAI_KEY}" && -z "${ANTHROPIC_KEY}" && -z "${XAI_KEY}" && -z "${GROQ_KEY}" && -z "${OPENROUTER_KEY}" && -z "${RUNINFRA_KEY}" && -z "${VERCEL_KEY}" && -z "${TYPESAFE_KEY}" ]]; then
  echo "error: no provider API keys found; set OPENAI_API_KEY (or another provider) locally" >&2
  exit 1
fi

configured_providers=()
[[ -n "${OPENAI_KEY}" ]] && configured_providers+=(openai)
[[ -n "${ANTHROPIC_KEY}" ]] && configured_providers+=(anthropic)
[[ -n "${XAI_KEY}" ]] && configured_providers+=(xai)
[[ -n "${GROQ_KEY}" ]] && configured_providers+=(groq)
[[ -n "${OPENROUTER_KEY}" ]] && configured_providers+=(openrouter)
[[ -n "${RUNINFRA_KEY}" ]] && configured_providers+=(runinfra)
[[ -n "${VERCEL_KEY}" ]] && configured_providers+=(vercel)
[[ -n "${TYPESAFE_KEY}" ]] && configured_providers+=(typesafe)
echo "Provider keys to install: ${configured_providers[*]}"

REMOTE_ARCH="$(ssh "${SSH_OPTS[@]}" "${REMOTE}" "uname -m")"
HOST_ARCH="$(uname -m)"
echo "Remote arch: ${REMOTE_ARCH} (local arch: ${HOST_ARCH})"

if [[ -z "${LOCAL_BINARY}" ]]; then
  echo "Building gateway-admin UI..."
  npm ci --prefix "${SUPERGLUE_DIR}/gateway-admin"
  npm run build --prefix "${SUPERGLUE_DIR}/gateway-admin"

  TARGET_ROOT="${CARGO_TARGET_DIR:-${SUPERGLUE_DIR}/target}"
  if [[ "${REMOTE_ARCH}" == "aarch64" && "${HOST_ARCH}" != "aarch64" ]]; then
    if ! command -v cargo-zigbuild >/dev/null 2>&1; then
      echo "error: cargo-zigbuild is required to cross-compile for aarch64 from ${HOST_ARCH}" >&2
      exit 1
    fi
    echo "Cross-building superglue (aarch64-unknown-linux-gnu, features: gateway,capture)..."
    CARGO_TARGET_AARCH64_UNKNOWN_LINUX_GNU_RUSTFLAGS="" \
      cargo zigbuild --locked --release --features gateway,capture \
      --target aarch64-unknown-linux-gnu.2.39 \
      --manifest-path "${SUPERGLUE_DIR}/Cargo.toml" --bin superglue
    LOCAL_BINARY="${TARGET_ROOT}/aarch64-unknown-linux-gnu/release/superglue"
  else
    echo "Building superglue release binary (features: gateway,capture)..."
    cargo build --locked --release --features gateway,capture \
      --manifest-path "${SUPERGLUE_DIR}/Cargo.toml" --bin superglue
    LOCAL_BINARY="${TARGET_ROOT}/release/superglue"
  fi
fi

if [[ ! -x "${LOCAL_BINARY}" ]]; then
  echo "error: binary not found or not executable: ${LOCAL_BINARY}" >&2
  exit 1
fi

echo "Installing base packages and Tailscale on remote..."
ssh "${SSH_OPTS[@]}" "${REMOTE}" bash -s <<'REMOTE_DEPS'
set -euo pipefail
sudo apt-get update -qq
sudo apt-get install -y -qq curl ca-certificates python3

if systemctl is-active --quiet caddy 2>/dev/null || systemctl is-enabled --quiet caddy 2>/dev/null; then
  sudo systemctl disable --now caddy || true
fi

if ! command -v tailscale >/dev/null 2>&1; then
  curl -fsSL https://tailscale.com/install.sh | sh
fi
sudo systemctl enable --now tailscaled
REMOTE_DEPS

REMOTE_TS_IP="$(ssh "${SSH_OPTS[@]}" "${REMOTE}" "tailscale ip -4 2>/dev/null | head -n1 || true")"
if [[ -z "${REMOTE_TS_IP}" || "${SUPERGLUE_TAILSCALE_REAUTH:-0}" == "1" ]]; then
  if [[ -z "${TAILSCALE_AUTHKEY:-}" ]]; then
    echo "error: remote is not joined to Tailscale and TAILSCALE_AUTHKEY is unset" >&2
    echo "Export a reusable/pre-approved TAILSCALE_AUTHKEY and re-run." >&2
    exit 1
  fi
  echo "Joining Tailscale tailnet as ${TS_HOSTNAME} (with Tailscale SSH enabled)..."
  printf '%s' "${TAILSCALE_AUTHKEY}" | ssh "${SSH_OPTS[@]}" "${REMOTE}" "
    set -euo pipefail
    KEY_TMP=\$(mktemp /tmp/.ts-authkey.XXXXXX)
    trap 'rm -f \"\${KEY_TMP}\"' EXIT
    chmod 600 \"\${KEY_TMP}\"
    cat > \"\${KEY_TMP}\"
    sudo tailscale up --auth-key=\"file:\${KEY_TMP}\" --hostname=\"${TS_HOSTNAME}\" --ssh
  "
else
  echo "Tailscale already connected (${REMOTE_TS_IP}); ensuring Tailscale SSH is enabled..."
  ssh "${SSH_OPTS[@]}" "${REMOTE}" "sudo tailscale set --ssh --hostname=\"${TS_HOSTNAME}\""
fi

TS_IP="$(ssh "${SSH_OPTS[@]}" "${REMOTE}" "tailscale ip -4 | head -n1")"
TS_DNS="$(ssh "${SSH_OPTS[@]}" "${REMOTE}" "tailscale status --json | python3 -c 'import json,sys; print(json.load(sys.stdin)[\"Self\"][\"DNSName\"].rstrip(\".\"))'")"
if [[ -z "${TS_IP}" || -z "${TS_DNS}" ]]; then
  echo "error: failed to read remote Tailscale IP or MagicDNS name" >&2
  exit 1
fi
echo "Tailscale node: ${TS_DNS} (${TS_IP})"

DATA_DIR="${REMOTE_HOME}/superglue"
ENV_DIR="${REMOTE_HOME}/.superglue"

echo "Issuing Tailscale HTTPS certificate for ${TS_DNS}..."
ssh "${SSH_OPTS[@]}" "${REMOTE}" "mkdir -p ${ENV_DIR} && chmod 700 ${ENV_DIR}"
ssh "${SSH_OPTS[@]}" "${REMOTE}" bash -s <<REMOTE_CERT
set -euo pipefail
TLS_DIR="${ENV_DIR}/tls"
sudo install -d -o "${REMOTE_USER}" -g "${REMOTE_USER}" -m 700 "\${TLS_DIR}"
TMP="\$(sudo mktemp -d /tmp/ts-cert.XXXXXX)"
sudo chmod 700 "\${TMP}"
cleanup() {
  sudo rm -rf "\${TMP}"
}
trap cleanup EXIT
sudo tailscale cert --cert-file "\${TMP}/gateway.crt" --key-file "\${TMP}/gateway.key" "${TS_DNS}"
sudo install -o "${REMOTE_USER}" -g "${REMOTE_USER}" -m 644 "\${TMP}/gateway.crt" "\${TLS_DIR}/gateway.crt"
sudo install -o "${REMOTE_USER}" -g "${REMOTE_USER}" -m 600 "\${TMP}/gateway.key" "\${TLS_DIR}/gateway.key"
REMOTE_CERT

echo "Copying superglue binary..."
ssh "${SSH_OPTS[@]}" "${REMOTE}" "sudo mkdir -p /usr/local/bin"
scp -q "${SSH_OPTS[@]}" "${LOCAL_BINARY}" "${REMOTE}:/tmp/superglue"
ssh "${SSH_OPTS[@]}" "${REMOTE}" "sudo install -m 755 /tmp/superglue /usr/local/bin/superglue && rm /tmp/superglue"

INSTANCE_PROFILE="${SUPERGLUE_EC2_INSTANCE_PROFILE:-superglue-gateway-ec2}"
if [[ -n "${SUPERGLUE_EC2_INSTANCE_ID:-}" ]]; then
  REGION="${SUPERGLUE_EC2_REGION:-${AWS_REGION:-us-west-2}}"
  if aws sts get-caller-identity --region "${REGION}" >/dev/null 2>&1; then
    CURRENT_PROFILE="$(aws ec2 describe-instances \
      --region "${REGION}" \
      --instance-ids "${SUPERGLUE_EC2_INSTANCE_ID}" \
      --query 'Reservations[0].Instances[0].IamInstanceProfile.Arn' \
      --output text 2>/dev/null || true)"
    if [[ -z "${CURRENT_PROFILE}" || "${CURRENT_PROFILE}" == "None" ]]; then
      echo "Attaching instance profile ${INSTANCE_PROFILE} to ${SUPERGLUE_EC2_INSTANCE_ID}..."
      aws ec2 associate-iam-instance-profile \
        --region "${REGION}" \
        --instance-id "${SUPERGLUE_EC2_INSTANCE_ID}" \
        --iam-instance-profile "Name=${INSTANCE_PROFILE}" >/dev/null
    else
      echo "Instance profile already attached: ${CURRENT_PROFILE}"
    fi
  else
    echo "warning: AWS credentials unavailable; attach instance profile ${INSTANCE_PROFILE} manually" >&2
  fi
fi

echo "Writing data dir, server.env, and systemd unit..."
ssh "${SSH_OPTS[@]}" "${REMOTE}" "mkdir -p ${DATA_DIR} ${ENV_DIR} ${DATA_DIR}/capture-spool && chmod 700 ${ENV_DIR} ${DATA_DIR}/capture-spool"

if [[ -n "${SUPERGLUE_RESTORE_DB:-}" && -f "${SUPERGLUE_RESTORE_DB}" ]]; then
  echo "Restoring gateway SQLite DB from ${SUPERGLUE_RESTORE_DB}..."
  ssh "${SSH_OPTS[@]}" "${REMOTE}" "sudo systemctl stop superglue-gateway 2>/dev/null || true"
  scp -q "${SSH_OPTS[@]}" "${SUPERGLUE_RESTORE_DB}" "${REMOTE}:${DATA_DIR}/superglue-gateway.db"
  ssh "${SSH_OPTS[@]}" "${REMOTE}" "chmod 600 ${DATA_DIR}/superglue-gateway.db"
fi

LOCAL_ENV_TMP="$(mktemp)"
chmod 600 "${LOCAL_ENV_TMP}"
cat > "${LOCAL_ENV_TMP}" <<EOF
GATEWAY_MASTER_KEY=${MASTER_KEY}
OPENAI_API_KEY=${OPENAI_KEY}
ANTHROPIC_API_KEY=${ANTHROPIC_KEY}
XAI_API_KEY=${XAI_KEY}
GROQ_API_KEY=${GROQ_KEY}
OPENROUTER_API_KEY=${OPENROUTER_KEY}
RUNINFRA_GATEWAY_KEY=${RUNINFRA_KEY}
VERCEL_GATEWAY_KEY=${VERCEL_KEY}
TYPESAFE_API_KEY=${TYPESAFE_KEY}
RUST_LOG=info
SUPERGLUE_TLS_CERT=${ENV_DIR}/tls/gateway.crt
SUPERGLUE_TLS_KEY=${ENV_DIR}/tls/gateway.key
AWS_REGION=${AWS_REGION:-us-west-2}
SUPERGLUE_CAPTURE_S3_BUCKET=${SUPERGLUE_CAPTURE_S3_BUCKET:-superglue-gateway-capture}
SUPERGLUE_CAPTURE_S3_PREFIX=${SUPERGLUE_CAPTURE_S3_PREFIX:-gateway-capture}
SUPERGLUE_CAPTURE_SPOOL_DIR=${DATA_DIR}/capture-spool
EOF
scp -q "${SSH_OPTS[@]}" "${LOCAL_ENV_TMP}" "${REMOTE}:${ENV_DIR}/server.env"
rm -f "${LOCAL_ENV_TMP}"
ssh "${SSH_OPTS[@]}" "${REMOTE}" "chmod 600 ${ENV_DIR}/server.env"

scp -q "${SSH_OPTS[@]}" "${SCRIPT_DIR}/superglue-gateway.service" "${REMOTE}:/tmp/superglue-gateway.service"
ssh "${SSH_OPTS[@]}" "${REMOTE}" bash -s <<REMOTE_SYSTEMD
set -euo pipefail
sudo sed "s/User=ubuntu/User=${REMOTE_USER}/; s|/home/ubuntu|${REMOTE_HOME}|g; s|:8080|:${PORT}|g" \
  /tmp/superglue-gateway.service | sudo tee /etc/systemd/system/superglue-gateway.service >/dev/null
rm -f /tmp/superglue-gateway.service
sudo systemctl daemon-reload
sudo systemctl enable superglue-gateway
sudo systemctl restart superglue-gateway
REMOTE_SYSTEMD

echo "Installing TLS certificate renewal timer..."
scp -q "${SSH_OPTS[@]}" "${SCRIPT_DIR}/renew-gateway-cert.sh" "${REMOTE}:/tmp/renew-gateway-cert.sh"
scp -q "${SSH_OPTS[@]}" "${SCRIPT_DIR}/superglue-gateway-cert.service" "${REMOTE}:/tmp/superglue-gateway-cert.service"
scp -q "${SSH_OPTS[@]}" "${SCRIPT_DIR}/superglue-gateway-cert.timer" "${REMOTE}:/tmp/superglue-gateway-cert.timer"
ssh "${SSH_OPTS[@]}" "${REMOTE}" bash -s <<'REMOTE_CERT_TIMER'
set -euo pipefail
sudo install -m 755 /tmp/renew-gateway-cert.sh /usr/local/sbin/renew-gateway-cert.sh
sudo install -m 644 /tmp/superglue-gateway-cert.service /etc/systemd/system/superglue-gateway-cert.service
sudo install -m 644 /tmp/superglue-gateway-cert.timer /etc/systemd/system/superglue-gateway-cert.timer
rm -f /tmp/renew-gateway-cert.sh /tmp/superglue-gateway-cert.service /tmp/superglue-gateway-cert.timer
sudo systemctl daemon-reload
sudo systemctl enable --now superglue-gateway-cert.timer
REMOTE_CERT_TIMER

echo "Waiting for Tailscale-bound HTTPS health check on remote (${TS_DNS}:${PORT})..."
LOCAL_OK=0
for _ in $(seq 1 30); do
  if ssh "${SSH_OPTS[@]}" "${REMOTE}" "curl -sf https://${TS_DNS}:${PORT}/health" >/dev/null 2>&1; then
    LOCAL_OK=1
    break
  fi
  sleep 2
done
if [[ "${LOCAL_OK}" -ne 1 ]]; then
  echo "error: gateway HTTPS health check failed on ${TS_DNS}:${PORT}" >&2
  ssh "${SSH_OPTS[@]}" "${REMOTE}" "sudo journalctl -u superglue-gateway -n 40 --no-pager" >&2 || true
  exit 1
fi

echo "Verifying MagicDNS HTTPS health from this machine (https://${TS_DNS}:${PORT}/health)..."
TS_OK=0
for _ in $(seq 1 15); do
  if curl -sf "https://${TS_DNS}:${PORT}/health" >/dev/null 2>&1; then
    TS_OK=1
    break
  fi
  sleep 2
done
if [[ "${TS_OK}" -ne 1 ]]; then
  echo "error: MagicDNS HTTPS health check failed from local host (https://${TS_DNS}:${PORT}/health)" >&2
  exit 1
fi

echo "Verifying Tailscale SSH (${REMOTE_USER}@${TS_DNS})..."
TS_SSH_OK=0
for _ in $(seq 1 12); do
  if ssh "${SSH_OPTS[@]}" "${REMOTE_USER}@${TS_DNS}" "echo ok" >/dev/null 2>&1; then
    TS_SSH_OK=1
    break
  fi
  sleep 2
done
if [[ "${TS_SSH_OK}" -ne 1 ]]; then
  echo "warning: Tailscale SSH not ready yet; keeping bootstrap SG rule until Tailscale SSH works" >&2
elif [[ -n "${SUPERGLUE_EC2_SG_ID:-}" && "${SUPERGLUE_CLOSE_PUBLIC_SG:-1}" == "1" ]]; then
  REGION="${SUPERGLUE_EC2_REGION:-${AWS_REGION:-us-west-2}}"
  if aws sts get-caller-identity --region "${REGION}" >/dev/null 2>&1; then
    echo "Revoking public ingress rules on security group ${SUPERGLUE_EC2_SG_ID}..."
    PERMS_JSON="$(aws ec2 describe-security-groups \
      --region "${REGION}" \
      --group-ids "${SUPERGLUE_EC2_SG_ID}" \
      --query 'SecurityGroups[0].IpPermissions' \
      --output json 2>/dev/null || echo '[]')"
    if [[ "${PERMS_JSON}" != "[]" && -n "${PERMS_JSON}" ]]; then
      aws ec2 revoke-security-group-ingress \
        --region "${REGION}" \
        --group-id "${SUPERGLUE_EC2_SG_ID}" \
        --ip-permissions "${PERMS_JSON}" >/dev/null
      echo "Security group ${SUPERGLUE_EC2_SG_ID} now has zero public inbound rules."
    else
      echo "Security group ${SUPERGLUE_EC2_SG_ID} already has zero public inbound rules."
    fi
  else
    echo "warning: AWS credentials unavailable; revoke port 22 on ${SUPERGLUE_EC2_SG_ID} manually" >&2
  fi
fi

# Persist operator env locally
mkdir -p "${HOME}/.superglue"
GATEWAY_URL="https://${TS_DNS}:${PORT}"
LOCAL_ENV="${HOME}/.superglue/gateway.env"
umask 077
cat > "${LOCAL_ENV}" <<EOF
export SUPERGLUE_GATEWAY_URL=${GATEWAY_URL}
export SUPERGLUE_GATEWAY_DOMAIN=${TS_DNS}
export GATEWAY_MASTER_KEY=${MASTER_KEY}
export SUPERGLUE_REMOTE=${REMOTE_USER}@${TS_DNS}
EOF
chmod 600 "${LOCAL_ENV}"

if [[ -f "${EC2_STATE_FILE}" ]]; then
  cat > "${EC2_STATE_FILE}" <<EOF
SUPERGLUE_EC2_INSTANCE_ID=${SUPERGLUE_EC2_INSTANCE_ID:-}
SUPERGLUE_EC2_PUBLIC_IP=${SUPERGLUE_EC2_PUBLIC_IP:-}
SUPERGLUE_EC2_SG_ID=${SUPERGLUE_EC2_SG_ID:-}
SUPERGLUE_EC2_REGION=${SUPERGLUE_EC2_REGION:-${AWS_REGION:-us-west-2}}
SUPERGLUE_EC2_KEY_NAME=${SUPERGLUE_EC2_KEY_NAME:-superglue-deploy}
SUPERGLUE_EC2_USER=${REMOTE_USER}
SUPERGLUE_TAILSCALE_HOSTNAME=${TS_HOSTNAME}
SUPERGLUE_TAILSCALE_IP=${TS_IP}
SUPERGLUE_TAILSCALE_DNS=${TS_DNS}
EOF
  chmod 600 "${EC2_STATE_FILE}"
fi

upsert_env_kv() {
  local file="$1"
  local key="$2"
  local value="$3"
  local tmp found=0 line
  mkdir -p "$(dirname "${file}")"
  tmp="$(mktemp)"
  chmod 600 "${tmp}"
  if [[ -f "${file}" ]]; then
    while IFS= read -r line || [[ -n "${line}" ]]; do
      if [[ "${line}" == "${key}="* ]]; then
        printf '%s=%s\n' "${key}" "${value}"
        found=1
      elif [[ "${line}" == "export ${key}="* ]]; then
        printf 'export %s=%s\n' "${key}" "${value}"
        found=1
      else
        printf '%s\n' "${line}"
      fi
    done < "${file}" > "${tmp}"
  fi
  if [[ "${found}" -eq 0 ]]; then
    printf '%s=%s\n' "${key}" "${value}" >> "${tmp}"
  fi
  mv "${tmp}" "${file}"
  chmod 600 "${file}"
}

DEFAULT_ALLOWED_MODELS="openai:*,anthropic:*,xai:*,groq:*,openrouter:*,runinfra:*,vercel:*,typesafe:*"
HARN_ENV="${HOME}/.harn/server.env"
if [[ -f "${HARN_ENV}" ]] || systemctl --user is-active --quiet harn-server 2>/dev/null; then
  echo "Syncing Tailscale gateway URL and master key into ${HARN_ENV}..."
  upsert_env_kv "${HARN_ENV}" SUPERGLUE_GATEWAY_URL "${GATEWAY_URL}"
  upsert_env_kv "${HARN_ENV}" SUPERGLUE_GATEWAY_ORIGIN_URL "${GATEWAY_URL}"
  upsert_env_kv "${HARN_ENV}" GATEWAY_MASTER_KEY "${MASTER_KEY}"
  upsert_env_kv "${HARN_ENV}" OPENAI_BASE_URL "${GATEWAY_URL}"
  upsert_env_kv "${HARN_ENV}" HARN_GATEWAY_ALLOWED_MODELS "${DEFAULT_ALLOWED_MODELS}"
  if systemctl --user is-active --quiet harn-server 2>/dev/null; then
    systemctl --user restart harn-server
  fi
fi

echo ""
echo "Gateway configured on ${TS_DNS} (${TS_IP})"
echo "  Gateway URL:  ${GATEWAY_URL}"
echo "  Admin UI:     ${GATEWAY_URL}/admin"
echo "  Tailscale SSH: ssh ${REMOTE_USER}@${TS_DNS}"
echo "  Operator env: ${LOCAL_ENV}"
