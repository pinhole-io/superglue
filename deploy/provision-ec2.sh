#!/usr/bin/env bash
# Launch a cheap Ubuntu 24.04 ARM64 EC2 instance for the Tailscale-only Superglue gateway.
set -euo pipefail

export AWS_PROFILE="${AWS_PROFILE:-mine}"

REGION="${AWS_REGION:-us-west-2}"
INSTANCE_TYPE="${SUPERGLUE_EC2_INSTANCE_TYPE:-t4g.micro}"
VOLUME_SIZE="${SUPERGLUE_EC2_VOLUME_GB:-8}"
KEY_NAME="${SUPERGLUE_EC2_KEY_NAME:-superglue-deploy}"
SG_NAME="${SUPERGLUE_EC2_SG_NAME:-superglue-gateway-sg}"
INSTANCE_NAME="${SUPERGLUE_EC2_INSTANCE_NAME:-superglue-gateway}"
INSTANCE_PROFILE="${SUPERGLUE_EC2_INSTANCE_PROFILE:-superglue-gateway-ec2}"
TS_HOSTNAME="${SUPERGLUE_TAILSCALE_HOSTNAME:-superglue-gateway}"

MY_IP="$(curl -sf ifconfig.me || curl -sf icanhazip.com)"
if [[ -z "${MY_IP}" ]]; then
  echo "error: could not determine public IP for temporary bootstrap SSH" >&2
  exit 1
fi

echo "Region:   ${REGION}"
echo "AWS prof: ${AWS_PROFILE}"
echo "Type:     ${INSTANCE_TYPE} (${VOLUME_SIZE} GiB gp3, ARM64)"
echo "Your IP:  ${MY_IP}/32 (temporary bootstrap SSH only)"
echo "Tailscale hostname: ${TS_HOSTNAME}"

CALLER_ARN="$(aws sts get-caller-identity --region "${REGION}" --query Arn --output text 2>/dev/null || true)"
if [[ -z "${CALLER_ARN}" || "${CALLER_ARN}" == "None" ]]; then
  echo "error: AWS credentials not configured for profile ${AWS_PROFILE}" >&2
  echo "Log in first: aws login --profile ${AWS_PROFILE}" >&2
  exit 1
fi
echo "AWS identity: ${CALLER_ARN}"

AMI_ID="${SUPERGLUE_EC2_AMI:-}"
if [[ -z "${AMI_ID}" ]]; then
  AMI_ID="$(aws ssm get-parameter \
    --region "${REGION}" \
    --name /aws/service/canonical/ubuntu/server/24.04/stable/current/arm64/hvm/ebs-gp3/ami-id \
    --query Parameter.Value \
    --output text 2>/dev/null || true)"
fi
if [[ -z "${AMI_ID}" || "${AMI_ID}" == "None" ]]; then
  echo "error: could not resolve Ubuntu 24.04 ARM64 AMI in ${REGION}; set SUPERGLUE_EC2_AMI" >&2
  exit 1
fi
echo "AMI: ${AMI_ID}"

PUB_KEY="${SUPERGLUE_EC2_PUBLIC_KEY:-${HOME}/.ssh/default.pub}"
if [[ ! -f "${PUB_KEY}" ]]; then
  echo "error: SSH public key not found at ${PUB_KEY}" >&2
  exit 1
fi

echo "Ensuring key pair ${KEY_NAME}..."
if ! aws ec2 describe-key-pairs --key-names "${KEY_NAME}" --region "${REGION}" >/dev/null 2>&1; then
  aws ec2 import-key-pair \
    --key-name "${KEY_NAME}" \
    --public-key-material "fileb://${PUB_KEY}" \
    --region "${REGION}"
fi

VPC_ID="$(aws ec2 describe-vpcs --filters Name=isDefault,Values=true --query 'Vpcs[0].VpcId' --output text --region "${REGION}")"
if [[ "${VPC_ID}" == "None" || -z "${VPC_ID}" ]]; then
  echo "error: no default VPC in ${REGION}" >&2
  exit 1
fi

SG_ID="$(aws ec2 describe-security-groups \
  --filters "Name=group-name,Values=${SG_NAME}" "Name=vpc-id,Values=${VPC_ID}" \
  --query 'SecurityGroups[0].GroupId' --output text --region "${REGION}" 2>/dev/null || true)"

if [[ -z "${SG_ID}" || "${SG_ID}" == "None" ]]; then
  echo "Creating security group ${SG_NAME}..."
  SG_ID="$(aws ec2 create-security-group \
    --group-name "${SG_NAME}" \
    --description "Superglue gateway - Tailscale-only (temporary bootstrap SSH)" \
    --vpc-id "${VPC_ID}" \
    --tag-specifications "ResourceType=security-group,Tags=[{Key=Name,Value=${INSTANCE_NAME}}]" \
    --query 'GroupId' --output text --region "${REGION}")"
else
  echo "Using existing security group ${SG_ID}"
fi

# Allow temporary SSH from this machine during bootstrap only; setup-server.sh
# revokes this rule once Tailscale SSH is verified.
aws ec2 authorize-security-group-ingress \
  --group-id "${SG_ID}" \
  --protocol tcp --port 22 --cidr "${MY_IP}/32" \
  --region "${REGION}" >/dev/null 2>&1 || true

echo "Launching ${INSTANCE_TYPE} instance..."
INSTANCE_ID="$(aws ec2 run-instances \
  --image-id "${AMI_ID}" \
  --instance-type "${INSTANCE_TYPE}" \
  --key-name "${KEY_NAME}" \
  --security-group-ids "${SG_ID}" \
  --iam-instance-profile "Name=${INSTANCE_PROFILE}" \
  --associate-public-ip-address \
  --block-device-mappings "[{\"DeviceName\":\"/dev/sda1\",\"Ebs\":{\"VolumeSize\":${VOLUME_SIZE},\"VolumeType\":\"gp3\",\"DeleteOnTermination\":true}}]" \
  --tag-specifications "ResourceType=instance,Tags=[{Key=Name,Value=${INSTANCE_NAME}}]" \
  --query 'Instances[0].InstanceId' --output text --region "${REGION}")"

echo "Waiting for instance ${INSTANCE_ID}..."
aws ec2 wait instance-running --instance-ids "${INSTANCE_ID}" --region "${REGION}"

PUBLIC_IP="$(aws ec2 describe-instances \
  --instance-ids "${INSTANCE_ID}" \
  --query 'Reservations[0].Instances[0].PublicIpAddress' \
  --output text --region "${REGION}")"
if [[ -z "${PUBLIC_IP}" || "${PUBLIC_IP}" == "None" ]]; then
  echo "error: instance ${INSTANCE_ID} has no public IPv4 for bootstrap/outbound" >&2
  exit 1
fi

STATE_FILE="${HOME}/.superglue/ec2-instance.env"
mkdir -p "${HOME}/.superglue"
umask 077
cat > "${STATE_FILE}" <<EOF
SUPERGLUE_EC2_INSTANCE_ID=${INSTANCE_ID}
SUPERGLUE_EC2_PUBLIC_IP=${PUBLIC_IP}
SUPERGLUE_EC2_SG_ID=${SG_ID}
SUPERGLUE_EC2_BOOTSTRAP_CIDR=${MY_IP}/32
SUPERGLUE_EC2_REGION=${REGION}
SUPERGLUE_EC2_KEY_NAME=${KEY_NAME}
SUPERGLUE_EC2_USER=ubuntu
SUPERGLUE_TAILSCALE_HOSTNAME=${TS_HOSTNAME}
EOF
chmod 600 "${STATE_FILE}"

echo ""
echo "EC2 instance ready:"
echo "  Instance ID:   ${INSTANCE_ID}"
echo "  Bootstrap IP:  ${PUBLIC_IP} (temporary SSH; closed after Tailscale join)"
echo "  Security Grp:  ${SG_ID}"
echo "  State file:    ${STATE_FILE}"
echo ""
echo "Next: export TAILSCALE_AUTHKEY=... && ./deploy/setup-server.sh ubuntu@${PUBLIC_IP}"
