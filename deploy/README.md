# Superglue gateway on AWS (Tailscale-only)

Private LLM gateway and admin UI reachable only on your Tailscale network.

## Architecture

- EC2 instance: `t4g.micro` (1 GiB ARM64, Ubuntu 24.04, 8 GiB `gp3` disk) in `us-west-2`
- No Elastic IP, no Caddy, and no public Cloudflare origin
- Security group allows temporary SSH from your IP during bootstrap, then revokes all public inbound rules
- Tailscale runs on the host with Tailscale SSH enabled (`--ssh`)
- `superglue gateway serve` binds only to the host Tailscale IPv4 address on port `8080`
- The gateway serves HTTPS with a Tailscale certificate for the MagicDNS name
- Admin UI is embedded at `/admin`
- SQLite database lives at `~/superglue/superglue-gateway.db`
- The gateway builds with the `capture` feature and writes traffic to `s3://superglue-gateway-capture`
- The instance profile `superglue-gateway-ec2` grants that bucket access

## Prerequisites

- AWS CLI profile `mine` authenticated via `aws login --profile mine` (override with `AWS_PROFILE`)
- IAM permissions from [`iam-policy.json`](iam-policy.json) (`SuperglueEc2Provision`)
- SSH public key at `~/.ssh/default.pub` (override with `SUPERGLUE_EC2_PUBLIC_KEY`)
- At least one provider key locally (`OPENAI_API_KEY`, etc.)
- Reusable, pre-approved Tailscale auth key exported as `TAILSCALE_AUTHKEY`
- Tailscale HTTPS Certificates enabled on the DNS page of the admin console
- Local ARM64 cross-build tools when building from `x86_64`: `rustup target add aarch64-unknown-linux-gnu`, `zig`, and `cargo-zigbuild`

## Deploy

1. Authenticate AWS and export the Tailscale auth key:

```bash
aws login --profile mine
export TAILSCALE_AUTHKEY="tskey-auth-..."
```

2. Build the admin UI + ARM64 binary, provision EC2, join Tailscale, and lock down the security group:

```bash
just superglue provision
```

Or run the scripts directly from `projects/superglue`:

```bash
./deploy/provision-ec2.sh   # launches t4g.micro and writes ~/.superglue/ec2-instance.env
./deploy/setup-dns.sh       # prints MagicDNS URL and Cloudflare cleanup reminder
./deploy/setup-server.sh    # joins Tailscale, installs binary, locks down security group
```

3. Delete any old public `gateway.myharn.sh` DNS record in Cloudflare.

## Redeploy

Run `redeploy` over Tailscale SSH after the first install:

```bash
just superglue redeploy
# or
./deploy/setup-server.sh ubuntu@superglue-gateway.<tailnet>.ts.net
```

## Redeploy hygiene

- **Keep `GATEWAY_MASTER_KEY`**: `setup-server.sh` reuses the key from `~/.superglue/gateway.env` or the remote `server.env`.
- **Backup the SQLite file**: back up `~/superglue/superglue-gateway.db` before replacing the instance. Virtual keys break when the DB changes.
- **Restore a SQLite backup**: set `SUPERGLUE_RESTORE_DB=/path/to/superglue-gateway.db` before running `setup-server.sh`.

## Verify

```bash
source ~/.superglue/gateway.env
curl -sf "${SUPERGLUE_GATEWAY_URL}/health"

# Remote admin CLI
superglue gateway --url "${SUPERGLUE_GATEWAY_URL}" user list
```

Open `${SUPERGLUE_GATEWAY_URL}/admin` in a browser on your tailnet and sign in with `GATEWAY_MASTER_KEY`.

## Create a virtual key

Put the budget on the profile. The user copies that budget.

```bash
source ~/.superglue/gateway.env

BUDGET=$(curl -sS -X POST "${SUPERGLUE_GATEWAY_URL}/v1/budgets" \
  -H "X-Superglue-Key: Bearer ${GATEWAY_MASTER_KEY}" \
  -H 'Content-Type: application/json' \
  -d '{"max_budget": 50.0, "duration_sec": 2592000, "enforce": true}')
echo "${BUDGET}"

# Use budget_id from the response.
curl -sS -X POST "${SUPERGLUE_GATEWAY_URL}/v1/profiles" \
  -H "X-Superglue-Key: Bearer ${GATEWAY_MASTER_KEY}" \
  -H 'Content-Type: application/json' \
  -d '{"name":"default","allowed_models":["openai:*","anthropic:*"],"budget_id":"<budget-id>"}'

# Use id from the profile response.
curl -sS -X POST "${SUPERGLUE_GATEWAY_URL}/v1/users" \
  -H "X-Superglue-Key: Bearer ${GATEWAY_MASTER_KEY}" \
  -H 'Content-Type: application/json' \
  -d '{"user_id": "me", "alias": "Me", "profile_id": "<profile-id>"}'

curl -sS -X POST "${SUPERGLUE_GATEWAY_URL}/v1/keys" \
  -H "X-Superglue-Key: Bearer ${GATEWAY_MASTER_KEY}" \
  -H 'Content-Type: application/json' \
  -d '{"name": "default", "user_id": "me"}'
```

Omit `allowed_models` on the key to copy the profile allowlist.
Store the returned plaintext key. The gateway shows it once.

## Env overrides

| Variable | Default |
|----------|---------|
| `AWS_PROFILE` | `mine` |
| `AWS_REGION` | `us-west-2` |
| `SUPERGLUE_EC2_INSTANCE_TYPE` | `t4g.micro` |
| `SUPERGLUE_EC2_VOLUME_GB` | `8` |
| `SUPERGLUE_TAILSCALE_HOSTNAME` | `superglue-gateway` |
| `SUPERGLUE_GATEWAY_PORT` | `8080` |
| `SUPERGLUE_CAPTURE_S3_BUCKET` | `superglue-gateway-capture` |
| `SUPERGLUE_EC2_INSTANCE_PROFILE` | `superglue-gateway-ec2` |
| `TAILSCALE_AUTHKEY` | required on first join |
| `GATEWAY_MASTER_KEY` | generated if unset |
| `SUPERGLUE_RESTORE_DB` | unset |
