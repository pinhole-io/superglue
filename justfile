# Gateway build and deploy (Tailscale-only ARM64 EC2).
# The release binary embeds gateway-admin/dist. Build the admin UI before cargo.

target_dir := env("CARGO_TARGET_DIR", justfile_directory() / "target")
target := "aarch64-unknown-linux-gnu"
zig_target := "aarch64-unknown-linux-gnu.2.39"
binary := target_dir / target / "release" / "superglue"
features := "gateway,capture"

# List recipes
[private]
default:
    @just --list

# Run a recipe from this directory. Same names as `just superglue` at the repo root.
superglue *args:
    just --justfile "{{justfile()}}" --working-directory "{{justfile_directory()}}" {{args}}

# Build the admin UI. The gateway binary embeds gateway-admin/dist.
admin:
    npm ci --prefix "{{justfile_directory()}}/gateway-admin"
    npm run build --prefix "{{justfile_directory()}}/gateway-admin"

# Cross-build the ARM64 release binary for t4g.micro. Rebuilds the admin UI first.
build: admin
    #!/usr/bin/env bash
    set -euo pipefail
    if [[ "$(uname -m)" == "aarch64" ]]; then
      cargo build --locked --release --features {{features}} --manifest-path "{{justfile_directory()}}/Cargo.toml" --bin superglue
    else
      CARGO_TARGET_AARCH64_UNKNOWN_LINUX_GNU_RUSTFLAGS="" \
        cargo zigbuild --locked --release --features {{features}} --target {{zig_target}} --manifest-path "{{justfile_directory()}}/Cargo.toml" --bin superglue
    fi

# Install the current binary on the existing Tailscale host. Rebuilds the admin UI first.
redeploy *args: build
    #!/usr/bin/env bash
    set -euo pipefail
    bin="{{binary}}"
    if [[ "$(uname -m)" == "aarch64" ]]; then
      bin="{{target_dir}}/release/superglue"
    fi
    SUPERGLUE_LOCAL_BINARY="${bin}" "{{justfile_directory()}}/deploy/setup-server.sh" {{args}}

# Provision the t4g.micro host, join Tailscale, and install the gateway. Rebuilds the admin UI first.
provision: build
    #!/usr/bin/env bash
    set -euo pipefail
    bin="{{binary}}"
    if [[ "$(uname -m)" == "aarch64" ]]; then
      bin="{{target_dir}}/release/superglue"
    fi
    SUPERGLUE_LOCAL_BINARY="${bin}" "{{justfile_directory()}}/deploy/deploy.sh"
