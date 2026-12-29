# LLM Gateway

The superglue **LLM gateway** is an optional HTTP server (`gateway` feature) that sits between your applications and upstream LLM providers. It exposes an OpenAI-compatible API with governance features inspired by [any-llm-gateway](https://github.com/mozilla-ai/any-llm):

- **Virtual API keys** with per-key model allowlists (stored in SQLite)
- **Master key** for admin operations
- **Users and budgets** with lazy auto-reset
- **Usage analytics** (tokens, billed or estimated cost, attribution)

## Quick start

Build and run with the gateway feature:

```bash
cargo build --features gateway --release

export GATEWAY_MASTER_KEY="your-secure-master-key"
export OPENAI_API_KEY="sk-..."

superglue gateway serve \
  --addr 127.0.0.1:8080 \
  --db ./superglue-gateway.db
```

## CLI management

Manage the gateway via a local SQLite file or a remote HTTPS admin API.

**Local** (default): reads/writes `--db` (default `./superglue-gateway.db`).

**Remote**: pass `--url` and `--master-key` (or env `SUPERGLUE_GATEWAY_URL` / `GATEWAY_MASTER_KEY`):

```bash
export SUPERGLUE_GATEWAY_URL=https://gateway.myharn.sh
export GATEWAY_MASTER_KEY=...

superglue gateway --url "$SUPERGLUE_GATEWAY_URL" user list
superglue gateway --url "$SUPERGLUE_GATEWAY_URL" key create --user-id alice --model 'openai:*'
```

All manage commands accept `--output pretty|json`. Remote mode uses the same subcommands as local mode.

```bash
# Budgets
superglue gateway budget create --max-budget 10 --duration-sec 2592000
superglue gateway budget create --max-budget 50 --duration-sec 2592000 --enforce false  # track-only
superglue gateway budget list

# Profiles (model defaults, optional budget, optional reasoning cap)
superglue gateway profile create --name default \
  --model 'openai:*' --model 'anthropic:*' \
  --budget-id <budget-id>
superglue gateway profile list
superglue gateway profile update --id <profile-id> --model 'openai:*' --enabled true
superglue gateway profile delete --id <profile-id>

# Users (assign a profile to copy its budget onto the user)
superglue gateway user create --user-id alice --alias Alice --profile-id <profile-id>
superglue gateway user list
superglue gateway user update --user-id alice --profile-id <profile-id>

# Virtual keys (model flag is repeatable; omit --model to inherit from the user's profile)
superglue gateway key create --user-id alice
superglue gateway key create --user-id alice --model openai:gpt-4o-mini --model anthropic:*
superglue gateway key list
superglue gateway key update --id <key-id> --active false
superglue gateway key delete --id <key-id>

# Usage
superglue gateway usage list --user-id alice --limit 50
superglue gateway usage list --output json
superglue gateway usage prune-zero

# Models (allowed patterns for a key; master key shows unrestricted *)
superglue gateway model list
superglue gateway model list --key sgw-...
superglue gateway --url "$SUPERGLUE_GATEWAY_URL" model list
```

A **profile** stores allowed model patterns, an optional budget, and an optional
`max_reasoning_effort`. User budgets come only from the assigned profile —
there is no direct per-user budget assignment. Assigning a profile copies the
profile budget onto that user; clearing or deleting the profile clears the
user budget. Creating a key with no `--model` flags copies the user's enabled
profile models (and reasoning cap) onto the key. Existing keys keep their own
allowlist until you update them.

Key creation prints the plaintext secret **once** — store it immediately.

## Profile routes

A route makes the user standalone for Chat and Responses. The gateway ignores the model in the request. It serves the active step.

Each step has an exact `provider:model`, an optional USD cap, and an optional reasoning level. The first step with `users.spend < until_usd` is active. A missing cap means the rest of the budget window. Spend resets when that window resets.

One request can cross a cap. The next request uses the next step. When spend is past every cap, the gateway returns HTTP 429 with `route_exhausted`. The user budget can still return `budget_exceeded`.

The profile `max_reasoning_effort` clamps the step. The response `model` field is the served model.

Embeddings, audio, and System One keep the key allowlist. A route-only profile can create a key with no `--model`.

```bash
superglue gateway profile create --name sliding \
  --budget-id <budget-id> \
  --route '{"model":"openai:gpt-4o","until_usd":1,"reasoning_effort":"high"}' \
  --route '{"model":"openai:gpt-4o-mini","reasoning_effort":"low"}'

superglue gateway user create --user-id alice --profile-id <profile-id>
superglue gateway key create --user-id alice
```

`--clear-routes` removes the route. The profile must still have allowed models.

## Web admin

Build the gateway admin UI before building the gateway binary:

```bash
cd gateway-admin
npm ci
npm run build
cd ..
cargo build --features gateway --release
```

Open `https://gateway.example.com/admin` and sign in with `GATEWAY_MASTER_KEY`.
The key stays in the browser session and is sent to the gateway admin API.

## Authentication

Clients authenticate with either header (`X-Superglue-Key` takes precedence):

```
Authorization: Bearer <key>
X-Superglue-Key: Bearer <key>
```

- **Master key** — full admin access; completion requests must include `"user": "<user_id>"` in the JSON body
- **Virtual keys** — scoped to allowed models; usage is attributed to the key's linked user automatically

## Admin setup (HTTP API)

Alternatively, use the HTTP admin API while the server is running:

```bash
# Create a budget ($10/month, enforced)
curl -X POST http://localhost:8080/v1/budgets \
  -H "X-Superglue-Key: Bearer $GATEWAY_MASTER_KEY" \
  -H "Content-Type: application/json" \
  -d '{"max_budget": 10.0, "duration_sec": 2592000, "enforce": true}'

# Create a profile (models + budget defaults)
curl -X POST http://localhost:8080/v1/profiles \
  -H "X-Superglue-Key: Bearer $GATEWAY_MASTER_KEY" \
  -H "Content-Type: application/json" \
  -d '{"name":"default","allowed_models":["openai:*","anthropic:*"],"budget_id":"<budget-id>"}'

# Create a user with that profile (budget is copied from the profile)
curl -X POST http://localhost:8080/v1/users \
  -H "X-Superglue-Key: Bearer $GATEWAY_MASTER_KEY" \
  -H "Content-Type: application/json" \
  -d '{"user_id": "alice", "alias": "Alice", "profile_id": "<profile-id>"}'

# Create a virtual key (omit allowed_models to inherit from the user's profile)
curl -X POST http://localhost:8080/v1/keys \
  -H "X-Superglue-Key: Bearer $GATEWAY_MASTER_KEY" \
  -H "Content-Type: application/json" \
  -d '{"name": "alice-app", "user_id": "alice"}'
```

The plaintext key is returned **once** in the response. Store it securely.

## Model allowlist

Each virtual key requires at least one pattern in `allowed_models`:

| Pattern | Matches |
|---------|---------|
| `openai:gpt-4o-mini` | Exact model string |
| `openai:*` | Any OpenAI model |
| `*` | All models |

Keys with no allowlist rows are denied (explicit opt-in). The master key is unrestricted.

`GET /v1/models` returns concrete model ids. A scoped key expands each allowlist glob against the cached upstream catalog. The list omits a glob. The list omits a glob whose catalog fetch fails. The master key, or a `*` allowlist, returns the cached upstream model ids. The gateway fills that cache at startup. It fills the cache again every hour. `POST /v1/models/refresh` with the master key fetches the upstream lists now. A failed refresh keeps the previous list.

## Completions

```bash
curl -X POST http://localhost:8080/v1/chat/completions \
  -H "X-Superglue-Key: Bearer sgw-..." \
  -H "Content-Type: application/json" \
  -d '{
    "model": "openai:gpt-4o-mini",
    "messages": [{"role": "user", "content": "Hello!"}]
  }'
```

Models use the `provider:model` format (`openai:gpt-4o-mini`, `anthropic:claude-3-5-sonnet-20241022`, etc.).

Streaming is supported via `"stream": true`.

## Responses API

```bash
curl -X POST http://localhost:8080/v1/responses \
  -H "X-Superglue-Key: Bearer sgw-..." \
  -H "Content-Type: application/json" \
  -d '{
    "model": "openai:gpt-4o-mini",
    "input": "Hello!",
    "stream": false
  }'
```

OpenAI-compatible providers use `/v1/responses`. That set is OpenAI, xAI, Groq, OpenRouter, RunInfra, Vercel, and Amazon Bedrock. Anthropic is translated to the Messages API. TypeSafe is not a Responses provider. A proxy slug forwards the body to the registered base URL. Streaming uses `"stream": true` (SSE).

## Budget enforcement

- **enforce=true** — reject requests when `spend >= max_budget` (HTTP 429)
- **enforce=false** — track spend but never reject (track-only mode)
- Budgets reset lazily per user when `next_budget_reset_at` passes

### Budget holds

An enforced budget reserves an estimate before the provider call:

1. The gateway estimates the cost. Prompt tokens are the prompt characters divided by 4.
2. Completion tokens are added only when the client set `max_completion_tokens` or `max_output_tokens`.
3. The check rejects the request when `spend + held + estimate > max_budget`.
4. When the request finishes, `record_usage` replaces the hold with the billed cost.
5. A failed or cancelled request releases the hold.
6. A hold older than 15 minutes expires on the next reservation.

The reset of an expired window and the hold commit in one SQLite transaction.
Concurrent requests therefore cannot all pass the same remaining budget.

**Limit:** without `max_completion_tokens`, the hold covers only the prompt.
One long reply can still push spend above the limit. Set `max_completion_tokens` for a strict cap.

#### Example: a hold rejects a request before the provider call

1. Create an enforced budget of `$0.01`. Attach it to a profile, a user, and a key, as in [Admin setup](#admin-setup-http-api).
2. Send a request that asks for up to 100,000 completion tokens:

   ```bash
   curl -X POST http://localhost:8080/v1/chat/completions \
     -H "X-Superglue-Key: Bearer sgw-..." \
     -H "Content-Type: application/json" \
     -d '{
       "model": "openai:gpt-4o-mini",
       "max_completion_tokens": 100000,
       "messages": [{"role": "user", "content": "Hello!"}]
     }'
   ```

3. The gateway rejects the request with HTTP 429 and the `budget_exceeded` error. The estimate is 100,000 × $0.60 / 1M ≈ $0.06, which is more than $0.01.
4. Send the same request with `"max_completion_tokens": 200`. The estimate is less than $0.001, so the request reaches the provider.
5. After the reply, the user `spend` shows the billed cost. No hold stays behind.

## Embeddings

`POST /v1/embeddings` accepts an OpenAI-shaped body.
The model string is `provider:model`, or `provider:embedding:model` when the id must appear in an embedding catalog.
The gateway strips the `embedding:` tag before a direct provider call.

OpenAI-compatible providers use `/v1/embeddings`.
Amazon Bedrock uses `InvokeModel`.
Anthropic and TypeSafe do not embed.

## File transcription

`POST /v1/audio/transcriptions` and `POST /v1/speech/transcriptions` accept multipart audio.
OpenAI and Groq are proxied to `/v1/audio/transcriptions`.
xAI is proxied to `/v1/stt`.
A bare model that starts with `grok-voice` selects xAI.
The public response keeps `text`, `language`, and `duration`.
xAI word text is returned as `words[].word`.
OpenAI, Groq, and xAI support this call. Other providers return 400.
The body limit is 32 MB.
Do not log the audio bytes or the transcript.

The library helper is `audio::transcribe`.
The Rust example is `38_file_transcription`.
Its default models are `whisper-1` for OpenAI, `whisper-large-v3` for Groq, and `grok-voice-transcribe-2.0` for xAI.
The same 32 MB cap applies.
xAI is not a fallback when the requested provider has no key.

## Traffic capture

Build with `--features capture`.
Set `SUPERGLUE_CAPTURE_S3_BUCKET` or pass `--capture-s3-bucket` on `gateway serve`.
The gateway writes gzip NDJSON and can upload it to S3.
Admin routes are `GET /v1/capture/status`, `GET /v1/capture/records`, `GET /v1/capture/records/{request_id}`, and `POST /v1/capture/sync`.
`POST /v1/capture/sync` seals the open spool when it has data, then uploads every finished spool file.
Host setup is in [deploy/README.md](../deploy/README.md).

## Costing

USD on each usage row follows [Usage cost](#usage-cost).
Token counts come from the provider response.

## Provider credentials

Upstream provider API keys are loaded from environment variables on the server (`OPENAI_API_KEY`, `ANTHROPIC_API_KEY`, `XAI_API_KEY`, `GROQ_API_KEY`, `OPENROUTER_API_KEY` or `OPENROUTER_GATEWAY_KEY`, `RUNINFRA_GATEWAY_KEY`, `VERCEL_GATEWAY_KEY`, `AWS_BEARER_TOKEN_BEDROCK` or `BEDROCK_API_KEY`, `TYPESAFE_API_KEY`, `OPENAI_BASE_URL`, `TYPESAFE_BASE_URL`, `BEDROCK_BASE_URL`). Bedrock also reads `AWS_REGION` or `AWS_DEFAULT_REGION` when `BEDROCK_BASE_URL` is unset. Clients never see provider credentials.

## System One (TypeSafe)

TypeSafe is an evaluation API, not a chat model. Use `POST /v1/systemone` with `typesafe:jev-latest` (or a bare `jev-latest`). Do not send `typesafe:...` to `/v1/chat/completions` or `/v1/responses`.

```bash
curl -X POST http://localhost:8080/v1/systemone \
  -H "X-Superglue-Key: Bearer sgw-..." \
  -H "Content-Type: application/json" \
  -d '{
    "state": "Help! My payouts have been failing for 3 days.",
    "model": "typesafe:jev-latest",
    "questions": {
      "is_urgent": {
        "type": "noul",
        "instructions": "Does this convey urgency?"
      }
    }
  }'
```

Allowlist patterns use `typesafe:jev-latest` or `typesafe:*`. Token usage is recorded. Cost is `$0.00` until a TypeSafe rate exists.

## Decisions (OpenAI)

OpenAI Decisions is an evaluation API, like System One. Use `POST /v1/decisions` with `openai:gpt-6-luna` (or a bare `gpt-6-luna`). A question is a `predicate`, a `choice`, or a `score`. Do not send this body to `/v1/chat/completions` or `/v1/responses`.

```bash
curl -X POST http://localhost:8080/v1/decisions \
  -H "X-Superglue-Key: Bearer sgw-..." \
  -H "Content-Type: application/json" \
  -d '{
    "input": "I was charged twice for the same order.",
    "model": "openai:gpt-6-luna",
    "questions": [{
      "type": "choice",
      "name": "department",
      "instructions": "Which department should handle this complaint?",
      "choices": [
        {"value": "billing", "description": "Payments and refunds."},
        {"value": "technical", "description": "Product problems."}
      ]
    }]
  }'
```

Allowlist patterns use `openai:gpt-6-luna` or `openai:*`. Token usage is recorded. Cost is `$0.00` until an OpenAI Decisions rate exists.

## API reference

Proxy routes accept a body up to 32 MB.
Admin routes require the master key.
Capture routes exist only in a `capture` build.

| Method | Path | Auth | Purpose |
| --- | --- | --- | --- |
| GET | `/health` | none | Liveness |
| GET | `/health/ready` | none | Readiness. Pings the database. |
| GET | `/admin/` | none | Admin UI. The browser sends the master key to the API. |
| POST | `/v1/chat/completions` | any key | Chat completions |
| POST | `/v1/responses` | any key | Responses API |
| POST | `/v1/embeddings` | any key | Embeddings |
| POST | `/v1/audio/transcriptions` | any key | File transcription |
| POST | `/v1/speech/transcriptions` | any key | Same transcription handler |
| POST | `/v1/systemone` | any key | TypeSafe System One |
| POST | `/v1/decisions` | any key | OpenAI Decisions |
| GET | `/v1/models` | any key | Allowed models from the cache |
| POST | `/v1/models/refresh` | master | Fetch upstream model lists now |
| POST, GET | `/v1/keys` | master | Create or list virtual keys |
| PATCH, DELETE | `/v1/keys/{id}` | master | Update or delete a key |
| POST, GET | `/v1/users` | master | Create or list users |
| PATCH, DELETE | `/v1/users/{id}` | master | Update or delete a user |
| POST, GET | `/v1/budgets` | master | Create or list budgets |
| PATCH, DELETE | `/v1/budgets/{id}` | master | Update or delete a budget |
| POST, GET | `/v1/profiles` | master | Create or list profiles |
| PATCH, DELETE | `/v1/profiles/{id}` | master | Update or delete a profile |
| GET | `/v1/usage` | master | Usage rows |
| GET | `/v1/usage/summary` | master | Usage summary |
| DELETE | `/v1/usage/zero-cost` | master | Delete `$0.00` usage rows |
| GET | `/v1/budget-resets` | master | Budget reset log |
| GET | `/v1/providers` | master | Builtin providers |
| POST, GET | `/v1/proxy-providers` | master | Create or list proxy providers |
| PATCH, DELETE | `/v1/proxy-providers/{slug}` | master | Update or delete a proxy |
| GET | `/v1/capture/status` | master | Capture status. Requires `capture`. |
| GET | `/v1/capture/records` | master | Capture index. Requires `capture`. |
| GET | `/v1/capture/records/{request_id}` | master | One capture record. Requires `capture`. |
| POST | `/v1/capture/sync` | master | Seal the open spool and upload finished files. Requires `capture`. |

## Usage cost

The gateway stores USD on each usage row in this order:

1. OpenRouter and Vercel: `GET /v1/generation?id=` `data.total_cost` when the lookup succeeds
2. Billed amount on the completion usage object (`cost`, `cost_usd`, or `total_cost`)
3. Static rates in `src/costing/mod.rs` (GPT, Claude, Grok, DeepSeek)
4. `$0.00` only when none of those exist

A failed generation lookup does not fail the user request. The gateway then uses the inline billed amount or the table.

## Proxy providers

A proxy provider is a self-hosted OpenAI-compatible server.
Callers address it as `slug:model`.

```bash
superglue gateway proxy create \
  --slug homelab \
  --base-url http://127.0.0.1:11434 \
  --api-key "$HOMELAB_KEY"

superglue gateway proxy list
superglue gateway proxy update --slug homelab --enabled false
superglue gateway proxy delete --slug homelab
```

Local and remote writes need `GATEWAY_MASTER_KEY`. The gateway uses that key to encrypt the upstream API key.

Leave `--api-key` unset when the server does not use a bearer token.
`--clear-api-key` removes a stored token.
Leave the `/v1` suffix off `--base-url`.

```bash
curl -X POST http://localhost:8080/v1/proxy-providers \
  -H "X-Superglue-Key: Bearer $GATEWAY_MASTER_KEY" \
  -H "Content-Type: application/json" \
  -d '{"slug":"homelab","base_url":"http://127.0.0.1:11434","api_key":"secret","enabled":true}'
```

The admin UI can create, edit, and delete proxies on the Providers page.

A proxy request uses the stored bearer token. It does not send the caller key.
The gateway does not follow redirects from a proxy upstream.
Cost is the billed amount on the usage object, or `$0.00` when that amount is absent.
Proxy calls do not use the static price table or `GET /v1/generation`.

## SQLite

The gateway uses a single SQLite file (WAL mode) for keys, users, budgets, and usage logs. Default path: `./superglue-gateway.db`.

Virtual key secrets are stored as SHA-256 hashes only. Key verification uses constant-time comparison.
