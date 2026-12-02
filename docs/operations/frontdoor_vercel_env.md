# Frontdoor Environment Checklist

The managed frontdoor (`web/secure-landing/`) in hosted rollout environments reads its
configuration entirely from environment variables. When any of the variables
below are missing or stale, `/healthz` returns `503` with a structured `reason`
field that names the offender. This checklist enumerates every variable, how to
verify it, and the diagnostic the frontdoor emits when it is wrong.

The single most common production incident is a drift between
`TP_BACKEND_API_KEY` (frontdoor) and `TP_API_KEY` (backend); the resulting
`401` is surfaced as `503 config_failure` to every portal client. Treat the
two values as one secret, set them together, rotate them together.

## Required variables

| Variable | Required in | Purpose | `/healthz` reason if missing/wrong |
|----------|-------------|---------|-------------------------------------|
| `TP_FASTAPI_ORIGIN` | all envs | URL of the FastAPI origin used by `/healthz` and the v1 proxy. This is the runtime source of truth; `TP_BACKEND_ORIGIN` is not consumed by the managed frontdoor. | `backend_unreachable` |
| `TP_BACKEND_API_KEY` | all envs | API key the frontdoor presents to the backend. **Must equal backend `TP_API_KEY`.** | `missing_backend_api_key` (when empty) / `backend_auth_mismatch` (when wrong) |
| `TP_FRONTDOOR_USERS_JSON` *or* `TP_FRONTDOOR_USERS_FILE` | all envs | At least one configured user. JSON form is `[{"username":"…","password_hash":"…","access_email":"…","role":"admin"}]`. | `no_configured_users` |
| `TP_FRONTDOOR_SESSION_SCALING_MODE` | all envs | `single_instance` for SQLite. `multi_instance` or `ephemeral_runtime` only passes when Redis-backed sessions are explicitly configured. | `multi_instance_requires_external_session_store` / `ephemeral_runtime_requires_external_session_store` / `invalid_session_scaling_mode` |
| `TP_FRONTDOOR_SESSION_STORE` | when using Redis-backed sessions | `redis` for external session storage. Omit or set `sqlite` only for single-instance SQLite sessions. Unsupported values fail readiness. | `invalid_session_store_backend` |
| `TP_FRONTDOOR_REDIS_URL` | when `TP_FRONTDOOR_SESSION_STORE=redis` | `redis://` or `rediss://` URL for the frontdoor session Redis. Required for `multi_instance` and `ephemeral_runtime` rollout modes. | `missing_frontdoor_redis_url` / `session_store_unavailable` |
| `TP_FRONTDOOR_SESSION_DB` | when using SQLite sessions | Path to the SQLite session DB. Do not use SQLite for multi-instance hosted deployments. | `session_store_unavailable` |
| `TP_CF_ACCESS_TEAM_DOMAIN` | production | Cloudflare Access team domain (`https://<team>.cloudflareaccess.com`). Validated by the preflight; required when `TP_ALLOW_LOCAL_ACCESS_BYPASS` is unset. | `missing_access_team_domain` |
| `TP_CF_ACCESS_AUD` | production | Cloudflare Access JWT audience for the protected application. | `missing_access_audience` |
| `TP_FRONTDOOR_PUBLIC_ORIGIN` | when browsers reach the frontdoor through the Cloudflare Worker edge proxy, a tunnel, or a reverse proxy, and for any self-hosted start on a non-loopback hostname | The one origin browsers use, written exactly as a browser sends it in `Origin`, for example `https://portal.example.com`. Redirects are built on it and the same-origin check expects it; `Host` and forwarded headers are never consulted. Leave it unset when the public hostname is attached directly to the Vercel project. | `invalid_public_origin` (malformed) / `public_origin_conflicts_with_local_access_bypass` |

## Optional variables

| Variable | Default | Purpose |
|----------|---------|---------|
| `TP_FRONTDOOR_PREFLIGHT_DISABLE` | `0` | Hard escape hatch for the startup preflight. Use only for emergencies; never set in production. |
| `TP_ALLOW_LOCAL_ACCESS_BYPASS` | unset | Development-only bypass for Cloudflare Access verification. **Never set in production.** |
| `TP_NEXT_DIST_DIR` | unset | Override Next.js build output directory; rarely needed on Vercel. |
| `TP_PORTAL_RUM_ENABLED` | unset | Shared master kill switch for managed portal/bootstrap RUM and front-door RUM. Set to a truthy value before any RUM path can emit or proxy samples. |
| `TP_PORTAL_RUM_ROLLOUT_PERCENT` | `0` | Managed portal/bootstrap RUM rollout percentage. Does not govern landing, login, logout, or front-door proxy sampling. |
| `TP_FRONTDOOR_RUM_ENABLED` | unset | Independent flag for landing, login, logout, and front-door payloads submitted through the RUM proxy after `TP_PORTAL_RUM_ENABLED` is enabled. |
| `TP_FRONTDOOR_RUM_ROLLOUT_PERCENT` | `100` when front-door RUM is enabled | Independent front-door RUM sampling percentage. Values clamp to `0..100`; invalid values are treated as `0`. |

## Verification

After updating Vercel project environment variables and redeploying, confirm
the frontdoor reports green readiness:

```
curl -s https://<frontdoor-host>/healthz | jq '{ok, frontend, backend, checks}'
```

For a pulled Vercel snapshot, run the same contract locally:

```
TP_VERCEL_ENV_FILE=.vercel/.env.production.local make check-vercel-env
```

When the snapshot uses `TP_FRONTDOOR_USERS_FILE`, the checker validates that
the deployment declares a file-backed user source but does not require that
deployment-local path to exist on the reviewer's machine. Add
`--validate-user-file` when checking a local runtime env where the file should
be readable and contain at least one valid user.

For Redis-backed hosted sessions, the checker requires
`TP_FRONTDOOR_SESSION_STORE=redis` and an absolute `redis://` or `rediss://`
`TP_FRONTDOOR_REDIS_URL` before accepting `multi_instance` or
`ephemeral_runtime` scaling. Unsupported session store selectors and unsupported
scaling modes remain fail-closed.

For `TP_FRONTDOOR_PUBLIC_ORIGIN`, the checker accepts only the canonical form:
`https://`, a lower-case DNS name of at least two labels, an optional
non-default port, and nothing else. It prints the accepted origin so it can be
reviewed, because a well-formed but wrong value sends browsers to that host.
After every change, sign in once through the public hostname.

- Internationalized domains must use ASCII `xn--` labels. The checker uses
  the frontdoor's URL parser after checking that Node.js meets the
  [frontdoor's supported runtime range](../../web/secure-landing/package.json).
  Put a supported Node.js runtime on `PATH` when checking those origins.
- Scope the variable to the environment that serves that origin. On Vercel that
  is Production only: with it set, a preview or deployment URL redirects to the
  public origin and cannot sign in.
- The startup preflight does not run on Vercel, which does not use `npm start`.
  There, `/healthz` and this checker are the only places a bad value shows up.
- A malformed value is not honoured: the frontdoor behaves as if the variable
  were unset while `/healthz` returns `503`.

Expected shape when healthy:

```
{
  "ok": true,
  "frontend": "ready",
  "backend": { "ok": true, "status": 200 },
  "checks": {
    "backend": {
      "ok": true,
      "configured": true,
      "status": 200,
      "auth_status": 200,
      "reason": null
    },
    "access_config": { "ok": true, "mode": "cloudflare_access", "teamDomainConfigured": true, "audienceConfigured": true },
    "user_source":   { "ok": true, "userCount": <n> },
    "session_store": { "ok": true, "configured": true, "backend": "redis" },
    "session_scaling": { "ok": true, "backend": "redis", "mode": "multi_instance" },
    "public_origin": { "ok": true, "required": true, "configured": true, "reason": null }
  }
}
```

`checks.public_origin.configured` says whether a value is set; the value itself
is never echoed. If `checks.backend.reason` is non-null, the table above
identifies the missing configuration. `auth_status: 401` (with `status: 200`) means the upstream is
healthy but the configured `TP_BACKEND_API_KEY` does not match the backend's
`TP_API_KEY` — rotate them together.

## Related runbooks

- Local development: `scripts/dev/write_local_env.sh` writes a canonical
  `/tmp/tp-local-http-all-on.env` with the two API keys bound together. Source
  it in any shell that runs the backend or the frontdoor.
- Cloudflare tunnel: prefer a **named** tunnel (`cloudflared tunnel create …`)
  over a `trycloudflare.com` quick tunnel for production frontdoor origins.
  Quick tunnels rotate hostnames on every restart and are unstable over QUIC.
