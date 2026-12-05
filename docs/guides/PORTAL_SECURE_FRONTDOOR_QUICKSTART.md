# Portal Secure Front Door Quickstart

See [Portal Edge Hardening Implementation Standard](../architecture/PORTAL_EDGE_HARDENING_IMPLEMENTATION_STANDARD.md)
for the repo-owned cache, header, auth-boundary, and validation baseline that
governs this quickstart.

## Topology

The secure front door is a separate Node app in `web/secure-landing/`.

- Browser traffic goes to the front door on one origin.
- The front door proxies `/portal` and `/v1/*` to FastAPI server-to-server.
- The backend API key stays on the front door and is never exposed to the browser in managed mode.
- The front door serves `GET /` directly; FastAPI remains the backend system of record for `GET /ready` and `/v1/*`.
- `GET /healthz` is the managed front-door health contract; FastAPI `GET /ready` remains the shallow backend liveness contract and is not mirrored under `/api/*` by default.

In production, place the front door behind Cloudflare Access and keep the
FastAPI origin off the public browser path. The current hosted rollout can use
the frontdoor-only Cloudflare Worker as the public edge proxy; its
`FRONTDOOR_ORIGIN` points at the managed Next frontdoor origin and must stay out
of normal browser traffic. The Worker keeps every upstream request on that
configured origin, including paths with repeated slashes or backslashes; only
the incoming path and query are copied. Session cookies and Access assertions
are forwarded to the configured frontdoor, with redirects returned to the
browser rather than followed by the Worker.

Behind the Worker, a tunnel, or any reverse proxy, the front door cannot learn
the browser's origin from the request: its runtime resolves its own listener or
deployment host instead. Set `TP_FRONTDOOR_PUBLIC_ORIGIN` to the origin browsers
use. Without it, redirects point at the front door's internal address and
sign-in, sign-out, and `/v1/*` writes fail the same-origin check. The rule is
defined in ["Trusted Host And Proxy Trust"](../architecture/PORTAL_EDGE_HARDENING_IMPLEMENTATION_STANDARD.md#trusted-host-and-proxy-trust).

## Opt-in photographic jobs

The existing Build workflow exposes `lux-depth-v5` with separate photographic
controls and server-backed preview/readiness checks. V3 remains the default.
Enable V5 only on matching, migrated Postgres/Redis API and worker deployments;
follow [managed V5 setup](../reference/LUX_DEPTH_V5.md#managed-job-execution).
V4 is the execution foundation and a separate CLI comparison path, not an
additional managed pipeline selector. Newly prepared V5 plans provide verified,
bounded sRGB PNG previews in Review alongside their precision TIFF/NPY downloads;
legacy plans retain their original output inventory.

Managed artifact URLs preserve reserved characters in filenames by encoding
each path segment. Literal filename characters must not be interpreted as URL
fragments or queries; existing artifact links remain the retrieval authority.
For authenticated artifact GETs, the front door selects backend streaming so
previews and downloads stay on the browser's origin. Browser-supplied delivery
headers are stripped. Backend authorization and verified inventory checks still
apply; see the [artifact delivery contract](PORTAL_ORCHESTRATOR_QUICKSTART.md#endpoints).

## Required Environment

Create front-door env vars from `web/secure-landing/.env.example`.
The repository root `.env.example` is the Docker/FastAPI template; it is not a
replacement for the front-door template because the Node app has separate proxy,
Cloudflare Access, user-source, and session-store settings.

```bash
export TP_FASTAPI_ORIGIN="http://127.0.0.1:8000"
export TP_BACKEND_API_KEY="replace-with-strong-backend-token"
export TP_FRONTDOOR_USERS_FILE="/absolute/path/to/frontdoor-users.json"
export TP_FRONTDOOR_SESSION_DB="/tmp/transformation-portal-frontdoor-sessions.db"
export TP_FRONTDOOR_SESSION_SCALING_MODE="single_instance"
export TP_CF_ACCESS_TEAM_DOMAIN="https://your-team.cloudflareaccess.com"
export TP_CF_ACCESS_AUD="replace-with-access-application-aud"
export TP_ALLOW_LOCAL_ACCESS_BYPASS=0
```

Notes:
- `TP_FRONTDOOR_USERS_FILE` is the v1 credential source and should point to a secret-managed JSON file containing an array of `{ username, password_hash, access_email, role }`.
- `TP_FRONTDOOR_USERS_JSON` remains available only as a local-dev and test fallback when a file is not supplied.
- `TP_CF_ACCESS_TEAM_DOMAIN` must point at the Cloudflare Access team domain used to mint `Cf-Access-Jwt-Assertion`.
- `TP_CF_ACCESS_AUD` must match the Access application audience tag for this front door.
- `TP_FRONTDOOR_SESSION_SCALING_MODE=single_instance` uses SQLite and is only appropriate for single-instance runtime posture.
- Hosted multi-instance or ephemeral runtime posture requires `TP_FRONTDOOR_SESSION_STORE=redis` plus `TP_FRONTDOOR_REDIS_URL=redis://...` or `rediss://...`; unsupported store selectors and unsupported scaling modes intentionally fail readiness.
- `TP_ALLOW_LOCAL_ACCESS_BYPASS=1` is for local development only and is honored only when `NODE_ENV=development`.
- Production login expects a valid `Cf-Access-Jwt-Assertion`, a matching username/password pair, and issuer/audience validation against the configured Access team domain and audience tag.
- Development uses an HTTP-safe `tp_session` cookie. Production uses `__Host-tp_session` with `Secure`.
- `TP_FRONTDOOR_PUBLIC_ORIGIN` is the one origin browsers reach the front door on, for example `https://portal.example.com`. Leave it unset for loopback development and for a deployment whose runtime already sees the public URL, such as a Vercel project with the public hostname attached directly. Set it when browsers arrive through the Cloudflare Worker edge proxy, a tunnel, or a reverse proxy, and for any self-hosted start reached on a non-loopback hostname.
- Write the value exactly as a browser sends it in `Origin`: `https://`, a lower-case DNS name, an optional non-default port, and nothing else. A path, trailing slash, upper-case letter, IP literal, or `localhost` is rejected, not corrected.
- When the variable is set, sign-in works through that origin only. A browser on loopback, the raw origin URL, a preview URL, or a second hostname is redirected to it and cannot sign in. Set it only for the environment that serves that origin.
- A malformed value, or any value while the local Access bypass is active, is not honoured: the front door behaves as if it were unset and `/healthz` fails with `invalid_public_origin` or `public_origin_conflicts_with_local_access_bypass`.
- A well-formed but wrong value sends browsers to that host. After every change, sign in once through the public hostname.

A successful `/ready` or frontdoor `/healthz` response does not prove that a
processing job ran. `/v1/readiness`, a resolved plan, successful inference, and
verified output artifacts are separate evidence levels.

## Runtime Requirements

The front door is a Node app.

- Required runtime: Node `22.x`, minimum `22.23.5` (the [November 2026 security release](https://nodejs.org/en/blog/release/v22.23.5)).
- Install, dev, test, build, and start fail fast below that security floor or outside Node 22.x. Install the latest patched 22.x release; `.nvmrc` intentionally keeps the rolling `22` selection.
- Runtime guardrails also verify native addons like `better-sqlite3` and `argon2` before the front door boots.

If you use `nvm`, the app includes `.nvmrc`:

```bash
cd web/secure-landing
nvm install 22
nvm use 22
```

Use the official Node distribution matching the Frontdoor contract CI job when
regenerating CSS ownership evidence. Its report records exact gzip sizes;
Homebrew Node can link a different zlib and produce a different compressed size
for identical CSS. A gzip-only freshness failure is a toolchain mismatch, not a
reason to relax the CSS hash, architecture, or asset-budget checks. For example,
the reviewed [Frontdoor contract run for PR #2231](https://github.com/RC219805/Transformation_Portal/actions/runs/38994338160/job/117283441929) used official Node `22.23.3`. Current CI pins official Node `22.23.5`; use that runtime for current regeneration:

```bash
cd web/secure-landing
nvm install 22.23.5
nvm use 22.23.5
npm ci
npm run build:portal
node scripts/check-portal-css-architecture.mjs --write-ownership-report
npm run lint:css
npm run test:coverage
```

FastAPI still needs its own backend secret for machine and proxy authentication:

```bash
export TP_API_KEY="replace-with-strong-backend-token"
export TP_BACKEND_API_KEY="$TP_API_KEY"
```

## Optional RUM Pilot Knobs

M1 measurement is additive, default-off, and protected by both a hard enable flag
and a deterministic rollout percentage.

```bash
export TP_PORTAL_RUM_ENABLED=0
export TP_PORTAL_RUM_ROLLOUT_PERCENT=0
export TP_FRONTDOOR_RUM_ENABLED=0
export TP_FRONTDOOR_RUM_ROLLOUT_PERCENT=0
export TP_PORTAL_RUM_LOG_PATH="/absolute/path/to/portal-rum.jsonl"
export TP_PORTAL_EVENT_LOG_PATH="/absolute/path/to/portal-events.jsonl"
```

Notes:
- `TP_PORTAL_RUM_ENABLED=0` keeps `/v1/portal/rum` in success/no-op mode and keeps `features.rumTelemetry=false` on both bootstrap surfaces.
- `TP_PORTAL_RUM_ROLLOUT_PERCENT=0` keeps managed portal/bootstrap RUM disabled even when the hard flag is on.
- `TP_FRONTDOOR_RUM_ENABLED=0` independently disables landing, login, logout, and front-door payloads submitted through the RUM proxy after the shared hard flag is on.
- `TP_FRONTDOOR_RUM_ROLLOUT_PERCENT=0` samples out front-door RUM even when both hard flags are on.
- When RUM is on, the front door caps `/v1/portal/rum` bodies at 16 KiB and answers larger ones with `413 REQUEST_TOO_LARGE` without contacting FastAPI. The client header allowlist covers `Accept` and `Content-Type`. The proxy also supplies trace and forwarding context and backend credentials.
- `TP_PORTAL_RUM_LOG_PATH` is optional. When set, FastAPI appends PII-free JSONL records for the pilot summary CLI.
- `TP_PORTAL_EVENT_LOG_PATH` is optional. When set, FastAPI appends PII-free portal event JSONL for viewer, review, and stream telemetry evidence.
- Direct-debug rollout stability reuses `TP_PORTAL_DIRECT_DEBUG_COHORT_KEY`.
- Managed rollout stability uses the authenticated actor identity already present on the front door; raw usernames and emails are not stored in the RUM sink.
- Bounded pilot rollout is governed by the `Approved with Conditions` sign-off packet at `docs/compliance/PORTAL_TELEMETRY_PRIVACY_SIGNOFF.md`; revise that packet before adding any new telemetry event family, metadata key, marker cookie, storage key, rollout knob, sink behavior, or retention posture.

## Optional Review Surface Pilot Knobs

The review-surface split and in-portal viewer stay additive and default-off.
Both rollouts use the same deterministic cohort hashing path as the RUM pilot.

```bash
export TP_PORTAL_ARTIFACT_VIEWER_MODAL_ROLLOUT_PERCENT=0
export TP_PORTAL_REVIEW_SURFACE_DEFER_ROLLOUT_PERCENT=0
```

Notes:
- `TP_PORTAL_ARTIFACT_VIEWER_MODAL_ROLLOUT_PERCENT=0` keeps `features.artifactViewerModal=false` on both bootstrap surfaces and leaves review actions on the raw-link path.
- `TP_PORTAL_REVIEW_SURFACE_DEFER_ROLLOUT_PERCENT=0` keeps `features.reviewSurfaceDeferred=false`, so the split review asset is prefetched after bootstrap instead of deferred to review/operate entry.
- Roll back either pilot by setting the corresponding percentage back to `0` and redeploying the managed front door and/or backend origin that serves `/portal/bootstrap`.
- Cohort expansion should move in bounded steps and record the operator owner, rollout date, rollback owner, and target percentage in the deployment notes for the change.

## Optional FastVLM Captioning Pilot Knobs

FastVLM advisory captioning controls stay additive and default-off. The portal
feature appears only when the backend enable flag is on and the rollout cohort
matches.

```bash
export TP_PORTAL_FASTVLM_CAPTIONING_ENABLED=0
export TP_PORTAL_FASTVLM_CAPTIONING_ROLLOUT_PERCENT=0
```

Notes:
- `TP_PORTAL_FASTVLM_CAPTIONING_ENABLED=0` keeps `features.fastVlmCaptioning=false` on `/portal/bootstrap` and keeps captioning controls hidden.
- `TP_PORTAL_FASTVLM_CAPTIONING_ROLLOUT_PERCENT=0` keeps the UI hidden even when the hard flag is on.
- Enabled cohorts can request FastVLM advisory sidecars through config preview and job creation; disabled cohorts receive the `captioning_feature_disabled` field error.
- FastVLM remains subprocess-only metadata. Missing runtime paths are preview warnings, not quality-gate failures, and captions never satisfy Materials V3 or run-card validation gates.

## Optional Staged Upload Pilot Knobs

Staged uploads stay additive and default-off. Build exposes file and folder
controls for Lux Depth V3, Lux Depth V5, Lux Depth V6, and Archive Gate A. The controls become
available when the backend enable flag is on and the rollout cohort matches.

```bash
export TP_PORTAL_UPLOAD_STAGING_ENABLED=0
export TP_PORTAL_STAGED_UPLOADS_ROLLOUT_PERCENT=0
export TP_PORTAL_UPLOAD_ROOT="/tmp/transformation-portal/uploads"
export TP_PORTAL_MAX_UPLOAD_REQUEST_BYTES=1048576
export TP_PORTAL_UPLOAD_MAX_FILES=256
export TP_PORTAL_UPLOAD_MAX_FIELDS=32
export TP_PORTAL_UPLOAD_MAX_PART_BYTES=1048576
export TP_PORTAL_UPLOAD_TTL_SECONDS=86400
export TP_PORTAL_UPLOAD_CAPTURE_METADATA_ENABLED=0
```

Notes:
- `TP_PORTAL_UPLOAD_STAGING_ENABLED=0` keeps `features.stagedUploads=false` on both bootstrap surfaces and returns typed `404 not found` from `POST /v1/uploads/staging`.
- `TP_PORTAL_STAGED_UPLOADS_ROLLOUT_PERCENT=0` keeps the controls disabled even when the backend route is enabled.
- `TP_PORTAL_UPLOAD_ROOT` must stay within `TP_ALLOWED_INPUT_ROOTS`. In pilot tenant mode, place staging under the intended tenant's workspace or CAS root so the returned input directory passes tenant admission.
- Applying a successful file or folder upload in managed Build sets Input Directory and provisions a fresh, authorized Output Directory. Staging and directory creation leave job dispatch to the operator.
- `TP_PORTAL_MAX_UPLOAD_REQUEST_BYTES` is route-specific and does not change the existing `/v1/jobs` request-size ceiling.
- Each multipart part's header block is capped at 16 KiB (not configurable). Larger or unparseable part headers return typed `400` with reason `invalid_multipart_payload`.
- `TP_PORTAL_UPLOAD_TTL_SECONDS` is the age at which legacy TTL cleanup can remove an unreferenced staged batch. An input directory inside or above the batch protects it. After an interrupted staging operation leaves a batch without a receipt, legacy cleanup waits for both the TTL and one hour. The request-correlated upload ledger governs batches that carry its marker or lock identity.
- `TP_PORTAL_UPLOAD_CAPTURE_METADATA_ENABLED=0` keeps the capture metadata artifact on the empty-array path until the extraction pilot is explicitly enabled.


### Request-correlated upload recovery

Apply the additive `0010_upload_receipts` migration after
`0009_job_submissions` before deploying the matching Postgres backend. The
ledger reads are required for new job admission, including keyless requests,
even while correlated writes are disabled. Deploy backend reads before the
matching client. Enable new
correlated writes separately with `TP_PORTAL_UPLOAD_RECEIPTS_ENABLED=1`; the
default is disabled. The managed capability requires the current signed tenant
and composite Access-email/portal-username identity plus Postgres operational
storage. Direct-debug and informational actor headers grant no receipt access.

`POST /v1/uploads/staging` accepts an optional canonical UUID in
`X-TP-Upload-Request-ID`. Its successful response retains the existing upload
staging envelope. A duplicate scoped ID returns `409` before multipart parsing
or another batch; this header does not make upload bodies replayable.
`GET /v1/uploads/staging/receipts/{request_id}` returns
`tp.orchestrator.upload_receipt.v1` with `request_id`, `status` (`pending`,
`ready`, `expired`, or `unknown`) and a staging `receipt` only when verified
ready. Unknown or missing evidence is not proof that a POST was rejected.
Every lookup rechecks current tenant/path authority and exact retained bytes.
Before publishing ready, the writer verifies the same completion seal and exact
input inventory used by lookup. Unexpected entries, symlinks and multiply-linked
files fail closed. Recovery metadata, including its completion seal, retains
its 4 MiB per-file ceiling; uploads
whose metadata exceeds that ceiling return `413` without publishing ready. The
writer uses the configured upload file limit; later lookup uses the exact sealed
count, so reducing that setting does not invalidate an accepted receipt.

Recovery covers API-process restart on the same intact filesystem and database.
It does not promise host/power-loss persistence, storage synchronization, or
resumption of an incomplete upload. Browser cancellation stops client waiting;
it does not revoke a running staging thread or delete a completed batch. The
server retains streams and its stable cross-process lock until the worker and
completion transaction finish. A sealed filesystem completion can be reconciled
after a crash before its database-ready update.

Completion and new job admission check expiry against fresh database time after
acquiring the matching ledger-row locks. Expiry at that check prevents
publishing ready or admitting a new job. Receipt lookup returns the existing `expired`
status with a null receipt; a staging POST whose completion expires returns
`409 CONFLICT` with `details.reason=upload_expired`. These responses do not
authorize automatically repeating an upload POST.

The existing TTL and cleanup loop remain in force. Ledger-owned batches require
an atomic deletion claim under the stable filesystem lock and ledger-row lock.
Retained job references prevent deletion, including jobs admitted without a
submission key. Admission pins every distinct staged batch named by read inputs,
including input/archive aliases, photographic manifests and sidecars, nested or
metadata paths, and ancestor directories, from both the submitted and effective
request. Matching uses absolute server-owned ledger locators, independent of
the process working directory. Portal-relative read selectors resolve against
the server application's `REPO_ROOT`; client root fields and headers cannot
replace that base. Tracked inputs require verified tenant scope
and must be ready and unexpired; trusted and keyless calls do not bypass this
requirement. Frozen plans
and physical bindings retain their exact read locators; legacy archive admission
also retains the read defaults from its server-built command. Command output
fields never pin a batch. For frozen Materials constituents, the read-set pass
snapshots only SHA/size-bound evidence JSON within existing `MaterialLimits`
(at most 1 MiB per descriptor) and frozen resource bounds. It runs before global
capacity locks; accepted submission replays return before these reads. The API
drains the background read after cancellation. This pass does not open or decode
NPY masks or initialize models.

Older retained jobs without exact frozen read-set references conservatively
retain the parent namespace of a recognized `materials_manifest`. That
retention-only fallback can overretain batches until job removal and cannot
reconstruct historical mask inputs. New admissions use the precise frozen read
set.

Admission locks batches in a stable order in the same
transaction. Cleanup also protects retained nested and ancestor selectors.
Failed deletion remains fenced for retry by the existing loop, including a
partial deletion that removed its marker. Such a retry requires the ledger's
deleting claim and stable lock; a stale worker cannot republish ready. Permanent
lock identities keep markerless ledger remnants out of legacy cleanup. They
live outside deletable batch directories and are not reused. Do not remove
lock files manually.

Rollback disables new writes with `TP_PORTAL_UPLOAD_RECEIPTS_ENABLED=0` and
restarts the serving process. Keep the additive schema, receipt reads and
ownership-aware cleanup for outstanding attempts; no down-migration is required.
A recovered receipt requires explicit operator acceptance before replacing the
current input path and provisioning its output directory. Never automatically
repeat the staging POST.

Validate the restart/concurrency/fencing lane against a dedicated migrated
`*_test` Postgres database:

```bash
TP_UPLOAD_RECEIPT_TEST_DATABASE_URL=postgresql+asyncpg://tp:tp_dev_password@127.0.0.1:5432/tp_upload_recovery_test make test-upload-recovery-services
```

The lane covers cancellation ownership, sealed-completion recovery, duplicate
requests, retained-job pinning and bounded cleanup fairness. It uses no Redis
queue or model runtime and is not host/power-loss qualification.

### Browser transfer reconciliation

The portal waits for a verified server response before adding a submitted run.
When job-submission receipts are enabled by signed backend bootstrap, each POST
uses an actor-scoped opaque request key. A lost or malformed response triggers
bounded GET-only receipt checks, then an explicit **Check status** action. An
unknown outcome never permits an automatic second POST. An intentionally changed
draft requires a separate, explicit confirmation and retains the earlier attempt.

Upload cancellation stops the browser transport and reconciles its outcome.
Server staging may continue. The portal keeps both paths until you accept
the recovered upload. Acceptance applies the recovered input and provisions
a fresh managed output directory. Without receipt capability, an uncertain
upload remains unresolved and the portal keeps both paths.

Only opaque attempt IDs, actor-scope digests and creation times enter bounded
tab storage (at most 16 entries). Request bodies, private Review drafts, upload
paths and credentials are not stored there. Access uncertainty masks recovered
results; a fresh authorized GET is required before revealing them again. Session
recovery never replays a POST.

Implemented timeout candidates are 30 seconds for the complete job response,
90 seconds without upload progress, 120 seconds after transfer, and 60 seconds
of receipt polling before manual status checks. Controlled-clock and browser
regressions cover stalled responses, cancellation, unknown outcomes and late
receipts. These tests are not representative transfer-latency measurements;
qualify these candidates on the intended staging environment before capability
enablement. Keep new backend capabilities disabled until their release gates
pass. Existing route paths, selectors and successful API envelopes are retained.

### Loaded runs and logs

Operate searches the currently loaded run IDs and workflow names. State filters
compose with that search; runs sort newest first, with run ID breaking timestamp
ties. Filtering keeps the selected run in the inspector, even when it falls
outside the results. Use **Clear filters** to restore the loaded list and return
focus to search.

From the inspector's **Logs** tab, use **Search or export loaded logs** to jump
to the full buffer. Search, pause/resume following, copy, download and clear
operate on the existing browser buffer of at most 1,200 lines. Pausing preserves
scroll position while new lines continue to arrive. Copy and download include
the entire loaded buffer. Clearing affects only that local buffer. These actions
use the buffer already in the browser.

Build retains its workflow values and steps. Friendly workflow labels and saved
browser-profile provenance clarify the existing controls; compact layouts keep
editing text accessible and recovery dialogs scroll within short screens.

## Upgrade activation and acceptance

The [upgrade closeout (#2334)](https://github.com/RC219805/Transformation_Portal/pull/2334) records
the activation contract. Keep the following capabilities default-off until their
deployment and acceptance gates pass:

- `TP_JOB_SUBMISSION_RECOVERY_ENABLED=0`,
  `TP_PORTAL_UPLOAD_RECEIPTS_ENABLED=0` and
  `TP_PHOTO_REVIEW_THUMBNAILS_ENABLED=0` remain the rollout defaults.
- Apply `0010_upload_receipts` before deploying the matching Postgres backend,
  including deployments that keep receipt writes off or use keyless jobs.
- The retained `88ed65aa` native campaign is source-invalid for this code. Review and
  bind the current descriptor/read-set and role-authority source closure, then
  run and retain fresh CPU and mixed-workload qualification before native enablement.
  Keep native admission and Materials capability flags off until qualified.
- Provide a real authorized staging environment, credentials and deployment
  target/URL, then pass `make validate-frontdoor-deployment-gate` with those
  settings. Record deployment evidence for that exact target and serving source.
- Actual Safari/iOS/VoiceOver and operator/photographic acceptance remain
  open release gates. Retain explicit operator sign-off before rollout.

## Local Development

From the repository root, create the local shared environment once. The writer
reuses its existing backend key unless explicitly asked to rotate it. Review the
all-on feature defaults before using this local development fixture.

```bash
make dev-write-env
source /tmp/tp-local-http-all-on.env
make run-backend-local
```

In a second terminal at the same repository root, load the same environment
before starting the front door. Exports in the first terminal are not inherited
by an independently opened terminal.

```bash
source /tmp/tp-local-http-all-on.env
./scripts/setup/ensure_node_version.sh
if [[ -n "${TP_FRONTDOOR_USERS_JSON:-}" ]]; then
  unset TP_FRONTDOOR_USERS_FILE
elif [[ ! -e "${TP_FRONTDOOR_USERS_FILE}" ]]; then
  make seed-frontdoor-user
fi
make run-frontdoor-local
```

The shared environment explicitly sets `TP_FRONTDOOR_USERS_FILE`, so this flow
does not trigger the launcher's automatic seeding. The guard above creates the
missing disposable local fixture only when no inline users are configured; it
preserves an existing credential file. When inline users are configured, this
example unsets the exported file path because file-based configuration otherwise
takes precedence over `TP_FRONTDOOR_USERS_JSON`. The launcher auto-seeds only when both
`TP_FRONTDOOR_USERS_FILE` and `TP_FRONTDOOR_USERS_JSON` are unset. Run
`make seed-frontdoor-user` directly only when you intend to create or replace the
selected local fixture; do not point it at a production credential file.

For the combined local wrapper, `make dev-start` writes/sources the environment
and replaces the existing local stack via `stop_local_stack.sh` before launching
both services. Its logs are `/tmp/tp-backend.log` and `/tmp/tp-frontdoor.log`.
Use it only when replacing those local processes is intended.

Open `http://localhost:3000/`.

The canonical launcher:
- exports the known-good local managed env (`NODE_ENV=development`, `TP_ALLOW_LOCAL_ACCESS_BYPASS=1`)
- pins the supported SQLite session posture with `TP_FRONTDOOR_SESSION_SCALING_MODE=single_instance`
- reuses `TP_API_KEY` as `TP_BACKEND_API_KEY` when needed
- auto-seeds `/tmp/tp-frontdoor-users.json` with `smoke-admin` / `correct horse battery staple` when no explicit `TP_FRONTDOOR_USERS_FILE` or `TP_FRONTDOOR_USERS_JSON` is configured
- verifies FastAPI readiness first
- refuses to start if `localhost:3000` is already occupied instead of letting Next.js drift to `:3001`

The canonical local credential bootstrap:
- `make seed-frontdoor-user` writes a single-user JSON fixture to `TP_FRONTDOOR_USERS_FILE` when you override it, or to `/tmp/tp-frontdoor-users.json` by default
- `TP_FRONTDOOR_USERS_FILE`, `TP_FRONTDOOR_USERNAME`, and `TP_FRONTDOOR_PASSWORD` override the built-in local bootstrap defaults; they are not required for the canonical local path
- it defaults `access_email` to `<username>@local.invalid` and `role` to `admin`
- it overwrites stale local fixture content instead of relying on fragile inline `node -e` snippets

Route ownership:
- `GET /` serves the public Dynamic Neural Access homepage, even for authenticated operators.
- `GET /login` serves the separate login page with the video background and boots the anonymous session cookie that binds the hidden CSRF token before credential submission.
- `GET /portal` proxies the existing FastAPI portal UI.
- `GET /portal/video/*` proxies the portal background video asset with cache-friendly headers.
- `GET /portal/bootstrap` returns the managed-mode bootstrap contract for the browser UI.
- `/v1/*` stays same-origin at the front door and is proxied to FastAPI with server-side secret injection.
- `GET /healthz` reports front-door readiness plus backend reachability.
- `GET /healthz` now returns structured readiness checks under `checks.backend`, `checks.access_config`, `checks.user_source`, `checks.session_store`, `checks.session_scaling`, and `checks.public_origin`; required production failures return `503`.

Static front-door assets:
- `/brand/dna-symbol-dark.svg` and `/brand/dna-symbol-light.svg` for compact brand marks on dark and light front-door surfaces
- `/brand/dna-lockup-dark.svg` and `/brand/dna-lockup-light.svg` for explicit full-logo lockups on homepage hero and login shells
- `/video/dna-loop.mp4` as the canonical branded loop for homepage and login

Managed portal-served brand assets:
- `/portal/assets/brand/dna-symbol-dark.svg`
- `/portal/assets/brand/dna-symbol-light.svg`

Brand contract notes:
- Front-door assets use explicit `symbol` and `lockup` variants instead of the older generic `dna-mark-*` naming.
- Portal-served assets are limited to mirrored `symbol` variants in this tranche and must remain allowlisted through `config/portal_asset_manifest.json`.

## Portal Modes

The operator UI now supports two modes:

- `managed`
  - Served through the front door.
  - Hides the API key input.
  - Clears stored browser API keys.
  - Sends CSRF headers on unsafe requests.
  - Uses same-origin `/v1/*` without browser-visible backend credentials.
- `managed_unavailable`
  - Fail-closed managed state used when `/portal/bootstrap` cannot establish a valid managed session.
  - Keeps the API key input disabled and hidden.
  - Clears stored browser API keys and blocks privileged dispatch actions until managed auth recovers.
  - Treats `401/403` bootstrap failures as session/auth failures and redirects back to `/login`.
- `direct_debug`
  - Served directly from the FastAPI origin for local troubleshooting.
  - Keeps API-key entry in page memory only; reloads require re-entry.
  - Never reads or writes credentials in local or session storage. Legacy
    `tp_api_key` entries are removed independently from both stores when accessible.
  - Must not be treated as the normal production browser path.

FastAPI now exposes `GET /portal/bootstrap` for standalone `direct_debug` startup. The front door exposes its own `GET /portal/bootstrap` for managed mode.

Managed bootstrap and managed `/v1/*` responses now echo `traceparent`. The
front door forwards a browser-supplied `traceparent` upstream unchanged, and
FastAPI mints one when the browser does not supply a valid value.

Managed `/v1/*` proxy requests cancel their backend fetch when the browser
disconnects. SSE forwarding preserves event bytes and backpressure, cancels the
backend stream when its reader disconnects, and propagates backend stream errors
instead of turning a truncated response into a clean end of stream. Upstream
error bodies replaced by managed error envelopes are closed before returning.

If the FastAPI shell returns `429` during `/portal` entry, the front door shows
retryable backend recovery with HTTP `503` and preserves `Retry-After` when
provided. Managed `/v1/*` responses retain the upstream `429` status, error
envelope, and retry headers so the portal can apply its existing retry behavior.

## Portal Workspace

The four workspace routes remain `?view=overview|build|operate|review`.
Overview provides run and draft actions; Operate places the queue, inspector,
and artifacts alongside each other on wide screens; Review gives more space
to artifacts. Phone layouts keep all four navigation links in one row.
The queue and inspector display succeeded jobs at 100% even if their final
progress event was missed; other states retain the reported progress value.

Startup feature flags control capability exposure; they do not rewrite saved
Build drafts. Review restored settings before preview or dispatch.

Overview separates backend connectivity from draft dispatch readiness. Its
readiness and next-action text use the same guard as the dispatch button;
a reachable backend does not make a pending or rejected preview ready. Checks
show blocking issues separately from advisories. The capability summary counts
active and available options for the current workflow. Expand **Other workflows
and tools** for V3-only controls, other pipelines, and command-line tools.

In managed tenant mode, paths must satisfy the tenant boundary: its workspace,
CAS, or a specifically approved shared runtime location, as applicable to the
field. An unauthorized saved local path is rejected with HTTP 403
and `tenant_path_outside_workspace`; the preview identifies the field to correct
in Build. This is a path validation failure, not a request to sign in again or
enter a browser API key. Authentication failures continue to fail closed.

The Paths step keeps module-specific guidance visible beside validation errors.
Use server folders approved for the workspace; relative example defaults do not
authorize access. When you commit a new Input Directory or apply a staged upload
in managed Build, the server creates a fresh Output Directory and fills its path.
In tenant mode the destination is under the tenant workspace's `outputs`
directory, which must be allowed by `TP_ALLOWED_OUTPUT_ROOTS`. If allocation
fails, retry it from Paths or enter an authorized destination. You can override
the destination while allocation is pending. V5, V6, and Unified photography require
the destination to be separate from sources and manifest directories. Archive
prompts distinguish the source archive, its index, and rights-manifest evidence.
Retrieve verified job artifacts in Review. The current preview still validates
the resolved paths before dispatch.

For external workers, mount the tenant output root at the same absolute path on
the API and workers and run them under the same effective filesystem identity.
Allocated folders are private to that identity. Track abandoned allocations as
part of output storage usage and confirm that no job references a directory
before removing it.

For a rolling deployment, update the frontdoor asset allowlist first, then
deploy the matching API and worker. Roll back the API and worker before
reverting the frontdoor. Reload the portal after a rollback.

Build starts with four steps: Configure, Paths, Outputs, and Dispatch. Pipeline
and saved-profile controls sit beside the active step on wide screens and
stack above it on smaller screens. Next names the destination step and moves
keyboard focus to its step button. The last step is a location, not evidence
that dispatch is authorized: preview, readiness, and access checks still own
the launch button's enabled state.

Preview status remains visible while **Draft & validation details** is closed.
Expand it for draft, preview, and dispatch guidance. Connection settings and
runtime/license details remain separately expandable. A failed artifact image
falls back to metadata; **Inspect** offers the existing preview retry flow,
and download remains available when the artifact URL can be resolved.

The portal's local CSS includes a base reset for box sizing, margins, borders,
and form typography. Component styles own workspace layout; do not add flex
utilities that override the Operate grid. Rebuild with `npm run build:portal`
from `web/secure-landing`, and run `npm run lint:css` and
`npm run test:browser:a11y` after layout changes. The browser suite covers
light/dark layouts at 320, 390, 768, 1280, and 1440 pixels, step focus,
blocked dispatch, and image failures. These refinements are always on and
can be reverted with their source, generated assets, and CSS evidence files;
they introduce no new feature flags or auth/route contracts.

## Cloudflare Production Notes

- Put the front door behind Cloudflare Tunnel + Access.
- Keep the FastAPI origin non-public or otherwise inaccessible to end-user browsers.
- Production authentication must be driven by `Cf-Access-Jwt-Assertion`, not by convenience headers such as `cf-access-authenticated-user-email` or `x-access-email`.
- The front door verifies the Access JWT against `${TP_CF_ACCESS_TEAM_DOMAIN}/cdn-cgi/access/certs`, requires the normalized issuer derived from `TP_CF_ACCESS_TEAM_DOMAIN`, requires `TP_CF_ACCESS_AUD`, and treats the JWT `email` claim as the canonical Access identity.
- Convenience headers may be logged or inspected after successful JWT validation, but they are not trusted as identity on their own and are never valid authentication fallbacks.
- If Cloudflare Tunnel is used, require origin-side Access enforcement as well:

```yaml
originRequest:
  access:
    required: true
    teamName: <your-team-name>
    audTag:
      - <Access-application-audience-tag>
```

- Keep app-side JWT verification enabled even when Tunnel origin enforcement is active.
- Do not route normal browser traffic directly to FastAPI.
- If the front door is hosted on Vercel, Cloudflare must still front the user-facing hostname, the app must continue to verify the Access JWT, and deployment or preview URLs must be protected with equivalent controls such as Vercel Deployment Protection.
- If the front door is published through the Cloudflare Worker edge proxy, the Worker deployment URL must also be Access-protected and must not serve the real homepage or login shell unauthenticated.
- Whenever the Worker edge proxy, a Cloudflare Tunnel hostname, or another reverse proxy is the public entry, set `TP_FRONTDOOR_PUBLIC_ORIGIN` on the front door to the user-facing origin, for that environment only. On Vercel, scope it to the Production environment so preview deployments keep resolving their own URL.
- Deployment URL protection is distinct from production-domain coverage. Configure the appropriate Cloudflare Access or Vercel Deployment Protection scope for the environment you are validating; protecting only one URL is not sufficient for a production-domain rollout.
- Treat this posture as a predeploy requirement before any internet-reachable staging or production environment, not as a post-launch hardening task.
- SQLite sessions support only `TP_FRONTDOOR_SESSION_SCALING_MODE=single_instance`.
- Redis-backed frontdoor sessions support `single_instance`, `multi_instance`, and `ephemeral_runtime` when `TP_FRONTDOOR_SESSION_STORE=redis` and `TP_FRONTDOOR_REDIS_URL` are configured.
- Unsupported session store selectors, missing Redis URLs, and invalid scaling modes still fail `/healthz` on purpose.

## Validation

Validation prerequisites for every local managed frontdoor run:

- Switch the frontdoor shell to patched Node `22.x` (minimum `22.23.5`) first.
  `web/secure-landing` ships `.nvmrc` with rolling `22`, and
  install/test/build/start fail fast below the security floor or outside that major.
- If the shell previously used another Node major, rebuild the native modules
  under Node `22.x` before running frontdoor checks:

```bash
cd web/secure-landing
nvm use 22
npm rebuild better-sqlite3 argon2
```

- Run local browser smoke against `http://localhost`, not `http://127.0.0.1`,
  because the browser-smoke harness defaults to `http://localhost:3000` and
  same-origin CSRF validation requires the exact origin to match, so
  `127.0.0.1` and `localhost` are different origins.
- Treat Node `25.x` failures as unsupported-runtime/tooling failures unless the
  same command also fails under Node `22.x`.

Front door checks:

```bash
cd web/secure-landing
nvm use 22
cd ../..
make test-frontdoor-contract
```

Worker request security contracts (Node 22, no dependency install required):

```bash
npm --prefix cloudflare/transformationportal-worker test
```

The Frontdoor contract CI job runs these tests for Worker changes as well as
frontdoor changes.

Portal contract checks:

```bash
make test-portal-contract
```

When `TP_PORTAL_RUM_LOG_PATH` is configured and the pilot has collected samples,
summarize the JSONL sink with:

```bash
python tools/portal_rum_summary.py --input /absolute/path/to/portal-rum.jsonl
```

The summary groups by auth mode, route, view, and cohort bucket, then prints p75
LCP/INP/CLS, bootstrap timings, queue request timings, and SSE reconnect counts.

For the RFC evidence package, summarize RUM plus optional viewer-event evidence with:

```bash
python tools/portal_modernization_evidence.py \
  --rum-log /absolute/path/to/portal-rum.jsonl \
  --event-log /absolute/path/to/portal-events.jsonl \
  --operator-hours 8
```

Manual shared-deployment posture gate:

```bash
TP_FRONTDOOR_GATE_ENVIRONMENT="staging" \
TP_FRONTDOOR_GATE_FRONTDOOR_URL="https://portal.example.com" \
TP_FRONTDOOR_GATE_CF_ACCESS_TEAM_DOMAIN="https://your-team.cloudflareaccess.com" \
TP_FRONTDOOR_GATE_DEPLOYMENT_TARGET="cloudflare-worker" \
TP_FRONTDOOR_GATE_DEPLOYMENT_URL="https://transformationportal.<account>.workers.dev" \
TP_FRONTDOOR_GATE_CONFIRM_FASTAPI_NON_PUBLIC=1 \
make validate-frontdoor-deployment-gate
```

Notes:
- This gate is a manual predeploy control. It does not reconfigure Cloudflare or Vercel for you.
- The gate validates edge posture at rollout time. It does not replace app-side Cloudflare Access JWT verification.
- Use `TP_FRONTDOOR_GATE_DEPLOYMENT_TARGET=vercel` with `TP_FRONTDOOR_GATE_DEPLOYMENT_URL=https://<deployment>.vercel.app` for Vercel deployment protection checks. The legacy `TP_FRONTDOOR_GATE_VERCEL_DEPLOYMENT_URL` variable still maps to the Vercel target.
- If FastAPI has a public URL, set `TP_FRONTDOOR_GATE_FASTAPI_PUBLIC_URL` instead of `TP_FRONTDOOR_GATE_CONFIRM_FASTAPI_NON_PUBLIC=1`.
- The gate fails closed for ambiguous frontdoor, Worker, or Vercel responses; only clearly protected responses pass.

Browser smoke with isolated local backend + managed front door:

```bash
cd web/secure-landing
nvm use 22
cd ../..
make validate-frontdoor-browser
```

That target launches isolated local backend and managed front-door runtimes and
auto-seeds the canonical smoke credentials for the managed front-door runtime it
creates. No manual username/password exports are required for the standard local
path.

Equivalent direct commands remain available if you want to run the underlying
checks manually:

```bash
cd web/secure-landing
nvm use 22
npm test
TP_NEXT_DIST_DIR=.next-build-verify npm run build
```

If you want to launch the standalone build locally without Cloudflare Access,
do that in a separate shell after the backend is ready and the local credential
fixture exists:

```bash
make seed-frontdoor-user
cd web/secure-landing
NODE_ENV=development \
TP_ALLOW_LOCAL_ACCESS_BYPASS=1 \
TP_FASTAPI_ORIGIN=http://127.0.0.1:8000 \
TP_BACKEND_API_KEY="${TP_BACKEND_API_KEY:-$TP_API_KEY}" \
TP_FRONTDOOR_USERS_FILE=/tmp/tp-frontdoor-users.json \
TP_FRONTDOOR_SESSION_DB=/tmp/transformation-portal-frontdoor-sessions-standalone.db \
TP_FRONTDOOR_SESSION_SCALING_MODE=single_instance \
TP_NEXT_DIST_DIR=.next-build-verify \
npm run start
```

For local standalone runs, keep `NODE_ENV=development` and
`TP_ALLOW_LOCAL_ACCESS_BYPASS=1`; otherwise the front door treats Cloudflare
Access as required and `/healthz` fails closed until `TP_CF_ACCESS_TEAM_DOMAIN`
and `TP_CF_ACCESS_AUD` are configured.

If you want standalone validation with the production auth posture instead of
the local bypass, keep `NODE_ENV=production`, supply
`TP_CF_ACCESS_TEAM_DOMAIN` + `TP_CF_ACCESS_AUD`, and run it behind HTTPS (or an
equivalent trusted edge) so the secure-cookie flow remains valid. Also set
`TP_FRONTDOOR_PUBLIC_ORIGIN` to that HTTPS origin: a standalone start resolves
its own listener address, so sign-in from any other hostname is refused without
it.

If you want browser smoke against an already running managed front door, run it
from the repo root and point it at that instance instead of
`--spawn-local-frontdoor`:

```bash
TP_FRONTDOOR_BASE_URL="https://portal.example.com" \
TP_FRONTDOOR_USERNAME="replace-with-operator-username" \
TP_FRONTDOOR_PASSWORD="replace-with-operator-password" \
python scripts/validation/validate_frontdoor_browser_smoke.py
```

If you point the browser smoke at an already running or non-local managed
front-door instead of `--spawn-local-frontdoor`, continue to pass
`TP_FRONTDOOR_USERNAME` and `TP_FRONTDOOR_PASSWORD` explicitly.

For local managed smoke validation, use `http://localhost:3000` rather than
`http://127.0.0.1:3000`; the browser smoke defaults to that origin and the
front door's same-origin CSRF validation requires an exact origin match, so
`127.0.0.1:3000` and `localhost:3000` are different origins.

For release validation, prefer running the browser smoke against
`TP_NEXT_DIST_DIR=.next-build-verify npm run start` after building with the
same `TP_NEXT_DIST_DIR=.next-build-verify` value, not only against `next dev`.
The start wrapper launches the standalone build output and preserves the
production-like cookie posture. Local HTTP login validation still needs
HTTPS (or equivalent), plus `TP_FRONTDOOR_PUBLIC_ORIGIN` set to that origin, if
you want to exercise the full auth flow outside `next dev`.

FastAPI contract gate:

```bash
make test-orchestrator-contract
```

Manual GitHub predeploy workflow:
- Use `.github/workflows/frontdoor-deployment-gate.yml` via `workflow_dispatch` for shared staging or production rollouts.
- Bind `staging` runs to `frontdoor-staging` and `production` runs to `frontdoor-production`.
- Configure GitHub environment reviewers so deployment approval happens before the live gate executes.

Direct-debug portal browser smoke:

```bash
python scripts/validation/validate_portal_browser_smoke.py
```
