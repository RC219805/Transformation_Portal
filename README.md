[![CI](https://github.com/RC219805/Transformation_Portal/actions/workflows/build.yml/badge.svg?branch=main)](https://github.com/RC219805/Transformation_Portal/actions/workflows/build.yml)
[![APEX Performance](https://github.com/RC219805/Transformation_Portal/actions/workflows/apex_performance.yml/badge.svg?branch=main)](https://github.com/RC219805/Transformation_Portal/actions/workflows/apex_performance.yml)
[![Python](https://img.shields.io/badge/python-3.11%2B-brightgreen.svg)](https://www.python.org/)
[![License](https://img.shields.io/badge/license-Proprietary-red.svg)](#license)
[![Release](https://img.shields.io/github/v/release/RC219805/Transformation_Portal?sort=semver)](https://github.com/RC219805/Transformation_Portal/releases)

# Transformation Portal

Transformation Portal processes architectural and real-estate photographs through depth estimation, depth-guided finishing, and artifact verification. Run it from the command line or use the authenticated browser portal to configure and monitor jobs, inspect eligible outputs, and export approved photographs.

**Lux Depth V3 is the production default and rollback path.** Unified Lux Depth exposes newer photographic workflows through a common CLI and Python API. Unified, V5, and V6 have independent opt-in controls for managed execution.

## Quick start

From a repository checkout, run the following with Git, Make, and Python 3.11 or later. Python 3.12 is used in the core CI lane. `make install-core` creates `.venv` as needed, installs the pinned core and development dependencies, and installs the local package in editable mode.

```bash
make install-core
./.venv/bin/python -m transformation_portal.lux_depth_v3 --help
./.venv/bin/lux-depth --help
```

For a V3 plan, place a test photograph under `input_images/`. This command validates the inputs and configuration and prints the canonical execution plan without loading a model or creating an output directory.

```bash
./.venv/bin/lux-depth-v3 \
  --input-dir ./input_images \
  --output-dir ./output/lux-v3 \
  --depth-backend da3 \
  --plan
```

For inference, install the separate DA3 runtime with `./scripts/setup/install_da3_runtime.sh --profile baseline` and follow the [V3 CLI guide](docs/cli/LUX_DEPTH_V3_CLI_GUIDE.md) for device, model, and output options. Core setup covers planning, the local API, and contract tests. See the [setup guide](docs/guides/SETUP_GUIDE.md) for platform prerequisites and optional runtimes. Use `make check-environment` to diagnose the full local stack.

To install a specific tagged source release into an existing virtual environment, replace `<release-tag>` with a tag from [GitHub Releases](https://github.com/RC219805/Transformation_Portal/releases). For the checkout's pinned dependency set, check out the tag and use `make install-core` there.

```bash
.venv/bin/python -m pip install "git+https://github.com/RC219805/Transformation_Portal.git@<release-tag>"
```

## Photographic workflows

| Goal | Entry point | Result |
| --- | --- | --- |
| Run the production baseline | [`lux-depth-v3`](docs/cli/LUX_DEPTH_V3_CLI_GUIDE.md) | Depth, optional normal/roughness/ambient-occlusion maps, and configured enhancement with execution evidence. |
| Process original photographs end to end | [`lux-depth process`](docs/reference/LUX_DEPTH.md#plan-and-run-original-photographs) | Governed DA3 Metric inference and V6 finishing with a float master, 16-bit sRGB TIFF, draft PNG, depth products, and retained inference evidence. |
| Generate depth and optional Materials evidence | [`lux-depth infer`](docs/reference/LUX_DEPTH.md#materials-retained-finishing-and-research) | V5 inference with optional source-bound MaterialsV4 evidence and response policy. |
| Finish retained inference | [`lux-depth finish`](docs/reference/LUX_DEPTH.md#materials-retained-finishing-and-research) | V6 grading and depth products from a complete, verified V5 generation with no applied Materials response. Finishing requires no neural runtime. |
| Verify an existing generation | [`lux-depth verify`](docs/reference/LUX_DEPTH.md) | Independent verification using the supported generation's recorded plan. Follow the V3 guide for V3 evidence. |

The [Unified Lux Depth reference](docs/reference/LUX_DEPTH.md) covers CLI and Python use, color handling, managed workflow limits, and replay. The versioned [V4](docs/reference/LUX_DEPTH_V4.md), [V5](docs/reference/LUX_DEPTH_V5.md), and [V6](docs/reference/LUX_DEPTH_V6.md) interfaces and [MaterialsV4 tooling](docs/guides/MATERIALS_V4.md) are documented separately. For Unified, V5, and V6, automatic color preparation uses supported source metadata. Ambiguous untagged PNG/TIFF requires an explicit encoding decision. Verified output establishes the recorded execution or replay result. Photographic acceptance requires review of representative production inputs and outputs.

## Managed browser portal

The Next.js front door serves `/`, `/login`, and the protected `/portal`. It uses server-side credentials to reach the FastAPI orchestrator. FastAPI also serves a direct-debug portal for local troubleshooting.

- **Overview** shows execution readiness. **Build** previews the current configuration and submits jobs. Managed Build allocates a fresh authorized output directory when you commit a new input or accept a staged upload. You can also supply an authorized destination.
- **Operate** follows job state, logs, and indexed outputs. **Review** supports photographic inspection, explicit decisions, separate revisions, and verified approved-set export for eligible jobs when configured.
- Managed Unified supports `process` and `infer`. Durable upload and job-submission receipts and managed native Materials revisions have independent, default-off controls. Follow the [managed staging runbook](docs/deployment/managed_paid_pilot_staging_runbook.md) and the [photographic review guide](docs/reference/PHOTOGRAPHIC_REVIEW_DELIVERY.md) for deployment and qualification.

### Start locally

After core setup, use Node 22.x at version 22.23.5 or later. Install front-door dependencies and start the backend in the first terminal.

```bash
./scripts/setup/ensure_node_version.sh
(cd web/secure-landing && npm ci)
make dev-write-env
source /tmp/tp-local-http-all-on.env
make run-backend-local
```

When `http://127.0.0.1:8000/ready` responds successfully, start the front door from the repository root in a second terminal. `make seed-frontdoor-user` initializes the development-only sign-in fixture on first setup.

```bash
source /tmp/tp-local-http-all-on.env
make seed-frontdoor-user
make run-frontdoor-local
```

Open [local sign-in](http://localhost:3000/login). See the [local development runbook](docs/operations/local_dev.md) for the fixture, logs, and stack launcher. The [secure front door quickstart](docs/guides/PORTAL_SECURE_FRONTDOOR_QUICKSTART.md) covers public origins and hosted configuration. Local Docker Compose settings are described in [`.env.example`](.env.example).

| Endpoint | What it checks |
| --- | --- |
| FastAPI `GET /healthz` and `GET /ready` | Backend health. |
| Front door `GET /healthz` | Front-door health, including checks for backend reachability and auth wiring. |
| FastAPI `GET /v1/readiness` | Execution prerequisites by pipeline. |

For API envelopes, preview and job routes, and readiness details, use the [Portal and Orchestrator Quickstart](docs/guides/PORTAL_ORCHESTRATOR_QUICKSTART.md). Confirm model inference and artifact production by inspecting a completed run and its verified outputs.

## Depth Models: Production and Research Tiers

- **DA3 Metric** (`da3_metric`) is the default governed V3 model and uses Apache-2.0 model terms. The V3 DA3 depth products are relative. Later photographic workflows retain model-native depth estimates and record calibration separately.
- **DA3 Research** (`da3-research`) requires an explicit non-commercial acknowledgment. Select it with `--model-key da3-research` in the V3 CLI or `model_key="da3-research"` in Python. **Apple Depth Pro** (`depth_pro`) also requires acceptance of Apple's research license. See the [V3 CLI guide](docs/cli/LUX_DEPTH_V3_CLI_GUIDE.md) and [DA3 research model decision](docs/architecture/ADR-015-da3-1-1-non-commercial-research-tier.md) for the selectors and terms.
- The isolated DA3 baseline can authorize V3 cache reuse only with the governed runtime identity on native Apple Silicon and Python 3.11. `make install-ml-core` manages the separate Apple Silicon ML-core lock. See the [setup guide](docs/guides/SETUP_GUIDE.md) for advanced Apple Silicon bootstrap-profile work.

## Validation and performance

| To check | Run |
| --- | --- |
| Local Python smoke and regression tests | `make test-fast` |
| Orchestrator HTTP and job contracts | `make test-orchestrator-contract` |
| Managed front-door contracts and build | `make test-frontdoor-contract` after the Node setup above |
| Unified Lux, successor, and Materials contracts | `make test-lux-depth-contract` |
| A running local backend | `make validate-orchestrator-http` with the local environment sourced |
| The managed browser flow | `make validate-frontdoor-browser` with the browser prerequisites in [AGENTS.md](AGENTS.md) |

APEX uses synthetic workloads on PRs and pushes. Real DA3 qualification uses a manual CPU run with 20 independent batches per recipe. Managed native Materials has a separate resource qualification path. See the [performance guide](docs/performance/README.md), [APEX contract](docs/apex/APEX_CONTRACT.md), [performance gate policy](docs/performance/GATE_POLICY.md), [published performance dashboard](https://rc219805.github.io/Transformation_Portal/), and [managed native resource qualification](docs/reference/PHOTOGRAPHIC_REVIEW_DELIVERY.md#managed-native-resource-qualification).

## Documentation

| Area | Start here |
| --- | --- |
| Maintained docs and architecture | [Documentation index](docs/README.md), [documentation map](docs/governance/DOCUMENTATION_MAP.md), [architecture overview](docs/architecture/ARCHITECTURE.md) |
| APIs and automation | [API Documentation](docs/api/), [machine-mode JSON contract](docs/api/MACHINE_MODE_CONTRACT.md), [CLI reference](docs/cli/CLI_REFERENCE.md) |
| Formats and related imaging tools | [Supported file formats](docs/guides/SUPPORTED_FILE_FORMATS.md), [PBR processor](docs/guides/PBR_PROCESSOR_QUICKSTART.md), [FastVLM advisory captioning](docs/runtimes/fastvlm.md), [architectural PDF context extraction](docs/guides/CONTEXT_AWARE_RENDERING.md) |
| Repository development | [Maintainer guide](AGENTS.md), [dependency locks](requirements/README.md), [CI workflow matrix](docs/ci/WORKFLOW_MATRIX.md) |

For schema-versioned metadata output, substitute a local camera file in this example.

```bash
./.venv/bin/python scripts/test_metadata_extraction.py --json extract ./input_images/image.CR2
```

The [documentation catalog](docs/governance/DOCUMENTATION_CATALOG.md) records current classifications, reviewed source baselines, and scoped successors. The [September 12 documentation refresh audit](docs/governance/DOCUMENTATION_REFRESH_AUDIT_2026-09-12.md) remains dated evidence.

## License

The repository is proprietary and licensed for limited private, non-commercial evaluation. Commercial use, redistribution, production or hosted use, and use of repository materials for ML or automated extraction are subject to the restrictions in [LICENSE](LICENSE). Third-party models and dependencies have their own terms.

## Support and contact

Richard Cheetham · Carolwood Estates · RACLuxe Division

[info@racluxe.com](mailto:info@racluxe.com) · [GitHub Issues](https://github.com/RC219805/Transformation_Portal/issues)

Last Updated: 2026-12-04
