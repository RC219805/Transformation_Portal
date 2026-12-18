# LuxDepthV6 managed photography, grading, and depth maps

LuxDepthV6 is an opt-in photographic successor. Managed
portal/API jobs accept original photographs, run governed V5 inference, and
finish the retained result with explicit grading, SDR rendering, and depth
products. By default, the standalone CLI finishes an existing, independently
verified V5 generation without new inference. Both paths reconstruct a
conservative photographic baseline from retained original pixels and native
depth. A separate standalone Depth Pro option accepts original photographs for
explicitly acknowledged non-commercial research, with model-estimated meter
maps and grading that abstains from depth edits. LuxDepthV3 remains the
production default and rollback path.

V6 establishes reproducible processing and output verification. Representative
photographic quality, calibrated color accuracy, and production acceptance remain
unestablished. Its display transforms are local versioned recipes, not ACES,
AgX, camera profiling, or HDR delivery.

## Retained-source requirements

Keep the complete V5 output directory described in the
[V5 operator guide](LUX_DEPTH_V5.md). V6 verifies its canonical execution plan,
completion evidence, full artifact inventory, array geometry, and replayed image
products before admission. Verification binds retained bytes; it does not
independently authenticate those pixels against the original camera file.

A V5 generation with applied Materials responses is rejected: that generation
does not retain all masks needed to replay those operations independently.
Abstained Materials responses must also have zero reported changes. Calibration,
source ICC bytes, alpha, unavailable sky, and native-depth validity remain bound
to the V5 source evidence.

V6 uses the upstream strength, clarity, and precision settings. Guided
reconstruction additionally requires persistent native surfaces. A photograph
with any nonopaque alpha sample abstains from depth reconstruction because the
upstream model proxy does not account for transparency. Explicit grading still
applies to its fully opaque pixels; nonopaque pixels remain unchanged in the
unbounded graded master. Display rendering can change RGB for delivery while
preserving the alpha samples.

## Standalone plan, run, and verify

Run from the repository root with the supported core environment. V6 uses the
existing NumPy, Pillow, SciPy, tifffile, and imagecodecs dependencies. Retained
finishing requires neither a new model download nor an ML runtime; managed
fresh inference requires the governed DA3 runtime described below.

Choose an existing V5 generation and a new, disjoint V6 output directory whose
parent already exists:

```bash
TP_V6_PARENT=/absolute/output-v5
TP_V6_OUTPUT=/absolute/output-v6

PYTHONPATH=src ./.venv/bin/python -m transformation_portal.lux_depth_v6 \
  --input-dir "$TP_V6_PARENT" --output-dir "$TP_V6_OUTPUT" \
  --exposure-stops 0.25 --saturation 1.05 --render perceptual_srgb --plan

PYTHONPATH=src ./.venv/bin/python -m transformation_portal.lux_depth_v6 \
  --input-dir "$TP_V6_PARENT" --output-dir "$TP_V6_OUTPUT" \
  --exposure-stops 0.25 --saturation 1.05 --render perceptual_srgb

PYTHONPATH=src ./.venv/bin/python -m transformation_portal.lux_depth_v6 \
  --input-dir "$TP_V6_PARENT" --output-dir "$TP_V6_OUTPUT" --verify
```

`--plan` reads and verifies the parent but creates no output. Running the same
controls against the same retained parent and processing implementation produces
the same canonical plan. The CLI prints that plan with a trailing newline; its
reported SHA-256 covers the canonical JSON bytes without that output newline.
Execution prints `plan_sha256`; supply that value as
`--expected-plan-sha256 <digest>` with `--verify` when verifying an exact intended
plan. The existing output is allowed only for verification. A failed attempt
keeps its partial directory for inspection and requires a new output directory
for a subsequent run.

Installing the current source also exposes `lux-depth-v6`. The module invocation
above remains available when an existing checkout environment has not refreshed
its console scripts. Python callers can prepare once and execute that exact
immutable carrier:

```python
from pathlib import Path

from transformation_portal.lux_depth_v6 import GradeRecipe, LuxDepthV6Request, prepare
from transformation_portal.lux_depth_v6.pipeline import run

prepared = prepare(
    LuxDepthV6Request(
        Path("/absolute/output-v5"),
        Path("/absolute/output-v6"),
        grade=GradeRecipe(exposure_stops=0.25, saturation=1.05),
    )
)
result = run(prepared)
```

## Standalone Depth Pro research

Select `--depth-backend depth-pro` to run fresh Depth Pro inference on original
top-level JPEG, PNG, or TIFF photographs. This is a local, non-commercial research
path; it is not exposed through managed portal/API jobs and does not use the
governed DA3 depth cache.
Existing commands without this selector continue to require a verified V5
generation. Managed V6 remains DA3 Metric only.

Use the isolated Depth Pro interpreter installed by
`scripts/setup/install_depth_pro_runtime.sh` and its pinned checkpoint. Both
the native runner and its replay verifier require the optional ML-core process
supervisor (`psutil`) in the parent interpreter. Both
`--non-commercial-ok` and `--accept-apple-depth-pro-research-license` are
required for preparation and execution. The flags record the caller's explicit
acknowledgments; they do not authorize commercial use. Choose a new output
directory disjoint from the original inputs, with an existing parent:

```bash
TP_V6_ORIGINALS=/absolute/original-photographs
TP_V6_DEPTH_PRO_OUTPUT=/absolute/output-v6-depth-pro
TP_V6_DEPTH_PRO_PYTHON=/absolute/.venv-depth-pro/bin/python
TP_V6_DEPTH_PRO_CHECKPOINT=/absolute/checkpoints/depth_pro.pt

PYTHONPATH=src ./.venv/bin/python -m transformation_portal.lux_depth_v6 \
  --depth-backend depth-pro \
  --input-dir "$TP_V6_ORIGINALS" --output-dir "$TP_V6_DEPTH_PRO_OUTPUT" \
  --input-color srgb --depth-pro-python "$TP_V6_DEPTH_PRO_PYTHON" \
  --depth-pro-checkpoint "$TP_V6_DEPTH_PRO_CHECKPOINT" --device mps \
  --non-commercial-ok --accept-apple-depth-pro-research-license --plan

PYTHONPATH=src ./.venv/bin/python -m transformation_portal.lux_depth_v6 \
  --depth-backend depth-pro \
  --input-dir "$TP_V6_ORIGINALS" --output-dir "$TP_V6_DEPTH_PRO_OUTPUT" \
  --input-color srgb --depth-pro-python "$TP_V6_DEPTH_PRO_PYTHON" \
  --depth-pro-checkpoint "$TP_V6_DEPTH_PRO_CHECKPOINT" --device mps \
  --non-commercial-ok --accept-apple-depth-pro-research-license

PYTHONPATH=src ./.venv/bin/python -m transformation_portal.lux_depth_v6 \
  --depth-backend depth-pro \
  --input-dir "$TP_V6_ORIGINALS" --output-dir "$TP_V6_DEPTH_PRO_OUTPUT" --verify
```

Depth Pro admits each original only when `pixels * 512 + file_bytes + 8 GiB`
fits within `--memory-mib` and `pixels` is within `--max-pixels`; the header
geometry is checked before pixels are decoded. With the default 16 GiB budget this
admits roughly 16.7 million pixels, so a 24-megapixel original needs about
`--memory-mib 20480`. A geometry refusal from the memory reserve reports the required
`--memory-mib`; a refusal from `--max-pixels` says `max_pixels`.

Use `--device cpu` when an accelerator is unavailable. The input-color modes are
`auto` (default), `auto_assume_srgb`, `srgb`, and `linear_srgb`. Auto modes convert
supported embedded profiles; the assumption mode only falls back for genuinely
untagged originals and records that choice. `srgb` asserts the original samples'
encoding and must not be used to relabel Adobe RGB. The same explicit V6 grade
and SDR-render controls apply. Depth Pro
supplies neither a sky mask nor contracted accuracy confidence. Consequently,
this route records sky evidence as unavailable and abstains from photographic
depth edits. Numeric-valid meter samples and normalized previews do not
authorize usable surfaces or prove physical distance accuracy. Meter values
are model estimates, not measurements or supplied-camera calibration.

The separate `tp.lux.depth_pro.plan.v1` plan binds original input hashes,
photographic controls, model and worker authority, runtime identity, processing
identity, and resource ceilings before inference. It does not reinterpret a
V5 plan or emit DA3 native-evidence metadata. Completion retains native float32
depth for deterministic product replay. Keep the originals and complete output
generation: `--verify` uses the recorded native recipe and source root without
loading the model or requesting another inference. It verifies retained-depth
consistency and photographic processing; it does not independently authenticate
the model inference or establish production acceptance.

Each native input retains an `estimated-depth-meters.npy` array and float32
`estimated-depth-meters.tif`, preserving invalid model samples. Consult
`numeric-valid.npy` for finite-positive numeric support. `depth-preview.png`
normalizes those samples for viewing; `depth-preview-numeric-valid.png` is its
numeric mask. `depth.json` records these semantics and the inference receipt.
The photographic `baseline.npy`, `master.npy`, `display.npy`, `delivery.tif`,
`preview.png`, and `photograph.json` retain the V6 precision and encoding roles
described below, with the original master as the abstaining baseline.

## Managed portal and API execution

In **Build**, select **lux-depth-v6 (Grading and depth outputs)**, choose original
photograph input/output paths, and configure inference and V6 finishing on the
Outputs step. This input is a photograph directory, not a retained V5 output
bundle. Saved profiles keep V6 controls separate from V3 and V5. Build requires
a current successful configuration preview and server readiness. Those checks
are advisory: admission and workers revalidate authorized paths, physical
runtime bindings, resources, and the immutable plan.
Preview and admission inspect authorized image headers within bounded read and
inventory limits, reporting unsupported or ambiguous color before dispatch.
Execution still performs full decoding and validation. Shared heartbeat and
same-origin managed artifact delivery behavior is described in the
[portal quickstart](../guides/PORTAL_ORCHESTRATOR_QUICKSTART.md#endpoints).

Apply `make db-upgrade` to the current head, at least `0010_upload_receipts`.
Then deploy matching API and worker code with the packaged plan schema.
V6 uses the immutable physical bindings introduced in `0007_photography_bindings`.
Before upgrades or rollback, stop admission and drain workers. An older worker
cannot consume `tp.execution.plan.v5`; disable V6 admission and drain those jobs
before returning to older worker code.

Load the existing managed service environment in each terminal. It must already
provide `TP_DATABASE_URL`, `TP_REDIS_URL`, backend/frontdoor authentication, a
protected shared `TP_ORCHESTRATOR_EXECUTION_ROOT`, authorized input/output roots,
and executable `TRANSFORMATION_PORTAL_DA3_PYTHON`. Configure the following on
both API and worker hosts:

```bash
export TP_LUX_V6_MANAGED_ENABLED=1
export TP_ORCHESTRATOR_STATE_BACKEND=postgres
export TP_ORCHESTRATOR_QUEUE_BACKEND=redis
export TP_ORCHESTRATOR_IN_PROCESS_WORKERS_ENABLED=0
```

The V6 flag is independent: `TP_LUX_V5_MANAGED_ENABLED` need not be enabled.
In pilot tenant mode, add `lux-depth-v6` to the existing
`TP_PILOT_ALLOWED_PIPELINES` list on API and workers. Keep
`TP_PILOT_CONTROL_PLANE_ENABLED=1` and the same dedicated
`TP_FRONTDOOR_IDENTITY_SECRET` on backend and frontdoor; use the authenticated
frontdoor and the actor's authorized tenant paths. Do not expose backend keys
in browser storage or request bodies. Runtime and optional cache selections
are server-owned. Optional RAW ingest uses `TRANSFORMATION_PORTAL_RAW_PYTHON`;
optional governed depth-cache reuse uses the shared
`TP_LUX_V5_CACHE_DIR/<tenant_id>` namespace. See the
[distributed Postgres runbook](../runtimes/orchestrator-postgres.md) for service
setup and execution-root protections.

With those settings loaded and Postgres/Redis running, start each long-running
process in its own terminal, from the repository root:

```bash
# Backend terminal; apply migrations before starting the API.
make db-upgrade
make run-backend-local-noreload
```

```bash
# Worker terminal; load the same managed environment and flags first.
make run-orchestrator-worker
```

```bash
# Frontdoor terminal; load managed auth and use the supported Node 22 runtime.
make run-frontdoor-local
```

`GET /v1/readiness` reports V6 separately. Submit the same strict JSON body to
`POST /v1/config-preview` and then `POST /v1/jobs` after correcting any reported
errors. The managed frontdoor preserves the existing session authentication and
response envelopes:

```json
{
  "pipeline": "lux-depth-v6",
  "args": {
    "input_dir": "/authorized/tenant/photos",
    "output_dir": "/authorized/tenant/output-v6",
    "model_key": "da3-metric",
    "input_color": "srgb",
    "device": "mps",
    "precision": "fp32",
    "target_size": 518,
    "refinement": "guided_bilinear",
    "strength": 0.25,
    "clarity": 0.0,
    "exposure_stops": 0.0,
    "white_balance": [1.0, 1.0, 1.0],
    "contrast": 1.0,
    "pivot": 0.18,
    "saturation": 1.0,
    "render": "perceptual_srgb",
    "shoulder": 0.8,
    "depth_refinement": "guided_bilinear_v4"
  }
}
```

The API also accepts the common bounded resource fields and optional
`companions_manifest` for source-bound calibration. It rejects unknown fields,
numeric strings, runtime/cache overrides, and non-null `materials_manifest` or
`materials_policy` before admission. Managed V6 always emits depth products;
there is no managed `depth_maps=false` option. The inherited `preview_maps`
option controls optional retained V5 numeric previews, not V6 depth delivery.
`refinement` freezes retained V5 reconstruction; `depth_refinement` selects the
V6 reconstruction shared by its photographic baseline and depth products.

The composite `tp.execution.plan.v5` freezes the embedded V5
`tp.execution.plan.v4` inference plan, every finishing recipe, processing
identity, and publication/resource limits before inference. Exact canonical
plan bytes and the separate `tp.job.photography.bindings.v1` carrier remain
immutable dispatch authority. The complete managed generation contains:

```text
execution-plan.json          # admitted composite plan
execution-evidence.json      # complete composite inventory after verification
source-v5/                  # complete retained V5 plan, evidence, and products
v6/plan.json                # source-bound tp.lux.grade.plan.v2
v6/evidence.json            # independently replayable finishing completion
v6/input-0000/delivery.tif   # 16-bit sRGB photographic delivery
v6/input-0000/preview.png    # bounded 8-bit sRGB photographic draft
v6/input-0000/depth-*.npy    # validity/support products; see inventory below
v6/input-0000/depth-relative.tif
v6/input-0000/depth-preview.png
```

Each additional input has its own `input-NNNN` directory. Publication verifies
both stages, their exact inventories, and the dispatch fence before exposing
any successful generation. It rejects completion changes after semantic replay.
Review prioritizes the photographic TIFF with its same-input PNG derivative;
depth previews and retained V5 evidence remain separately identified.

Managed `max_input_bytes` defaults to 1 GiB per original input, with a 2 GiB
ceiling. `max_pixels` is capped at 100 million. `max_output_bytes` defaults to
64 GiB for the **entire generation**, including retained V5, V6 finishing, and
outer records. The admitted total is the smaller of that request and the
publisher's total-byte limit. After reserving 17 MiB for the outer plan and
completion, each stage receives `floor((total - 17 MiB) / 2)` bytes. Finishing's
retained-source byte ceiling equals the inference-stage budget. Publisher
file-count, per-file, and manifest limits can reject a batch before inference;
actual image geometry is also checked against finishing memory/output
reservations. The execution deadline covers both stages together. Increasing a
byte ceiling does not establish photographic acceptance or add model detail.
Preview and request validation reject `max_output_bytes` below 17,825,794
bytes (the outer reservation plus at least one byte per stage). This is a
structural minimum; actual publication and image reservations require more.

## Optional depth reconstruction and maps

Pass `--depth-maps` when planning and running to select the versioned
`tp.lux.grade.plan.v2` contract. Existing commands without that flag retain the
V1 plan, historical reconstruction recipe, and photographic artifact set.
Verification reads the recorded recipe; omit the execution flags with `--verify`.

```bash
PYTHONPATH=src ./.venv/bin/python -m transformation_portal.lux_depth_v6 \
  --input-dir "$TP_V6_PARENT" --output-dir "$TP_V6_OUTPUT" --depth-maps --plan

PYTHONPATH=src ./.venv/bin/python -m transformation_portal.lux_depth_v6 \
  --input-dir "$TP_V6_PARENT" --output-dir "$TP_V6_OUTPUT" --depth-maps

PYTHONPATH=src ./.venv/bin/python -m transformation_portal.lux_depth_v6 \
  --input-dir "$TP_V6_PARENT" --output-dir "$TP_V6_OUTPUT" --verify
```

In Python, set `depth_maps=DepthMapRecipe()` on `LuxDepthV6Request`; import
`DepthMapRecipe` from `transformation_portal.lux_depth_v6`. The optional
`--depth-refinement` selector requires `--depth-maps` and accepts `bilinear`,
`guided_bilinear_v3`, the default `guided_bilinear_v4`, and the standalone
experimental recipes `guided_bilinear_v5`, `guided_bilinear_v6`,
`guided_bilinear_v7` and `guided_bilinear_v8`.

V4 requires each selectable native sample to belong to a connected same-depth
surface in its complete 4-by-4 native neighborhood. This prevents disconnected
noise from passing the earlier sample-count test and being amplified by RGB
texture. The same reconstructed depth feeds both the photographic baseline and
the exported scalar products. Native evidence remains unchanged. Alpha
abstention and unknown sky produce no usable reconstructed surfaces.

The additional products are:

| Artifact | Meaning |
| --- | --- |
| `native-depth.npy` | Exact float32 native model API output, including invalid numeric sentinels |
| `native-numeric-valid.npy`, `native-support.npy`, `native-sky.npy` | Numeric validity, unpadded support, and sky evidence; unavailable sky is explicitly marked in the descriptor |
| `relative-depth.npy`, `depth-relative.tif` | Float32 depth at the original photograph's dimensions; normalized near 0, far 1 |
| `depth-valid.npy`, `depth-support.npy`, `depth-support-score.npy` | Usable-surface mask, image support, and interpolation support; the score is not an accuracy probability |
| `metric-depth-m.npy` | Optional reconstructed meters, only when the retained parent supplies calibration |
| `depth-preview.png`, `depth-preview-valid.png` | Bounded 16-bit grayscale visualization and its validity mask; nearest pixel-center sampling, maximum edge 1600 |
| `depth.json` | Geometry, source hashes, recipe, calibration, validity semantics, and product hashes |

Consult the validity mask: zero may mean either a valid near sample or an invalid
location. Legacy relative-depth normalization uses float64 arithmetic for a positive
percentile span that would round to zero in float32; stored depth remains
float32 and ordinary-depth arithmetic is unchanged. The preview has no photographic gamma/ICC transform. Original-size
reconstruction increases the sampling grid, not the model's inference resolution
or measured physical accuracy. Request a larger supported target during new
managed V6 or V5 inference to obtain a denser native grid; retained-only V6
finishing cannot recover absent detail.
See the [dated forensic evaluation](../analysis/LUX_DEPTH_V6_DEPTH_MAP_FORENSICS_2026-09-23.md)
for synthetic regression results and the remaining photographic acceptance work.

### Experimental detail preservation

Use a verified retained V5 parent and a new output directory. The unified
CLI enables depth maps by default for `finish`.

```bash
PYTHONPATH=src ./.venv/bin/python -m transformation_portal.lux_depth finish \
  --input-dir "$TP_V6_PARENT" --output-dir "$TP_V6_OUTPUT" \
  --depth-refinement guided_bilinear_v5
```

For guided V5 the V2 grade plan binds `tp.lux.depth_maps.v2` with fixed surface and
exposure parameters. Earlier recipes retain their V1 depth-map payloads.
The experimental recipes reconstruct from valid samples before applying a bounded
relative curve. They retain V4's connected support rule. Values outside
the usable 1st–99th percentiles approach the limits smoothly, so small
foreground and background objects can stay distinct. The relative scale
can change across the entire frame. Compare master-grid pixels using
`depth-valid.npy`. Only calibrated outputs carry meter estimates.

The experimental exposure guard uses valid, in-frame, non-sky native
samples. It suppresses depth gain when the percentile span is at most
the larger of 0.1% of the 99th percentile and eight float32 steps toward
zero at that value. Gain strength ramps linearly to the requested amount
at the larger of 5% of the 99th percentile and twice the noise floor.
These are trial thresholds pending measurements on repeated real scenes.
Clarity and explicit grading remain independent. Inspect `photograph.json`
under `reconstruction.native_signal` for the weight and abstention reason
and `reconstruction.depth_response.strength` for the effective exposure
setting. Nonopaque inputs retain the separate alpha abstention.

For noise-aware exposure, use `--depth-refinement guided_bilinear_v6` in a
fresh output directory. The V2 grade plan freezes `tp.lux.depth_maps.v3`
and its spatial parameters. The v4 reconstruction receipt records the
original spread weight, spatial weight and smoothing weight when evaluated.
Median second differences at one pixel and about one seventh of each
native axis estimate noise while cancelling planar slopes. The spatial
weight ramps down as estimated noise reaches 50–80% of the percentile span.
Sparse or unsupported samples can trigger abstention.

For mixed scenes the fraction of variance explained by differences between
quadrant means can preserve a broad response. In that case only the exposure
guide is averaged over eligible pixels. Depth products keep guided V5
geometry. Broad correlated noise can resemble a real surface, and smoothing
can soften the photographic response near edges.

For the regional experiment use `--depth-refinement guided_bilinear_v7`.
Its V2 grade plan binds `tp.lux.depth_maps.v4` and the processing source
for the regional guide. The v5 reconstruction receipt records the support
and structure measurements when evaluated. RGB can move a supported edge
between native pixel centers. If a proposed sequence reverses direction
or the native corners disagree about its direction, both relative and
calibrated depth retain validity-weighted interpolation for that footprint.

V7 derives signed exposure offsets separately from exported depth. It
requires a four-connected component covering a strict majority of usable
samples after excluding locations without a valid 2×2 neighborhood. It
caps the outermost three values at each end for this exposure calculation
only. A fitted plane, stable steps or coherent jumps can support a response.
Overlapping native windows compare local variation to second differences
and smooth the exposure guide where noise dominates. Other components
receive zero depth gain. Explicit clarity and grading keep their own rules.

V7 can misinterpret structured noise as a gradient. Its single percentile
reference can also change abruptly when one surface occupies 75% of a scene.

### Experimental V8 continuity and exposure

Use `--depth-refinement guided_bilinear_v8` on unified `finish` or with
`--depth-maps` on the standalone retained-parent command. For example,

```bash
PYTHONPATH=src ./.venv/bin/python -m transformation_portal.lux_depth_v6 \
  --input-dir "$TP_V6_PARENT" --output-dir "$TP_V6_OUTPUT" \
  --depth-maps --depth-refinement guided_bilinear_v8 --plan
```

Remove `--plan` to execute into a new directory. V3 remains the production
baseline. The default 518 inference, V4 depth maps and managed choices are
unchanged. All detail experiments remain on hold for photographic qualification.

V8 checks each native edge whose endpoints belong to the same depth
group. At a bend only one side of the cell may support such an edge.
If guidance removes that assignment, the neighboring master sample must
retain it with sufficient color agreement. A supported rail can still
split when adjacent scanlines preserve opposite sides of a native
edge. V8 checks for an edge-connected crossing and falls back to local
interpolation where those assignments would touch only at a corner.
Tiles include two native intervals and one master anchor pixel on
each side. The core shrinks to keep the tile budget unchanged.
Both tiles read the original interpolation across a seam. V8 releases
that buffer before building the support map.
Only the tile interior contributes to the output and pixel counts. A
conflicting direction or loss of a supported center triggers local
validity-weighted interpolation in both relative and calibrated depth.
Replacing a column can introduce a reversal along a row or vice versa.
When both native rows are constant at different depths, a scanline may
still cross an oblique edge. Reject a turn back within that interval
or a step against an unopposed turn. Before tiling, V8 records the
direction along each contiguous run of supported native cells with the
same split. A gap, invalid support or reversed split breaks the run.
Opposing turns and continuing oblique contours do not establish a
direction for the entire run. Apply the same rule to columns. At a native turn with
a fully guided scanline, a retained plateau in the neighboring footprint
can anchor the shared edge without a second RGB margin test. Straight
rails still require the margin. First settle both axes within each native
footprint. After four rounds the final check reverts only unresolved
footprints to validity-weighted bilinear depth. These exhausted cells
cannot force a change to a neighboring rail.

Next compare the turn with the resolved neighboring interval, including
when both intervals still use guidance. A backward step triggers fallback
on the offending samples. An opposing turn can indicate an oblique contour,
so the in-cell checks handle that case. V8 repeats the local checks after
a change, then checks seams once more to catch reversals introduced by
fallback. Each of the two seam passes can trigger at most one additional
four-round local check and its final verification.
This can soften individual edge pixels. It cannot recover a rail missing
from the native samples.

V8 keeps the 65,536-pixel guidance tile limit. The halo for two seam
passes and an anchor on each side must leave room for a full interval.
At 50× enlargement this leaves 54 pixels along a 256-pixel tile.
Just above 50× the interval rounds up to 51 and only 50 pixels remain.
V8 then retains validity-weighted interpolation across the frame.
Inspect guidance coverage on extreme panoramas before comparing detail.

The impulse check requires a complete valid ring and two distinct flat
3×3 plateaus. Seven of eight neighbors must agree exactly on depth and
match the center proxy color. The eighth may differ by one float32 step
in depth and one code per proxy channel. On the low plateau a singleton
must reach twice the high level, or on the high plateau fall to half the
low level. The interpolation copy uses a matching neighbor's depth and
calibration. Retained evidence stays unchanged. A connected object or
visible center contrast protects the sample. An indistinguishable real
singleton can still be suppressed. Inspect the native map alongside
both derivatives.

Exposure starts from the original valid support. It estimates tail
levels from contiguous paths with a margin for local scatter. A sample
outside that range can still look like a step after clipping. When all
eight neighbors are valid, the exposure fit blends the clipped extreme
toward the closest neighbor in depth. The blend rises smoothly as the
ratio beyond the limit grows from one to two and the separation grows
from half to all of the supported range. The ratio is sample over upper
limit for a far spike and lower limit over sample for a near spike.
A neighbor at the same extreme, even diagonally, prevents this correction.
The fit uses no RGB evidence and leaves native and exported depth intact.

A step can span up to five consecutive nonzero differences in the same direction.
Both outer flanks need full in-frame support. The score tapers with flank
variation and imbalance. The smallest increment bounds the allowance for
a partial ramp. Each difference contributes at most once, even when
several windows cover it. Padding cannot supply a missing flank.

An incomplete run earns no support. Its ability to suppress an overlapping
complete step depends on the rise without full flanks as a share of
total variation across the run and both shoulders. This keeps overlapping
runs from penalizing the same rise differently as their endpoints move.
Up to 1% that share has no effect. From 1% to 2% the penalty grows
smoothly to the run's strength. The strongest overlapping penalty applies
once. This keeps a rounding increment beside a supported edge from
discarding the entire step while retaining the check on split ramps.

A short linear ramp can occupy two native intervals but produce three
differences when the endpoints fall between samples. V8 estimates the
width from the total change and the smallest interior increment. It
tapers short-step support over two to three native intervals. A partial
endpoint can lose squared energy when sampled between pixels. V8 adjusts
its contribution using the interior slope, with less adjustment as flank
variation grows. Overlapping runs cannot add the same correction twice.

When a run has at least three differences, its smallest interior
increment controls how strongly the two sides act as a single rise.
The combined weight is zero at or below 1% of the total jump and rises
smoothly to full weight at 2%. This scales support, energy correction
and the penalty for missing flanks together. Shorter runs on either
side remain eligible on their own. Fractional endpoints do not enter
this interior test. A missing outer flank still precludes support.
All runs require the full window on both sides at twice the truncated
radius. For three or more differences, also check the margin out to
the nearest double radius (32 instead of 30 samples at 1008). A hole
in the observed margin invalidates that support. At the image boundary,
a fractional endpoint up to one interior increment is consistent with
a sampled ramp. Taper support and veto together for the excess beyond
that increment, fading the penalty when either endpoint vanishes.
Single and split steps keep their original flank requirement.

If the edge is too narrow to resolve an interior slope, one large
difference and two smaller differences may describe the same transition.
V8 limits the estimated slope to half the jump. For one or two differences,
the adjustment needs a similar rise in the same direction on a parallel
scanline one window radius away. V8 checks the same position and both
diagonal displacements of one radius. Both endpoints and the intervening
scanlines need valid support. The score fades with disagreement. A
dominant sample can only lose excess energy, while a partial sample can
recover energy. This bound protects exposure against sampling position.
It cannot recover the original width of an undersampled feature.

V8 compares the energy share supported by short steps with the share
supported by all runs. The first score rises from zero to full
confidence over 50–75% support. The wider
search can include unrelated texture, so its score rises over 75–100%
support. For a jump spanning 75–90% of the normalized range, V8 gradually
admits a quiet flank even if its opposite side is perfectly flat. This
allowance fades as the shoulders' combined variation rises from 1% to
2% of the jump. Both sides still need complete valid samples.

A coherent cross-frame jump contributes a separate score. Only full valid
windows count toward the minimum line length. Each jump contributes its
retained amplitude to the signed sum and its squared retained amplitude
to the energy. Attenuation leaves the sample count unchanged. Individual
steps and coherent lines share the quiet-flank allowance above. This
keeps a single float32 increment beside a strong edge from making
two nearly flat shoulders appear unbalanced. Each line weights
flank agreement by squared depth changes. As the balanced
fraction rises from 40% to 50%, the required signed agreement falls
from 96% to 50%. Agreement fades below that requirement and vanishes
at 80% of it. The weighted mean jump uses a
ramp from 0.8 to one depth standard deviation. Factor out the surviving
RMS jump fraction before applying the ramp, then multiply the score by
that fraction on the same line. This limits confidence even when small
overall depth variation would amplify a largely unsupported jump. This prevents a nearly
half-height edge from switching a full-image edit on a rounding tie.

The number of gradients in a distant patch of texture can change
with resolution even when the foreground depth stays fixed. V8 measures
total supported short-step variation along both axes, divided by the sum of
image height and width. A complete signed change across the window must
cover a substantial part of the depth range. Small stripes cannot stand
in for a larger boundary that lacks both flanks.

V8 estimates the near level from ranks 1–4% of window maxima and the far
level from ranks 96–99% of window minima. Missing samples and borders
disqualify the affected windows. Each endpoint needs 5–7.5% coverage for
the score to rise to full strength. Partly covered windows contribute
gradually. At least half of each credited area must have little internal
variation. Local stability fades as the window's range increases from
1% to 5% of the separation between levels. A gently sloping wall can
therefore contribute away from its extreme. Membership fades between
20% and 30% distance from the level, measured against that separation.
Total coverage counts each supported window once, weighted by local
stability. For example, a recessed wall midway between a column and a
distant surface can contribute without matching either endpoint. Both
endpoints must still qualify separately. The total coverage contribution
rises from zero at 62.5% to full strength at 75%.
Mean excursions beyond the two levels fade this score to zero between
1% and 2% of their separation. The strongest applicable score controls
step confidence. Inspect `short_boundary_density`, `plateau_weight`,
`plateau_span` and both energy fractions when comparing grids.

This response compensates for depth range outside the two levels while
preserving order in the tails. For an omitted fraction `t` of the unit
range, the two linear segments meet at magnitude `1 − t` and output
`1 − t³` at full strength. Isolated samples inside the supported range
contribute less to confidence and to the common exposure reference when
all eight valid neighbors lie far on the opposite side. For the exposure
fit, V8 also evaluates isolated single and paired returns on complete
5 × 5 neighborhoods. Two agreeing immediate neighbors can support a
line. At an endpoint, a return in the outer ring must connect through
an immediate neighbor. Each step can be horizontal, vertical or diagonal.
The weaker of the two samples limits support along that path. A missing
or invalid sample anywhere in the window disables this correction.
Without connected support, the fit discounts an excursion progressively
between 10% and 25% of the normalized range. A genuine two-sample feature
may carry less influence on global confidence. Local guidance and exported
depth retain their separate sampling rules.

V8 compares affine and quadratic predictions on withheld spatial
blocks. Ordered change, local linearity and residual variation help
grade confidence near a decision boundary. A separate response for
well-separated stable regions requires complete local windows and
supporting transitions. Each complete window contributes fully at a
normalized depth range up to 0.08. Its weight fades smoothly to zero at
0.12. This prevents a single normalization increment from adding or
removing an entire repeated surface at 0.10. An incomplete window still
contributes nothing. To measure separation, V8 averages native depths
over ranks 20–30% and 70–80%. A gradual weight around each level keeps a
tied wall from changing membership all at once. The transition width uses
the largest of the noise floor, local jitter margin and 10% of the full
response span, capped at half the separation. Regional confidence is
capped at half strength. As it increases, V8 blends in a second noise
estimate sampled two native pixels apart. This wider check requires
valid support across its own stencil and only affects samples that
the one-pixel check left untouched. Its blend starts at twice the regional
weight after applying the fallback factor. Once direct step confidence
exceeds the regional cap of 0.5,
a smoothstep reduces the blend to zero at 1. Inspect `second_lag_weight`
in the active native signal alongside `smoothed_samples`. The count alone
cannot tell how strongly the wider filter affected the result.

The recorded `step_weight` is the maximum of the short-step, extended
ramp, plateau and coherent-edge scores. The plateau score fades over
0–50% unsupported transition energy. Regional and trend scores share
a `fallback_weight` that fades from one to zero over 40–50% unsupported
energy. The strongest remaining score scales the native spread response.
Inspect `coherent_weight` and `fallback_weight` alongside `step_weight`
when comparing adjacent float32 inputs.

The response weight controls the photographic edit only. Smooth
correlated error can still look like geometry, and complex slopes can
receive no edit. Check both genuine slopes and noise-only controls.

V8 averages the empirical quantile function between 70% and 80%, including
fractional endpoint weights. A change of the common exposure reference can
change absolute gain and the linear gain difference even if a clean step's
brightness ratio is preserved. Compare neutral walls, highlights and water
in matched 1:1 crops before drawing photographic conclusions.

The V2 grade plan binds `tp.lux.depth_maps.v5`, the continuity and exposure
modules and their frozen policies. The photographic reconstruction receipt is
`tp.lux.depth_reconstruction.v6`. Active offsets are included in the alignment
hash. Direct export checks the alignment method, refinement and policy
even if a caller recomputes an alignment digest. Verify the complete
generation before trusting external evidence.

Only V8 binds the continuity and stable exposure modules. The previous
V8 policies from `b0221b12`, `cddb23b9`, `a82691de`, `ee5a3b89`,
`1cf4b8e4`, `fd3b94ed`, `fdf079d4`, `35026905`, `6855c77e`, `1df711e0`,
`d854a44d` and `7a20e64a` are readable by their exact canonical digests. Replay each in its original environment.
Current preparation records the revised policy and source identities.
Old plans remain readable with the
specific module inventories their writers emitted, including pre-color
bilinear, guided V3 and V4. Parsing preserves canonical bytes and never
authorizes work. Execution and replay compare the entire processing identity.
A change to shared plan or photography code can invalidate a managed job
even with the default recipe. Update the API and workers together.
DA3 runtime identity includes package source, so budget for cold native
inference even when model weights and inference settings match. A native
cache hit does not authorize reuse of a derived finish.
Keep complete original parents, sources and dependencies. A compatible
verified native parent may supply a newly prepared finish. Derived artifacts
and receipts cannot be exchanged between recipes.

## Color controls

| CLI control | Default | Accepted range and meaning |
| --- | --- | --- |
| `--exposure-stops` | `0` | `-8` to `8`; multiplies linear RGB by `2**stops` |
| `--white-balance R G B` | `1 1 1` | Each gain `0.25` to `4`; explicit RGB multipliers, without hidden normalization or Kelvin inference |
| `--contrast` | `1` | `0.25` to `4`; signed luminance power around the pivot, preserving RGB ratios; zero luminance is unchanged |
| `--pivot` | `0.18` | `0.001` to `1`; linear-light contrast pivot |
| `--saturation` | `1` | `0` to `2`; scales Oklab chroma while retaining the named space's lightness and hue before rendering |
| `--render` | `perceptual_srgb` | `perceptual_srgb`, `soft_srgb`, or `clip_srgb`; selects the separate SDR transform |
| `--shoulder` | `0.8` | `0.1` to `0.95`; highlight shoulder threshold; inactive for explicit clipping |

Exposure and white balance run first, then luminance contrast, then chroma.
Default grading controls preserve reconstructed master pixel bytes exactly,
including signed zero. The float master retains negative and above-white values;
operations that exceed finite float32 representation fail instead of clipping
the master. Non-finite values, booleans masquerading as numbers, unknown recipe
fields, and unsupported recipe versions are rejected.
Changing saturation also preserves exact equal-channel RGB after exposure,
white balance, and contrast, including finite HDR neutrals and signed zero.

Oklab uses the [published 2021 reference transform](https://bottosson.github.io/posts/oklab/).
Numerical support for signed RGB does not establish perceptual accuracy for
negative values or near-cancelling cone responses. White-balance gains should
come from an intentional photographic decision or a suitable neutral reference;
V6 does not estimate an illuminant automatically.

The default `perceptual_srgb` renderer applies a smooth shoulder to Oklab
lightness expressed as a brightness-like cubic quantity, then contracts chroma
at fixed Oklab lightness and hue to fit the display gamut. Its bounded numerical
search is part of the recipe. This is a named-space numerical contract rather
than a universal perceptual guarantee. In-gamut values below the shoulder remain
unchanged. `soft_srgb` provides the earlier linear-luminance shoulder with chroma
contraction toward neutral; it does not promise perceptual hue constancy.
`clip_srgb` provides an explicit independent-channel clipping comparison.

The working space remains extended linear sRGB. Before inference, `auto` and
`auto_assume_srgb` convert supported RGB/gray ICC profiles, including Adobe RGB
and Display P3, and recognized PNG color metadata with a float32 LittleCMS
transform. Alpha stays separate and the preparation step retains extended
values. `auto` remains the default, with the established recorded untagged-JPEG
assumption. Ambiguous untagged PNG/TIFF fails unless `auto_assume_srgb` is chosen
or a known explicit encoding is supplied. The assumption mode never overrides
malformed, conflicting, or explicitly unknown color metadata.

Explicit `srgb` and `linear_srgb` declare the existing samples' encoding; they
do not apply a wide-gamut ICC transform. Unsupported profiles still require a
profile-aware export. RAW uses the governed decoder's linear-sRGB output under
either Auto mode or `linear_srgb`; do not assign encoded sRGB to RAW. Color
conversion cannot recover sensor clipping or missing native-depth detail.

The `tp.color.preparation.v1` receipt lives in photographic source metadata and
binds the request, detected metadata, profile digests, operation, precision, and
engine. Retained V5 verification reconstructs the recipe and checks its source
bindings; Depth Pro independently re-decodes retained originals. Current V6 and
Depth Pro processing identities bind the conversion source code, actual
imagecodecs wheel, CMS extension, bundled LCMS library bytes, and engine version.
Historical plan shapes still parse; processing changes require a matching
historical environment for replay or a newly prepared generation.

## Outputs and replay

Each input has separate artifacts:

| Artifact | Authority |
| --- | --- |
| `baseline.npy` | Float32 photographic baseline reconstructed from retained original pixels and native depth |
| `master.npy` | Unbounded float32 graded RGB; precision authority before display rendering |
| `display.npy` | Bounded float32 display-linear sRGB used by both delivery encoders |
| `alpha.npy` | Optional unchanged straight-alpha samples |
| `delivery.tif` | 16-bit encoded sRGB TIFF with embedded profile and normalized orientation |
| `preview.png` | Bounded 8-bit sRGB browser derivative, maximum edge 1600 pixels; reduction handles premultiplied alpha |
| `photograph.json` | Baseline/master/display descriptors and reconstruction, grade, render, and encoding receipts |

The retained-V5 standalone generation root (managed `v6/`) contains `plan.json` and, only after all products pass
semantic replay, `evidence.json`. The plan binds parent evidence, recipes,
resource ceilings, processing source hashes, and dependency versions.
Verification checks exact expected products and independently regenerates their
bytes from the retained V5 parent. Replacing an image and merely recomputing its
inventory hash cannot authorize the changed pixels. Processing-source or bound
dependency drift requires a new plan; verification under another implementation
is not silently treated as equivalent.

Verification securely snapshots the completion record again after replay. A
record that changes, disappears, or gains a link alias during verification is
rejected instead of returning the completion bytes cached at entry.
After semantic replay and retained-source revalidation, verification rehashes
every output and checks the exact namespace again. This detects changes during
those operations and adds one bounded read of each output. Standalone
verification remains a point-in-time check; keep generation directories
protected from concurrent writers.

The processing identity covers the selected Python source files and dependency
version strings used by this recipe. It is a same-environment replay boundary,
not an attestation of every installed wheel byte, native library, operating
system component, or numerical kernel. Matching version strings alone do not
prove equivalence across different binary builds or hosts; independently verify
the products in the intended environment before claiming equivalence.

Keep each frozen plan with its matching source, dependencies and retained
inputs. A processing change can invalidate historical replay even when
the same recipe produces identical pixels. Verify the old plan in its
original environment or prepare a separate new generation. Never rewrite
the old digest. Within a matching environment, downstream finishing can
reuse a verified parent. The [native cache identity](EXECUTION_PLAN_V4.md#native-inference-identity)
still binds the source and runtime closure. Changes to either can cause
a cold miss even when the model and input bytes match.

For retained-V5 finishing, keep the complete V5 parent alongside the V6 result;
the result does not replace its upstream provenance bundle. An `ImageMaster` returned by
`render_master` is marked `color_domain="display_linear_srgb"`; passing it back
to grading or rendering is rejected to prevent a second display transform.
Low-level APIs are `grade_master(master, GradeRecipe(...))` and
`render_master(master, RenderRecipe(...))` in `lux_depth_v6.color`; each returns
an immutable master and a measured receipt.

## Resource and validation boundaries

Retained-V5 standalone defaults are 64 GiB retained input, 64 GiB output, 100 million pixels per image,
16 GiB admitted memory, and 3600 seconds execution time. The conservative V6
memory admission is `pixels * 256 + 256 MiB` per image without depth products,
with the depth-enabled bounds below applying when maps are requested.
Upstream verification also accounts for proxy and ICC storage. Output
admission reserves every float product, TIFF, bounded PNG, metadata, plan, and completion before writing.
These ceilings are frozen and rechecked by plan parsing and source admission.
The 100-million-pixel per-image ceiling is fixed for retained-V5 grading:
`--max-pixels` (bounded at 200 million for standalone Depth Pro originals) can
only lower it, and source admission rejects a larger retained frame with
"V6 image exceeds the pixel ceiling" before the V5 parent replay runs.
They are conservative numerical admission bounds, not hard operating-system
memory isolation. Cancellation and deadlines are observed at processing and
verification checkpoints, including retained-source validation before output creation.
These checks are cooperative: they do not preempt an individual NumPy/SciPy or
encoding operation in progress, and are not a hard process-isolation deadline.

Depth-enabled plans also bind the verified native dimensions. Their per-image
memory admission is `master_pixels * 320 + native_pixels * 128 + 256 MiB`
through V7. V8 reserves `master_pixels * 336 + native_pixels * 384 + 256 MiB`
for temporary calibrated reconstruction, native support and spatial fitting.
Additional output admission reserves `native_pixels * 7 + master_pixels * 18 +
12 MiB`, including an enforced 8 MiB combined depth-preview ceiling, headers,
and metadata. Products are streamed before grade/display masters are allocated.

Use the focused validation gate:

```bash
make test-lux-depth-v6-contract
make test-lux-depth-v6-managed-contract

PYTHONPATH=src ./.venv/bin/python scripts/analysis/audit_lux_depth_v6_reconstruction.py \
  --output /private/tmp/lux-depth-v6-reconstruction.json
```

For the Postgres/Redis HTTP-to-worker lane, configure
`TP_DISPATCH_TEST_DATABASE_URL` with a
dedicated migrated `*_test` database and `TP_DISPATCH_TEST_REDIS_URL`, then run
`make test-lux-depth-v6-managed-services`. The Make gate fails before pytest
if either setting is missing and binds `TP_PHOTOGRAPHY_TEST_DATABASE_URL` to
the selected dispatch database, overriding any ambient alias. Direct pytest
collection may skip unconfigured services; skipped tests are not live-service
acceptance. Its inference is controlled,
while dispatch, worker execution, verification, and artifact publication are real.

Synthetic contracts establish arithmetic, identity, failure handling, and
replay behavior. The [dated native smoke](../analysis/LUX_DEPTH_V6_DEPTH_MAP_FORENSICS_2026-09-23.md#fresh-native-managed-composite-smoke)
records one real-model raw-photograph-to-V6 generation; it does not establish
hosted portal acceptance or physical depth accuracy. Production promotion additionally needs representative interior
and exterior photographs, controlled color references, paired full-frame and
100% inspection, native runtime acceptance, and measured performance. Preserve
V3 and the retained V5 source until those independent acceptance gates pass.

The [2026-09-23 forensic audit](../analysis/LUX_DEPTH_V6_FORENSIC_AUDIT_2026-09-23.md)
records reproduced completion-integrity, deadline, neutral-grading, depth
normalization and managed budget-validation repairs, their regression evidence, and residual limits.
