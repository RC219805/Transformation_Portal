// @portal-browser hydrated operator-console UX contracts.
//
// The shared mock FastAPI fixture intentionally serves inert JavaScript. This
// spec opts into the current production bundles so browser assertions exercise
// the real navigation, keyboard, cancellation, validation, and overlay logic.

import { test, expect } from "@playwright/test";
import { mkdir, readFile, writeFile } from "node:fs/promises";
import { createServer } from "node:http";
import { fileURLToPath } from "node:url";
import path from "node:path";

import { expectNoHorizontalOverflow, expectNoWcagViolations } from "./helpers/accessibility.mjs";

const SPEC_DIR = path.dirname(fileURLToPath(import.meta.url));
const PORTAL_ASSET_DIR = path.resolve(SPEC_DIR, "../../../../public/portal-assets");
const PORTAL_SCRIPT_NAME = /^portal(?:-[a-z0-9-]+)?\.js$/;
const PROFILE_STORAGE_KEY = "tp_orchestrator_profiles_final";
const DEFAULT_MANAGED_ACTOR = Object.freeze({
  username: "smoke-admin",
  accessEmail: "shared-operators@example.com",
  role: "admin",
});

const EMPTY_PREVIEW = Object.freeze({
  field_errors: [],
  field_warnings: [],
  inactive_fields: [],
});

function managedDraftOwnerKey(actor) {
  const accessEmail = String(actor?.accessEmail || "").trim().toLowerCase();
  const username = String(actor?.username || "").trim().toLowerCase();
  return `managed:v2:${JSON.stringify([accessEmail, username])}`;
}

function managedProfileStorageKey(actor) {
  return `${PROFILE_STORAGE_KEY}:${encodeURIComponent(managedDraftOwnerKey(actor))}`;
}

function legacyEmailProfileStorageKey(actor) {
  const accessEmail = String(actor?.accessEmail || "").trim().toLowerCase();
  return `${PROFILE_STORAGE_KEY}:${encodeURIComponent(`managed:${accessEmail}`)}`;
}

function jsonHeaders() {
  return {
    "Access-Control-Allow-Origin": "*",
    "Cache-Control": "no-store",
    "Content-Type": "application/json; charset=utf-8",
  };
}

async function fulfillJson(route, payload, status = 200) {
  await route.fulfill({
    status,
    headers: jsonHeaders(),
    body: JSON.stringify(payload),
  });
}

function allocatedOutputDirectory({ pipeline, request_id }) {
  return `/tenant/outputs/${pipeline}-${request_id}`;
}

async function installHydratedPortalRoutes(page, options = {}) {
  const jobs = Array.isArray(options.jobs) ? options.jobs : [];
  const preview = {
    ...EMPTY_PREVIEW,
    ...(options.preview && typeof options.preview === "object" ? options.preview : {}),
  };
  const initialTransientDraft = options.initialTransientDraft && typeof options.initialTransientDraft === "object"
    ? options.initialTransientDraft
    : null;
  const runtime = {
    actor: options.actor || DEFAULT_MANAGED_ACTOR,
    authMode: options.authMode || "managed",
    bootstrapRequests: 0,
    cancelRequests: 0,
    eventStreamRequests: 0,
    artifactRequests: [],
    jobDetailRequests: [],
    jobSubmissions: 0,
    submittedPayloads: [],
    previewPayloads: [],
    metadataRequests: 0,
    outputDirectoryRequests: [],
    uploadBodies: [],
    presetRequests: 0,
    stagedUploadRequests: [],
  };

  await page.addInitScript(({ transientDraft, legacyApiKeys }) => {
    const initializationKey = "__tp_ux_storage_initialized";
    if (sessionStorage.getItem(initializationKey) === "true") return;
    window.sessionStorage.clear();
    for (let index = window.localStorage.length - 1; index >= 0; index -= 1) {
      const key = window.localStorage.key(index) || "";
      if (key === "tp_orchestrator_profiles_final" || key.startsWith("tp_orchestrator_profiles_final:")) {
        window.localStorage.removeItem(key);
      }
    }
    window.localStorage.removeItem("tp_portal_transient_draft");
    if (transientDraft) {
      sessionStorage.setItem("tp_portal_transient_draft", JSON.stringify(transientDraft));
    }
    if (legacyApiKeys) {
      localStorage.setItem("tp_api_key", "legacy-local-token");
      sessionStorage.setItem("tp_api_key", "legacy-session-token");
    }
    sessionStorage.setItem(initializationKey, "true");
  }, { transientDraft: initialTransientDraft, legacyApiKeys: Boolean(options.legacyApiKeys) });

  if (options.keepEventStreamOpen) {
    await page.addInitScript(() => {
      class HydratedUxEventSource {
        static CONNECTING = 0;
        static OPEN = 1;
        static CLOSED = 2;

        constructor(url) {
          this.url = String(url || "");
          this.readyState = HydratedUxEventSource.OPEN;
          this.listeners = new Map();
          queueMicrotask(() => this.onopen?.());
        }

        addEventListener(name, callback) {
          this.listeners.set(String(name), callback);
        }

        close() {
          this.readyState = HydratedUxEventSource.CLOSED;
        }
      }
      window.EventSource = HydratedUxEventSource;
    });
  }

  await page.route("**/__mock-artifact-preview.png", async (route) => {
    await route.fulfill({
      status: 200,
      contentType: "image/png",
      body: Buffer.from(
        "iVBORw0KGgoAAAANSUhEUgAAAAEAAAABCAQAAAC1HAwCAAAAC0lEQVR42mNk+A8AAQUBAScY42YAAAAASUVORK5CYII=",
        "base64",
      ),
    });
  });

  await page.route("**/__mock-portal/*.js", async (route) => {
    const scriptName = path.posix.basename(new URL(route.request().url()).pathname);
    if (!PORTAL_SCRIPT_NAME.test(scriptName)) {
      await route.abort("failed");
      return;
    }
    if (scriptName === "portal-profile.js" && options.profileAssetDelayMs) {
      await new Promise((resolve) => setTimeout(resolve, options.profileAssetDelayMs));
    }
    await route.fulfill({
      status: 200,
      contentType: "text/javascript; charset=utf-8",
      headers: {
        "Access-Control-Allow-Origin": "*",
        "Cache-Control": "no-store",
      },
      body: await readFile(path.join(PORTAL_ASSET_DIR, scriptName)),
    });
  });

  await page.route(/\/(?:portal\/assets|__mock-portal)\/(?:portal-photographic-(?:support|editor|drafts|loader|workspace|thumbnails)|portal-operate-tools)\.js(?:\?.*)?$/, async (route) => {
    await route.fulfill({
      status: 200,
      contentType: "text/javascript; charset=utf-8",
      headers: { "Access-Control-Allow-Origin": "*", "Cache-Control": "no-store" },
      body: await readFile(path.join(PORTAL_ASSET_DIR, new URL(route.request().url()).pathname.split("/").pop())),
    });
  });

  await page.route("**/portal/bootstrap", async (route) => {
    runtime.bootstrapRequests += 1;
    if (options.bootstrapGate) await options.bootstrapGate;
    if (runtime.bootstrapRequests <= Number(options.bootstrapFailureCount || 0)) {
      await fulfillJson(route, {
        reason: "upstream_unavailable",
        message: "Injected retryable bootstrap failure.",
      }, 503);
      return;
    }
    if (options.bootstrapRecoveryDelayMs) {
      await new Promise((resolve) => setTimeout(resolve, options.bootstrapRecoveryDelayMs));
    }
    await fulfillJson(route, {
      authMode: runtime.authMode,
      csrfToken: runtime.authMode === "managed" ? "hydrated-ux-csrf" : null,
      actor: runtime.actor,
      recoveryContext: options.recoveryContext || null,
      recoveryContextStatus: options.recoveryContext ? "ready" : "unavailable",
      features: {
        apiKeyInput: runtime.authMode === "direct_debug",
        directDebug: runtime.authMode === "direct_debug",
        artifactViewerModal: true,
        reviewSurfaceDeferred: true,
        stagedUploads: Boolean(options.stagedUploads),
        jobSubmissionReceipts: options.jobSubmissionReceipts === true,
        uploadReceipts: options.uploadReceipts === true,
        rumTelemetry: false,
        fastVlmCaptioning: false,
        photographicRecordedPresentation: options.photographicRecordedPresentation === true,
        photographicDeliveryHistory: options.photographicDeliveryHistory === true,
        photographicPagedCatalogue: options.photographicPagedCatalogue === true,
      },
    });
  });

  await page.route(/\/(?:healthz|ready)$/, async (route) => {
    await route.fulfill({
      status: 200,
      contentType: "text/plain; charset=utf-8",
      headers: { "Cache-Control": "no-store" },
      body: "ok",
    });
  });

  await page.route("**/v1/**", async (route) => {
    const request = route.request();
    const url = new URL(request.url());
    const pathname = url.pathname;
    const method = request.method();

    if (/^\/v1\/jobs\/[^/]+\/events$/.test(pathname)) {
      runtime.eventStreamRequests += 1;
      if (options.completeStreamOnCancel) {
        const deadline = Date.now() + 3000;
        while (runtime.cancelRequests === 0 && Date.now() < deadline) {
          await new Promise((resolve) => setTimeout(resolve, 20));
        }
      }
      await route.fulfill({
        status: 200,
        contentType: "text/event-stream; charset=utf-8",
        headers: {
          "Access-Control-Allow-Origin": "*",
          "Cache-Control": "no-store",
        },
        body: options.completeStreamOnCancel && runtime.cancelRequests > 0
          ? 'event: done\ndata: {"state":"canceled","exit_code":0}\n\n'
          : "retry: 60000\n: hydrated browser test stream\n\n",
      });
      return;
    }

    if (method === "POST" && /^\/v1\/jobs\/[^/]+\/cancel$/.test(pathname)) {
      runtime.cancelRequests += 1;
      if (options.cancelFailure) {
        await new Promise((resolve) => setTimeout(resolve, options.cancelDelayMs || 300));
        try {
          await fulfillJson(
            route,
            {
              error: {
                code: "cancel_not_confirmed",
                message: "Worker rejected cancellation while the job remained active.",
              },
            },
            503,
          );
        } catch {
          // A client-side timeout intentionally aborts this route in the
          // bounded-cancellation contract below.
        }
        return;
      }
      const canceledJobId = decodeURIComponent(pathname.split("/").at(-2) || "");
      const canceledJob = jobs.find((item) => String(item.id) === canceledJobId);
      if (canceledJob) {
        canceledJob.state = "canceled";
        canceledJob.finished_at = "2026-08-09T20:00:06Z";
      }
      await fulfillJson(route, { success: true, data: { state: "canceled" } });
      return;
    }

    if (method === "GET" && /^\/v1\/jobs\/[^/]+\/artifacts\//.test(pathname)) {
      runtime.artifactRequests.push(pathname);
      if (options.previewImageFails) {
        await route.fulfill({ status: 503, body: "Preview temporarily unavailable" });
        return;
      }
      await route.fulfill({
        status: 200,
        contentType: "image/png",
        headers: { "Cache-Control": "no-store" },
        body: Buffer.from(
          "iVBORw0KGgoAAAANSUhEUgAAAAEAAAABCAQAAAC1HAwCAAAAC0lEQVR42mNk+A8AAQUBAScY42YAAAAASUVORK5CYII=",
          "base64",
        ),
      });
      return;
    }

    const jobDetailMatch = pathname.match(/^\/v1\/jobs\/([^/]+)$/);
    if (method === "GET" && jobDetailMatch) {
      runtime.jobDetailRequests.push(decodeURIComponent(jobDetailMatch[1]));
      if (runtime.jobDetailRequests.length <= Number(options.jobDetailFailureCount || 0)) {
        await fulfillJson(route, { error: { code: 'unavailable', message: 'Saved job details unavailable.' } }, 503);
        return;
      }
      if (options.jobDetailDelayMs) {
        await new Promise((resolve) => setTimeout(resolve, options.jobDetailDelayMs));
      }
      const jobId = decodeURIComponent(jobDetailMatch[1]);
      const job = jobs.find((item) => String(item.id) === jobId);
      try {
        await fulfillJson(
          route,
          job
            ? { success: true, data: job }
            : { error: { code: "not_found", message: "Job not found." } },
          job ? 200 : 404,
        );
      } catch {
        // The bounded detail refresh may abort before a delayed fixture reply.
      }
      return;
    }

    if (pathname === "/v1/uploads/staging" && method === "POST") {
      runtime.uploadBodies.push(request.postData());
      const batchNumber = runtime.uploadBodies.length;
      const batchId = options.stagedUploadBatchId ?? (batchNumber === 1 ? "batch-photography" : `batch-photography-${batchNumber}`);
      const formData = await new Response(request.postDataBuffer(), {
        headers: { "Content-Type": request.headers()["content-type"] },
      }).formData();
      const files = formData.getAll("files").map((file) => ({ name: file.name }));
      const manifest = JSON.parse(formData.get("client_manifest"));
      runtime.stagedUploadRequests.push({ files, manifest, headers: request.headers() });
      await fulfillJson(route, {
        schema: "tp.orchestrator.upload_staging.v1",
        success: true,
        data: {
          batch_id: batchId,
          input_dir: `/tenant/uploads/${batchId}/input`,
          metadata_dir: `/tenant/uploads/${batchId}/_portal`,
          artifacts: {
            baseline_manifest_path: `/tenant/uploads/${batchId}/_portal/baseline.json`,
            capture_metadata_path: `/tenant/uploads/${batchId}/_portal/capture.json`,
            upload_receipt_path: `/tenant/uploads/${batchId}/_portal/receipt.json`,
          },
          received_at_epoch_seconds: 1700000000,
          summary: {
            file_count: files.length,
            // CDP omits disk-backed multipart file bytes; use the browser's
            // manifest sizes for this mocked receipt, not transport evidence.
            total_bytes: manifest.files.reduce((total, file) => total + file.size_bytes, 0),
            capture_metadata_enabled: false,
            capture_metadata_record_count: 0,
            top_level_roots: [],
            warnings: [],
          },
        },
        error: null,
      });
      return;
    }

    if (pathname === "/v1/portal/output-directories" && method === "POST") {
      const payload = request.postDataJSON();
      runtime.outputDirectoryRequests.push(payload);
      const reply = await options.outputDirectoryResponse?.(payload);
      await fulfillJson(route, reply?.payload ?? {
        schema: "tp.orchestrator.output_directory.v1",
        success: true,
        data: { output_dir: allocatedOutputDirectory(payload) },
        error: null,
      }, reply?.status ?? 200);
      return;
    }

    if (pathname === "/v1/jobs" && method === "GET") {
      const listedJobs = options.omitListLogs ? jobs.map(({ logs_tail: _logs, ...job }) => job) : jobs;
      await fulfillJson(route, { success: true, data: { jobs: listedJobs } });
      return;
    }

    if (pathname === "/v1/jobs" && method === "POST") {
      runtime.jobSubmissions += 1;
      runtime.submittedPayloads.push(request.postDataJSON());
      await fulfillJson(route, {
        success: true,
        schema: "tp.orchestrator.job.v1",
        data: { id: "job-dispatched", state: "queued", events_url: "/v1/jobs/job-dispatched/events" },
      });
      return;
    }

    if (pathname === "/v1/config-metadata") {
      runtime.metadataRequests += 1;
      await fulfillJson(route, {
        success: true,
        data: {
          pipeline: url.searchParams.get("pipeline") || "lux-depth-v3",
          fields: options.metadataFields || {},
          estimate_bands: {},
          debug_bundle_policy: {},
          advanced_sections: [],
          backend_catalog: {},
          model_catalog: {},
        },
      });
      return;
    }

    if (pathname === "/v1/config-preview") {
      const requestPayload = request.postDataJSON();
      runtime.previewPayloads.push(requestPayload);
      const isPhotography = ["lux-depth-v5", "lux-depth-v6", "lux-depth"].includes(requestPayload?.pipeline);
      if (isPhotography && options.photographyPreviewGate) await options.photographyPreviewGate;
      if (requestPayload?.pipeline === "lux-depth" && requestPayload?.args?.workflow === "infer" && options.inferPreviewGate) await options.inferPreviewGate;
      if (options.previewDelayMs) await new Promise((resolve) => setTimeout(resolve, options.previewDelayMs));
      const args = requestPayload?.args || {};
      const previewHttpError = options.previewHttpErrorForPayload?.(requestPayload);
      if (previewHttpError) {
        await fulfillJson(route, previewHttpError.payload, previewHttpError.status);
        return;
      }
      const responsePreview = await options.previewForPayload?.(requestPayload) || preview;
      if (options.previewTenantDenied && args.input_dir !== '/tenant/input') {
        await fulfillJson(route, { schema: 'tp.orchestrator.error.v1', success: false, data: null,
          error: { code: 'FORBIDDEN', message: 'tenant admission failed', details: {
            field: 'input_dir', reason: 'tenant_path_outside_workspace'
          } }
        }, 403);
        return;
      }
      await fulfillJson(route, {
        success: true,
        data: {
          pipeline: requestPayload?.pipeline || "lux-depth-v3",
          normalized_args: args,
          execution_args: args,
          field_errors: responsePreview.field_errors,
          field_warnings: responsePreview.field_warnings,
          inactive_fields: responsePreview.inactive_fields,
          readiness: isPhotography && options.photographyBlocked
            ? { status: "blocked", missing_prerequisites: [{ severity: "blocked", reason: "photography_disabled", field: "pipeline", message: `Managed ${requestPayload.pipeline === "lux-depth" ? "Lux Depth Unified" : requestPayload.pipeline === "lux-depth-v6" ? "LuxDepthV6" : "LuxDepthV5"} is not enabled on this server.` }] }
            : { status: "ready", missing_prerequisites: [] },
          estimate_summary: { runtime_band: "low", gpu_pressure: "low", research_risk: "none", ...responsePreview.estimate_summary },
          argv_preview: isPhotography ? "" : "lux-depth-v3 --input-dir ./input_images --output-dir ./output/lux_depth_v3_apex",
        },
      });
      return;
    }

    if (pathname === "/v1/presets") {
      runtime.presetRequests += 1;
      if (options.presetDelayMs) {
        await new Promise((resolve) => setTimeout(resolve, options.presetDelayMs));
      }
      await fulfillJson(route, {
        success: true,
        data: {
          presets: [
            {
              name: "premium",
              label: "Premium",
              stability: "stable",
              recommended_args: {},
              advanced_sections: [],
            },
          ],
        },
      });
      return;
    }

    if (pathname === "/v1/readiness") {
      await fulfillJson(route, {
        success: true,
        data: {
          server: { status: "ready" },
          pipelines: {
            "lux-depth-v3": { status: "ready", missing_prerequisites: [] },
            ...options.readinessPipelines,
          },
        },
      });
      return;
    }

    if (pathname === "/v1/portal/events" || pathname === "/v1/portal/rum") {
      await route.fulfill({ status: 204, body: "" });
      return;
    }

    await fulfillJson(route, { success: true, data: {} });
  });

  return runtime;
}

async function gotoHydratedPortal(page, target = "/portal") {
  const response = await page.goto(target);
  expect(response?.status()).toBe(200);
  await expect(page.locator("body")).toHaveAttribute("data-bootstrap-status", "ready");
  await expect(page.locator("#healthText")).toHaveText("Backend Online");
  await expect(page.locator('[data-ui="portal-topbar"]')).toBeVisible();
  // Theme colors propagate through inherited control transitions after bootstrap.
  // Wait for the rendered state; two animation frames do not settle every child.
  const themeColor = await page.locator('html').evaluate((element) =>
    element.classList.contains('dark') ? 'rgb(241, 245, 249)' : 'rgb(15, 23, 42)'
  );
  await expect(page.locator('body')).toHaveCSS('color', themeColor);
  for (const id of ['pipelineSelect', 'profileSelect', 'presetSelect', 'qualityTier', 'depthDevice']) {
    const control = page.locator(`#${id}`);
    if (!await control.isVisible()) continue;
    await expect(control).toHaveCSS('color', themeColor);
    await expect(control).toHaveCSS('-webkit-text-fill-color', themeColor);
  }
  for (const id of ['presetStabilityBadge', 'backendModeBadge']) {
    const badge = page.locator(`#${id}`);
    if (!await badge.isVisible()) continue;
    await expect(badge).toHaveCSS('color', themeColor);
  }
}

test.describe("hydrated portal UX runtime", { tag: "@portal-browser" }, () => {
  test("theme accessible names include the visible label through every preference", async ({ page }) => {
    await installHydratedPortalRoutes(page);
    await page.emulateMedia({ colorScheme: "light" });
    await gotoHydratedPortal(page, "/portal?view=build");
    const themeButton = page.locator("#themeBtn");
    for (const [label, nextPreference] of [
      ["Theme: System (Light)", "dark"],
      ["Theme: Dark", "light"],
      ["Theme: Light", "system"],
      ["Theme: System (Light)", "dark"],
    ]) {
      await expect(themeButton).toHaveText(label);
      await expect(themeButton).toHaveAccessibleName(`${label}. Click to switch to ${nextPreference}.`);
      await themeButton.click();
    }
  });

  test("capability catalog loads only for Overview and renders the latest draft after loading", async ({ page }) => {
    await installHydratedPortalRoutes(page);
    let overviewRequests = 0;
    let releaseOverview;
    const overviewGate = new Promise((resolve) => { releaseOverview = resolve; });
    await page.route("**/__mock-portal/portal-overview.js", async (route) => {
      overviewRequests += 1;
      await overviewGate;
      await route.fallback();
    });
    await gotoHydratedPortal(page, "/portal?view=build");
    await expect(page.locator("#runJobBtn")).toBeEnabled();
    expect(overviewRequests).toBe(0);
    await page.locator('[data-view-link="review"]').click();
    await expect(page.locator("body")).toHaveAttribute("data-console-view", "review");
    expect(overviewRequests).toBe(0);
    await page.locator('[data-view-link="overview"]').click();
    await expect.poll(() => overviewRequests).toBe(1);
    await page.locator('[data-view-link="build"]').click();
    await page.locator("#pipelineSelect").selectOption("lux-depth-v5");
    await page.locator('[data-view-link="overview"]').click();
    releaseOverview();
    await expect(page.locator('[data-capability-id="lux_depth_v5"]')).toHaveAttribute("data-capability-status", "enabled");
    await expect(page.locator("#capabilityMatrix")).toContainText("LuxDepthV5");
    expect(overviewRequests).toBe(1);
  });

  test("metadata Default log level remains omitted from hydrated preview requests", async ({ page }) => {
    const runtime = await installHydratedPortalRoutes(page, {
      metadataFields: { log_level: {
        kind: "enum", default: "", options: [
          { value: "", label: "Default" }, { value: "DEBUG", label: "DEBUG" },
          { value: "INFO", label: "INFO" }, { value: "WARNING", label: "WARNING" },
          { value: "ERROR", label: "ERROR" },
        ],
      } },
    });
    await gotoHydratedPortal(page, "/portal?view=build");
    await expect.poll(() => runtime.metadataRequests).toBeGreaterThan(0);
    await expect(page.locator('#logLevel option[value=""]')).toHaveText("Default");
    await expect(page.locator("#logLevel")).toHaveValue("");
    await expect(page.locator("#logLevel option:checked")).toHaveText("Default");
    await expect(page.locator("#buildPreviewStatus")).toHaveText("Preview ready");
    await expect.poll(() => runtime.previewPayloads.length).toBeGreaterThan(0);
    expect(runtime.previewPayloads.every((payload) => !Object.hasOwn(payload.args, "log_level"))).toBe(true);
    await page.locator("#buildStepTab4").click();
    await expect(page.locator("#runJobBtn")).toBeEnabled();
    await expect(page.locator("#apiKeyInput")).toBeHidden();
    expect(runtime.jobSubmissions).toBe(0);
  });

  test("delayed Build metadata reconciliation restores the current blocking preview after navigation", async ({ page }) => {
    // Restrict this engineering metadata fixture to an already-supported RAW
    // choice so reconciliation changes a real generated argument, not auth or
    // license policy. No photographs are processed or jobs dispatched.
    const runtime = await installHydratedPortalRoutes(page, {
      previewTenantDenied: true,
      metadataFields: { raw_ingest_mode: {
        kind: "enum", default: "force_preview",
        options: [{ value: "force_preview", label: "Force preview" }],
      } },
    });
    let buildRequests = 0;
    let releaseBuild;
    const buildGate = new Promise((resolve) => { releaseBuild = resolve; });
    await page.route("**/__mock-portal/portal-build.js", async (route) => {
      buildRequests += 1;
      await buildGate;
      await route.fallback();
    });
    const metadataResponse = page.waitForResponse((response) =>
      new URL(response.url()).pathname === "/v1/config-metadata" && response.ok());
    try {
      await gotoHydratedPortal(page, "/portal?view=overview");
      await (await metadataResponse).finished();
      await expect(page.locator("#heroReadinessLabel")).toHaveText("Dispatch blocked");
      await expect.poll(() => runtime.previewPayloads.length).toBeGreaterThan(0);
      const previous = runtime.previewPayloads.at(-1);
      expect(previous.args.raw_ingest_mode).toBe("auto");
      await page.locator('[data-view-link="build"]').click();
      await expect.poll(() => buildRequests).toBe(1);
      await expect(page.locator("#rawIngestMode")).toHaveValue("auto");
      await page.locator('[data-view-link="overview"]').click();
      await expect(page.locator("body")).toHaveAttribute("data-console-view", "overview");
      const reconciledRequest = page.waitForRequest((request) =>
        new URL(request.url()).pathname === "/v1/config-preview"
        && request.method() === "POST"
        && request.postDataJSON()?.args?.raw_ingest_mode === "force_preview");
      releaseBuild();
      expect((await reconciledRequest).postDataJSON()).toEqual({
        ...previous, args: { ...previous.args, raw_ingest_mode: "force_preview" },
      });
      await expect(page.locator("#rawIngestMode")).toHaveValue("force_preview");
      await expect(page.locator("#heroReadinessLabel")).toHaveText("Dispatch blocked");
      await expect(page.locator("#overviewNextAction")).toContainText("path authorized for this workspace");
      await expect(page.locator("body")).toHaveAttribute("data-build-preview-loading", "false");
      await page.locator('[data-view-link="build"]').click();
      await page.locator("#buildStepTab4").click();
      await expect(page.locator("#buildPreviewStatus")).toHaveText("Preview invalid");
      await expect(page.locator("#dispatchReadinessReason")).toContainText("path authorized for this workspace");
      await expect(page.locator("#runJobBtn")).toBeDisabled();
      expect(runtime.jobSubmissions).toBe(0);
      expect(buildRequests).toBe(1);
    } finally {
      releaseBuild();
    }
  });

  test("direct-debug credentials remain page-only and are never restored after reload", async ({ page }, testInfo) => {
    const errors = [];
    const requests = [];
    page.on("pageerror", (error) => errors.push(error.message));
    page.on("request", (request) => {
      if (new URL(request.url()).pathname.startsWith("/v1/")) requests.push(request.headers());
    });
    await installHydratedPortalRoutes(page, { authMode: "direct_debug", legacyApiKeys: true });
    await gotoHydratedPortal(page, "/portal?view=build");
    await expect(page.locator("body")).toHaveAttribute("data-auth-mode", "direct_debug");
    await page.locator("#connectionDetails > summary").click();
    await expect(page.locator("#apiKeyInput")).toBeVisible();
    await expect(page.locator("#apiKeyInput")).toHaveValue("");
    await expect.poll(() => requests.length).toBeGreaterThan(0);
    expect(requests.every((headers) => !headers.authorization && !headers["x-api-key"])).toBe(true);
    const storedCredentials = () => page.evaluate(() => ({
      local: localStorage.getItem("tp_api_key"),
      session: sessionStorage.getItem("tp_api_key"),
    }));
    expect(await storedCredentials()).toEqual({ local: null, session: null });

    const authenticatedRequest = page.waitForRequest((request) =>
      new URL(request.url()).pathname === "/v1/config-preview"
      && request.headers().authorization === "Bearer page-only-token",
    );
    await page.locator("#apiKeyInput").fill("Bearer page-only-token");
    await page.locator("#apiKeyInput").press("Tab");
    expect((await authenticatedRequest).headers()["x-api-key"]).toBe("page-only-token");
    expect(await storedCredentials()).toEqual({ local: null, session: null });
    await expect(page.locator("#apiKeySection")).toContainText("Direct-debug tokens stay in this page only.");
    await page.locator("#connectionDetails").screenshot({ path: testInfo.outputPath("direct-debug-page-only.png") });

    requests.length = 0;
    await page.reload();
    await expect(page.locator("body")).toHaveAttribute("data-bootstrap-status", "ready");
    await expect(page.locator("#apiKeyInput")).toHaveValue("");
    await expect.poll(() => requests.length).toBeGreaterThan(0);
    expect(requests.every((headers) => !headers.authorization && !headers["x-api-key"])).toBe(true);
    expect(await storedCredentials()).toEqual({ local: null, session: null });
    expect(errors).toEqual([]);
  });

  for (const theme of ["light", "dark"]) {
    for (const width of [320, 390, 768, 1280, 1440]) {
      test(`workspace layout at ${width}px in ${theme} mode`, async ({ page }) => {
        await page.setViewportSize({ width, height: 900 });
        await page.emulateMedia({ colorScheme: theme, reducedMotion: "reduce" });
        await installHydratedPortalRoutes(page);
        for (const view of ["overview", "build", "operate", "review"]) {
          await gotoHydratedPortal(page, `/portal?view=${view}`);
          await expectNoHorizontalOverflow(page, `${view}, ${width}px, ${theme}`);
          const geometry = await page.evaluate(() => {
            const rect = (selector) => document.querySelector(selector).getBoundingClientRect().toJSON();
            return {
              bodyMargin: getComputedStyle(document.body).margin,
              panelBox: getComputedStyle(document.querySelector("#profile-shell")).boxSizing,
              topbar: rect(".portal-topbar"),
              nav: rect(".workspace-rail"),
              preset: rect("#presetSelect"),
              queue: rect("#queue-shell"),
              inspector: rect("#selected-job-shell"),
              artifacts: rect("#artifacts-shell"),
              overview: rect("#mission-shell"),
              draft: rect("#intelligence-shell"),
              overviewStats: rect("#overviewStatsRow"),
            };
          });
          expect(geometry.bodyMargin).toBe("0px");
          expect(geometry.panelBox).toBe("border-box");
          if (view === "overview") {
            for (const panel of [geometry.overview, geometry.draft]) {
              expect(Math.abs(panel.x - geometry.overviewStats.x)).toBeLessThan(2);
              expect(Math.abs(panel.width - geometry.overviewStats.width)).toBeLessThan(2);
            }
          }
          if (width >= 1280) {
            expect(geometry.topbar.height).toBeLessThan(120);
            if (view === "build") expect(geometry.preset.bottom).toBeLessThan(720);
            if (view === "operate") {
              expect(Math.abs(geometry.queue.y - geometry.inspector.y)).toBeLessThan(2);
              expect(geometry.queue.right).toBeLessThanOrEqual(geometry.inspector.x);
              expect(geometry.inspector.right).toBeLessThanOrEqual(geometry.artifacts.x);
            }
            if (view === "review") {
              expect(Math.abs(geometry.inspector.y - geometry.artifacts.y)).toBeLessThan(2);
              expect(geometry.inspector.right).toBeLessThanOrEqual(geometry.artifacts.x);
            }
          }
          if (width <= 390) expect(geometry.nav.height).toBeLessThan(100);
          if (view === 'build') {
            await expect(page.locator('#buildStepNextBtn')).toHaveCSS('background-image', /linear-gradient/);
          }
          if (width === 390 || width === 1280) {
            if (view === "operate" || view === "review") {
              // The shared deferred inspector inherits theme color after its first
              // paint. Sample contrast only once its idle badge has settled.
              await expect(page.locator("#selectedJobStateBadge")).toHaveCSS(
                "color", theme === "dark" ? "rgb(241, 245, 249)" : "rgb(15, 23, 42)"
              );
            }
            await expectNoWcagViolations(page, `${view}, ${width}px, ${theme}`);
            await page.screenshot({ path: test.info().outputPath(`${view}-${theme}-${width}.png`) });
          }
          if (view === "build") {
            for (const step of [2, 3, 4]) {
              await page.locator(`#buildStepTab${step}`).click();
              await expectNoHorizontalOverflow(page, `Build step ${step}, ${width}px, ${theme}`);
              if (step === 3) {
                const outputs = await page.evaluate(() => {
                  const rect = (selector) => document.querySelector(selector).getBoundingClientRect().toJSON();
                  const overflow = Array.from(document.querySelectorAll('#build-shell [data-switch-controls-wrap="true"]'))
                    .filter((element) => element.checkVisibility())
                    .filter((element) => {
                      const control = element.getBoundingClientRect();
                      const label = element.closest('label').getBoundingClientRect();
                      return control.left < label.left || control.right > label.right;
                    }).map((element) => element.closest('label').textContent.trim());
                  return { parameters: rect('#parameters-shell'), flags: rect('#flagsShellPanel'), overflow };
                });
                expect(outputs.overflow, 'Switch controls stay inside their labels').toEqual([]);
                if (width >= 1280) {
                  expect(Math.abs(outputs.parameters.x - outputs.flags.x)).toBeLessThan(2);
                  expect(Math.abs(outputs.parameters.width - outputs.flags.width)).toBeLessThan(2);
                }
              }
              if (width === 390 || width === 1280) {
                // Paint the deferred output and governance panels before axe
                // samples their translucent backgrounds below the fold.
                if (step === 3) {
                  await page.locator('#flags-shell').scrollIntoViewIfNeeded();
                  await page.locator('#governance-shell').scrollIntoViewIfNeeded();
                }
                await expectNoWcagViolations(page, `Build step ${step}, ${width}px, ${theme}`);
                await page.locator('#buildStepperShell').scrollIntoViewIfNeeded();
                await page.screenshot({ path: test.info().outputPath(`build-step${step}-${theme}-${width}.png`) });
              }
            }
          }
        }
      });
    }
  }

  for (const width of [640, 1920]) {
    test(`workspace navigation reflows and keeps keyboard focus visible at ${width}px`, async ({ page }) => {
      await page.setViewportSize({ width, height: 900 });
      await page.emulateMedia({ reducedMotion: "reduce" });
      await installHydratedPortalRoutes(page);
      await gotoHydratedPortal(page);

      for (const [view, headingSelector] of [
        ["build", "#buildStepTitle"],
        ["operate", "#operateViewTitle"],
        ["review", "#reviewViewTitle"],
        ["overview", "#overviewViewTitle"],
      ]) {
        const link = page.locator(`[data-view-link="${view}"]`);
        await link.focus();
        await page.keyboard.press("Enter");
        await expect(page.locator("body")).toHaveAttribute("data-console-view", view);
        await expect(link).toHaveAttribute("aria-current", "page");
        const heading = page.locator(headingSelector);
        await expect(heading).toBeFocused();
        await expectNoHorizontalOverflow(page, `${view} at ${width}px`);
        const geometry = await heading.evaluate((element) => {
          const rect = element.getBoundingClientRect();
          const header = document.querySelector('[data-ui="portal-topbar"]').getBoundingClientRect();
          return { top: rect.top, bottom: rect.bottom, headerBottom: header.bottom, height: window.innerHeight };
        });
        expect(geometry.top, `${view} heading should clear the fixed header`).toBeGreaterThanOrEqual(geometry.headerBottom - 1);
        expect(geometry.bottom, `${view} heading should remain in view`).toBeLessThanOrEqual(geometry.height + 1);
        await page.screenshot({ path: test.info().outputPath(`${view}-keyboard-${width}.png`) });
      }
    });
  }

  test("phone Build fields remain readable through each configuration step", async ({ page }) => {
    await page.setViewportSize({ width: 390, height: 844 });
    await installHydratedPortalRoutes(page);
    await gotoHydratedPortal(page, "/portal?view=build");

    for (const step of [1, 2, 3]) {
      await page.locator(`#buildStepTab${step}`).click();
      const fields = await page.locator('#build-shell input:not([type="checkbox"]):not([type="radio"]):not([type="hidden"]):not([type="file"]), #build-shell select, #build-shell textarea').evaluateAll((elements) =>
        elements.filter((element) => element.checkVisibility()).map((element) => ({
          id: element.id,
          fontSize: Number.parseFloat(getComputedStyle(element).fontSize),
        }))
      );
      expect(fields.length, `Build step ${step} should expose editable fields`).toBeGreaterThan(0);
      expect(fields.filter((field) => field.fontSize < 16), "Phone fields should avoid small text and focus zoom").toEqual([]);
      await expectNoHorizontalOverflow(page, `phone Build step ${step}`);
    }
  });

  for (const [state, progress, displayedProgress] of [["succeeded", 0, 100], ["running", 37, 37], ["failed", 42, 42]]) {
    test(`Operate shows consistent progress for ${state} jobs`, async ({ page }) => {
      await installHydratedPortalRoutes(page, { jobs: [{
        id: 'job-progress', pipeline: 'lux-depth-v3', state, progress,
        logs_tail: [], artifacts: { items: [] }, created_at: '2026-08-09T20:00:00Z',
      }] });
      await gotoHydratedPortal(page, '/portal?view=operate');
      await expect(page.locator('#selectedJobProgressText')).toHaveText(`${displayedProgress}%`);
      await expect(page.locator('#selectedJobProgressBar')).toHaveJSProperty('value', displayedProgress);
      await expect(page.locator('#queue-shell progress')).toHaveJSProperty('value', displayedProgress);
      await expect(page.locator('#queue-shell progress')).toHaveAttribute('aria-valuetext', `${displayedProgress}%`);
    });
  }

  test("Operate distinguishes waiting progress and restores measured progress when selection changes", async ({ page }) => {
    const cases = [
      { id: "job-queued", state: "queued", progress: 0, label: "Queued", waiting: true },
      { id: "job-running", state: "running", progress: 0, label: "In progress", waiting: true },
      { id: "job-measured", state: "running", progress: 37, label: "37%", waiting: false },
      { id: "job-complete", state: "succeeded", progress: 0, label: "100%", waiting: false },
      { id: "job-failed-zero", state: "failed", progress: 0, label: "Failed", waiting: false, progressState: "unavailable" },
      { id: "job-canceled-zero", state: "canceled", progress: 0, label: "Canceled", waiting: false, progressState: "unavailable" },
    ];
    await installHydratedPortalRoutes(page, {
      keepEventStreamOpen: true,
      jobs: cases.map(({ id, state, progress }) => ({
        id, state, progress, pipeline: "lux-depth-v3", logs_tail: [],
        artifacts: { items: [] }, created_at: "2026-08-09T20:00:00Z",
      })),
    });
    await gotoHydratedPortal(page, "/portal?view=operate&job=job-queued");

    for (const job of [...cases, cases[1], cases[2]]) {
      const row = page.locator(`[data-ui="queue-row"][data-job-id="${job.id}"]`);
      await row.locator('[data-action="inspect-job"]').click();
      await expect(page.locator("#selectedJobProgressText")).toHaveText(job.label);
      for (const progress of [page.locator("#selectedJobProgressBar"), row.locator("progress")]) {
        await expect(progress).toHaveAttribute("aria-valuetext", job.label);
        await expect(progress).toHaveAttribute("data-progress-state", job.progressState || (job.waiting ? "waiting" : "measured"));
        if (job.waiting) {
          await expect(progress).not.toHaveAttribute("value", /.+/);
          await expect(progress).toHaveJSProperty("position", -1);
        } else {
          await expect(progress).toHaveAttribute("value", String(job.state === "succeeded" ? 100 : job.progress));
          await expect(progress).toHaveJSProperty("position", job.state === "succeeded" ? 1 : job.progress / 100);
        }
      }
    }
  });

  test("completed jobs without outputs explain the result and retain access to logs", async ({ page }) => {
    await installHydratedPortalRoutes(page, { jobs: [{
      id: "job-no-outputs", pipeline: "lux-depth-v3", state: "succeeded", progress: 0,
      logs_tail: ["[INFO] Run finished; no output files requested."], artifacts: { items: [] },
      created_at: "2026-08-09T20:00:00Z", finished_at: "2026-08-09T20:00:06Z",
    }] });
    await gotoHydratedPortal(page, "/portal?view=operate");
    await expect(page.locator("#selectedJobRecoveryTitle")).toHaveText("Inspect the completed run");
    await expect(page.locator("#selectedJobRecoveryDetail")).toContainText("finished without indexed outputs");
    await expect(page.locator("#selectedJobRecoveryDetail")).toContainText("Logs and Run Details");
    await page.locator("#inspectorLogsTab").click();
    await expect(page.locator("#selectedJobLogPreview")).toContainText("no output files requested");
    await page.locator('[data-view-link="review"]').click();
    await expect(page.locator("#reviewStatusTitle")).toHaveText("Run completed without indexed outputs");
    await expect(page.locator("#emptyArtifactTitle")).toHaveText("Run completed without indexed outputs");
    await expect(page.locator("#reviewStatusAction")).toContainText("Logs and Run Details");
    await expect(page.locator("#emptyArtifactDetail")).toContainText("The run has finished");
  });

  test("canceled jobs without outputs show cancellation recovery instead of failure", async ({ page }) => {
    await installHydratedPortalRoutes(page, { jobs: [{
      id: "job-canceled-empty", pipeline: "lux-depth-v3", state: "canceled", progress: 0,
      logs_tail: [], artifacts: { items: [] }, created_at: "2026-08-09T20:00:00Z",
    }] });
    await gotoHydratedPortal(page, "/portal?view=operate");
    await expect(page.locator("#selectedJobRecoveryTitle")).toHaveText("Run canceled");
    await expect(page.locator("#selectedJobRecoveryDetail")).toHaveText("No outputs were indexed. Prepare another run in Build.");
    await page.locator('[data-view-link="review"]').click();
    await expect(page.locator("#reviewStatusTitle")).toHaveText("Run canceled before review outputs were ready");
    await expect(page.locator("#emptyArtifactTitle")).toHaveText("No reviewable outputs indexed");
    await expect(page.locator("#emptyArtifactDetail")).not.toContainText("failure");
  });

  test("failed jobs without outputs expose one recovery action per surface", async ({ page }) => {
    await installHydratedPortalRoutes(page, { jobs: [{
      id: 'job-failed', pipeline: 'lux-depth-v3', state: 'failed', progress: 0,
      logs_tail: ["ModuleNotFoundError: No module named 'jsonschema'"],
      artifacts: { items: [] }, error: { code: 'RUNNER_EXIT_NONZERO', message: 'runner exited with code 1' },
      created_at: '2026-08-09T20:00:00Z',
    }] });
    await gotoHydratedPortal(page, '/portal?view=operate');
    await expect(page.locator('#consoleActionRailActions').getByRole('button', { name: 'Return to Build' })).toHaveCount(1);
    await expect(page.locator('#selectedJobRecoverySecondaryBtn')).toBeHidden();
    await page.locator('[data-view-link="review"]').click();
    await expect(page.locator('#reviewStatusPrimaryBtn')).toHaveText('Return to Build');
    await expect(page.locator('#reviewStatusSecondaryBtn')).toBeHidden();
    await page.screenshot({ path: test.info().outputPath('failed-job-recovery.png') });
  });

  test("terminal failure recovery supersedes a prior stream disconnect without removing Timeline history", async ({ page }, testInfo) => {
    const job = {
      id: "job-disconnected-failure", pipeline: "lux-depth", state: "running", progress: 0,
      logs_tail: [], artifacts: { items: [] }, created_at: "2026-08-09T20:00:00Z",
    };
    await installHydratedPortalRoutes(page, { jobs: [job] });
    let releaseFailure;
    const failureGate = new Promise((resolve) => { releaseFailure = resolve; });
    let streamResponses = 0;
    await page.route("**/v1/jobs/job-disconnected-failure/events", async (route) => {
      streamResponses += 1;
      if (streamResponses > 1) await failureGate;
      await route.fulfill({
        status: 200, contentType: "text/event-stream; charset=utf-8",
        body: streamResponses === 1
          ? "retry: 1000\n: interrupted stream\n\n"
          : `event: done\ndata: ${JSON.stringify({ state: "failed", exit_code: 1, error: job.error })}\n\n`,
      });
    });
    await gotoHydratedPortal(page, "/portal?view=operate");
    await expect(page.locator("#selectedJobTransportAlert")).toContainText(/disconnected|connection dropped/i);
    const warningDetail = await page.locator("#selectedJobTransportAlert").innerText();
    Object.assign(job, {
      state: "failed", finished_at: new Date().toISOString(),
      error: { code: "RUNNER_EXIT_NONZERO", message: "runner exited with code 1" },
      logs_tail: ["PermissionError: runtime bytecode cache is not writable"],
    });
    releaseFailure();
    await expect(page.locator("#selectedJobRecoveryTitle")).toHaveText("Inspect failure before rerun", { timeout: 10000 });
    await expect(page.locator("#selectedJobRecoveryDetail")).toContainText("Inspect the failure in Logs");
    await expect(page.locator("#selectedJobRecoveryDetail")).not.toContainText("Reconnecting");
    await expect(page.locator("#selectedJobSummary")).toContainText("RUNNER_EXIT_NONZERO");
    await expect(page.locator("#selectedJobStreamStatus")).toContainText("Closed");
    await expect(page.locator("#selectedJobTransportAlert")).toBeHidden();
    await page.locator("#inspectorLogsTab").click();
    await expect(page.locator("#selectedJobLogPreview")).toContainText("runtime bytecode cache is not writable");
    await page.locator("#inspectorTimelineTab").click();
    await expect(page.locator("#selectedJobTimelineList")).toContainText(warningDetail);
    await expect(page.locator("#selectedJobTimelineList")).toContainText("Run failed");
    await page.screenshot({ path: testInfo.outputPath("terminal-failure-warning-history.png") });
  });

  for (const [reason, title, message] of [
    ['unsupported_icc_profile', 'Convert to sRGB before rerun',
      'Input uses an unsupported ICC profile. Convert the image to sRGB with a profile-aware editor and upload the converted file. If Auto rejects its sRGB profile, select sRGB only for that converted file, then create a new job. Do not relabel Adobe RGB as sRGB.'],
    ['ambiguous_input_color', 'Confirm input color before rerun',
      'Input color could not be determined. Select sRGB or linear sRGB only when it matches the source encoding, or convert the image to sRGB with an embedded profile, then create a new job.'],
  ]) {
    test(`failed ${reason} jobs show recovery guidance and retrieve saved logs once`, async ({ page }) => {
      const savedLog = `Stage preprocess failed: ${reason}`;
      const runtime = await installHydratedPortalRoutes(page, {
        omitListLogs: true,
        jobDetailDelayMs: 200,
        jobs: [{
          id: 'job-color', pipeline: 'lux-depth', state: 'failed', progress: 0,
          logs_tail: [savedLog], artifacts: { items: [] },
          error: { code: 'RUNNER_EXIT_NONZERO', message, details: { exit_code: 1, stage: 'preprocess', reason } },
          created_at: '2026-08-09T20:00:00Z',
        }, {
          id: 'job-unselected', pipeline: 'lux-depth', state: 'failed', progress: 0,
          logs_tail: ['Other saved logs'], artifacts: { items: [] },
          created_at: '2026-08-09T19:00:00Z',
        }],
      });
      await gotoHydratedPortal(page, '/portal?view=operate&job=job-color');
      await expect(page.locator('#selectedJobSummary')).toContainText(message);
      await expect(page.locator('#selectedJobRecoveryTitle')).toHaveText(title);
      await expect(page.locator('#selectedJobRecoveryDetail')).toHaveText(message);
      await page.locator('#inspectorLogsTab').click();
      await expect(page.locator('#selectedJobLogPreview')).toContainText(savedLog);
      expect(runtime.jobDetailRequests).toEqual(['job-color']);
      await page.locator('#inspectorOverviewTab').click();
      await page.locator('[data-job-id="job-color"][data-action="inspect-job"]').click();
      await page.locator('#inspectorLogsTab').click();
      await expect(page.locator('#selectedJobLogPreview')).toContainText(savedLog);
      expect(runtime.jobDetailRequests).toEqual(['job-color']);
      for (const width of [390, 1280]) {
        await page.setViewportSize({ width, height: 1000 });
        await expectNoHorizontalOverflow(page);
      }
    });
  }

  test("failed saved-log hydration remains explicit and retries on reselection", async ({ page }) => {
    const runtime = await installHydratedPortalRoutes(page, {
      omitListLogs: true, jobDetailFailureCount: 1,
      jobs: [{
        id: 'job-saved-logs', pipeline: 'lux-depth', state: 'failed', progress: 0,
        logs_tail: ['Saved preprocess diagnostic'], artifacts: { items: [] },
        created_at: '2026-08-09T20:00:00Z',
      }],
    });
    await gotoHydratedPortal(page, '/portal?view=operate');
    await page.locator('#inspectorLogsTab').click();
    await expect(page.locator('#selectedJobLogPreview')).toContainText('Logs unavailable. Select this run again to retry.');
    expect(runtime.jobDetailRequests).toHaveLength(1);
    await page.locator('[data-job-id="job-saved-logs"][data-action="inspect-job"]').click();
    await page.locator('#inspectorLogsTab').click();
    await expect(page.locator('#selectedJobLogPreview')).toContainText('Saved preprocess diagnostic');
    expect(runtime.jobDetailRequests).toHaveLength(2);
  });

  test("Build navigation preserves focus, exposes preview details, and never implies approval from the step number", async ({ page }) => {
    const runtime = await installHydratedPortalRoutes(page, {
      preview: {
        field_errors: [{ field: "input_dir", code: "input_directory_unavailable", message: "Choose a readable input folder." }],
      },
    });
    await gotoHydratedPortal(page, "/portal?view=build");
    const details = page.locator('[data-ui="build-validation-details"]');
    await expect(details).not.toHaveAttribute("open", "");
    await expect(page.locator("#buildPreviewStatus")).toHaveAttribute("data-tone", "blocked");
    await details.locator("summary").click();
    await expect(page.locator("#buildPulsePreview")).toBeVisible();
    await details.locator("summary").click();

    for (const [step, next] of [[2, "Paths"], [3, "Outputs"], [4, "Dispatch"]]) {
      await expect(page.locator("#buildStepNextBtn")).toHaveText(`Next: ${next}`);
      await page.locator("#buildStepNextBtn").click();
      await expect(page.locator(`#buildStepTab${step}`)).toBeFocused();
      await expect(page.locator(`#buildStepTab${step}`)).toHaveAttribute("aria-current", "step");
    }
    await expect(page.locator("#parameters-shell")).toBeHidden();
    await expect(page.locator("#cli-shell")).toBeVisible();
    await expect(page.locator("#buildStepNextBtn")).toHaveText("Final step");
    await expect(page.locator("#buildStepNextBtn")).toBeDisabled();
    await expect(page.locator("#runJobBtn")).toBeDisabled();
    expect(runtime.jobSubmissions).toBe(0);
    await page.locator("#buildStepBackBtn").click();
    await expect(page.locator("#buildStepTab3")).toBeFocused();
    await expect(page.locator("#parameters-shell")).toBeVisible();
    await expect(page.locator("#cli-shell")).toBeHidden();
  });

  test("deep links hydrate the intended surface and reserve the context rail for Operate", async ({ page }) => {
    await installHydratedPortalRoutes(page);

    const viewContracts = [
      { view: "overview", affordance: '[data-ui="overview-grid"]', contextVisible: false },
      { view: "build", affordance: '[data-ui="build-stepper"]', contextVisible: false },
      { view: "operate", affordance: '[data-ui="operate-grid"]', contextVisible: true },
      { view: "review", affordance: '[data-ui="review-surface"]', contextVisible: false },
    ];
    const contextShell = page.locator('[data-ui="console-context-shell"]');

    for (const { view, affordance, contextVisible } of viewContracts) {
      await gotoHydratedPortal(page, `/portal?view=${view}`);
      await expect(page.locator("body")).toHaveAttribute("data-console-view", view);
      await expect(page.locator(`[data-view-link="${view}"]`)).toHaveAttribute("aria-current", "page");
      await expect(page.locator(affordance)).toBeVisible();
      if (contextVisible) {
        await expect(contextShell).toBeVisible();
        await expect(contextShell.locator(".portal-context-head")).toBeHidden();
      } else {
        await expect(contextShell).toBeHidden();
      }
    }
  });

  test("navigation keeps page semantics and opens empty Review by mouse and keyboard", async ({ page }) => {
    await installHydratedPortalRoutes(page);
    await gotoHydratedPortal(page);

    const overviewLink = page.locator('[data-view-link="overview"]');
    const reviewLink = page.locator('[data-view-link="review"]');
    const viewTitle = page.locator("#consoleViewTitle");
    const overviewTitle = page.locator("#overviewViewTitle");
    const reviewTitle = page.locator("#reviewViewTitle");
    const statusRegion = page.locator("#portalA11yStatus");

    await expect(overviewLink).toHaveAttribute("aria-current", "page");
    await expect(page.locator("[data-view-link][aria-current='page']")).toHaveCount(1);
    await expect(page.locator("[data-view-link][aria-selected]")).toHaveCount(0);

    await reviewLink.click();
    await expect(page).toHaveURL(/\/portal\?view=review$/);
    await expect(page.locator("body")).toHaveAttribute("data-console-view", "review");
    await expect(reviewLink).toHaveAttribute("aria-current", "page");
    await expect(overviewLink).not.toHaveAttribute("aria-current", /.+/);
    await expect(viewTitle).toHaveText("Review");
    await expect(reviewTitle).toBeFocused();
    await expect(statusRegion).toContainText("Review view opened.");
    await expect(page.locator("#emptyArtifactState")).toBeVisible();

    await overviewLink.click();
    await expect(viewTitle).toHaveText("Overview");
    await expect(overviewTitle).toBeFocused();
    await page.keyboard.press("4");
    await expect(page).toHaveURL(/\/portal\?view=review$/);
    await expect(reviewLink).toHaveAttribute("aria-current", "page");
    await expect(viewTitle).toHaveText("Review");
    await expect(reviewTitle).toBeFocused();
    await expect(statusRegion).toContainText("Review view opened.");
    await expect(page.locator("[data-view-link][aria-selected]")).toHaveCount(0);
  });

  test("mobile workspace navigation keeps the focused surface heading in view", async ({ page }) => {
    await page.setViewportSize({ width: 390, height: 844 });
    await installHydratedPortalRoutes(page);
    await gotoHydratedPortal(page);

    for (const [view, headingId] of [["operate", "#operateViewTitle"], ["review", "#reviewViewTitle"]]) {
      await page.locator(`[data-view-link="${view}"]`).click();
      const heading = page.locator(headingId);
      await expect(heading).toBeFocused();
      const visibility = await heading.evaluate((element) => {
        const rect = element.getBoundingClientRect();
        const topbarBottom = document.querySelector('[data-ui="portal-topbar"]')?.getBoundingClientRect().bottom || 0;
        return {
          bottom: rect.bottom,
          top: rect.top,
          topbarBottom,
          viewportHeight: window.innerHeight,
        };
      });
      expect(visibility.top).toBeGreaterThanOrEqual(visibility.topbarBottom - 1);
      expect(visibility.bottom).toBeLessThanOrEqual(visibility.viewportHeight + 1);
    }
  });

  test("deferred Operate assets stay idle until an active dispatch or Operate workspace", async ({ page }) => {
    const requestedScripts = [];
    page.on("request", (request) => {
      const pathname = new URL(request.url()).pathname;
      if (pathname.startsWith("/__mock-portal/") && pathname.endsWith(".js")) {
        requestedScripts.push(path.posix.basename(pathname));
      }
    });
    await installHydratedPortalRoutes(page);
    await gotoHydratedPortal(page);

    await page.waitForTimeout(200);
    expect(requestedScripts).not.toContain("portal-operate.js");

    await page.locator('[data-view-link="build"]').click();
    await expect(page).toHaveURL(/\/portal\?view=build$/);
    await page.waitForTimeout(200);
    expect(requestedScripts).not.toContain("portal-operate.js");

    await page.locator("#buildStepTab4").click();
    await page.locator("#runJobBtn").click();
    await expect(page.locator("#runJobBtn")).toHaveText("Open Live Job");
    await expect.poll(() => requestedScripts.includes("portal-operate.js")).toBe(true);
    await expect(page.locator('[data-ui="queue-row"][data-job-id="job-dispatched"]')).toHaveCount(1);

    await page.locator('[data-view-link="operate"]').click();
    await expect(page).toHaveURL(/view=operate/);
  });

  test("unchanged health polling does not mutate visible status or empty Review announcements", async ({ page }) => {
    await installHydratedPortalRoutes(page);
    await gotoHydratedPortal(page, "/portal?view=review");
    await expect(page.locator("#artifactMeta")).toHaveText("No job selected");
    await expect(page.locator(".topbar-status")).toHaveAttribute("role", "group");
    await expect(page.locator(".topbar-status")).not.toHaveAttribute("aria-live", /.+/);

    await page.evaluate(() => {
      window.__uxStatusMutationCounts = { health: 0, empty: 0 };
      const observe = (element, key) => {
        const observer = new MutationObserver((records) => {
          window.__uxStatusMutationCounts[key] += records.length;
        });
        observer.observe(element, { childList: true, characterData: true, subtree: true });
      };
      observe(document.querySelector(".topbar-status"), "health");
      observe(document.getElementById("emptyArtifactState"), "empty");
    });

    const healthResponse = page.waitForResponse((response) => new URL(response.url()).pathname === "/healthz");
    await page.evaluate(() => document.dispatchEvent(new Event("visibilitychange")));
    await healthResponse;
    await page.waitForTimeout(100);
    await expect.poll(() => page.evaluate(() => window.__uxStatusMutationCounts)).toEqual({ health: 0, empty: 0 });
  });

  test("delayed profile loading cannot open after leaving Build", async ({ page }) => {
    await installHydratedPortalRoutes(page, { profileAssetDelayMs: 700 });
    await gotoHydratedPortal(page, "/portal?view=build");

    await page.locator("#saveProfileBtn").click();
    await page.locator('[data-view-link="overview"]').click();
    await expect(page).toHaveURL(/\/portal\?view=overview$/);
    await expect(page.locator("#overviewViewTitle")).toBeFocused();
    await page.waitForTimeout(850);
    await expect(page.locator("#profileManagerDialog")).toBeHidden();
    await expect(page.locator("#overviewViewTitle")).toBeFocused();
  });

  test("another modal cancels a pending profile-open intent", async ({ page }) => {
    await installHydratedPortalRoutes(page, { profileAssetDelayMs: 700 });
    await gotoHydratedPortal(page, "/portal?view=build");

    await page.locator("#saveProfileBtn").click();
    await page.locator("#shortcutsBtn").click();
    await expect(page.locator("#shortcutsModal")).toBeVisible();
    await page.waitForTimeout(850);
    await expect(page.locator("#profileManagerDialog")).toBeHidden();
    await expect(page.locator("#closeShortcutsBtn")).toBeFocused();

    await page.locator("#closeShortcutsBtn").click();
    await expect(page.locator("#shortcutsModal")).toBeHidden();
    await expect(page.locator("#shortcutsBtn")).toBeFocused();
    await expect(page.locator("#profileManagerDialog")).toBeHidden();
  });

  test("dispatch and copy shortcuts are scoped to ready Build step 4 outside typing targets", async ({ page }) => {
    await installHydratedPortalRoutes(page);
    await gotoHydratedPortal(page);

    await page.evaluate(() => {
      window.__uxRuntimeShortcutCalls = { dispatch: 0, copy: 0 };
      document.getElementById("runJobBtn").click = () => {
        window.__uxRuntimeShortcutCalls.dispatch += 1;
      };
      document.getElementById("copyCliBtn").click = () => {
        window.__uxRuntimeShortcutCalls.copy += 1;
      };
    });

    await page.keyboard.press("Control+Enter");
    await page.keyboard.press("Control+Alt+C");
    await expect.poll(() => page.evaluate(() => window.__uxRuntimeShortcutCalls)).toEqual({ dispatch: 0, copy: 0 });

    await page.locator('[data-view-link="build"]').click();
    await expect(page).toHaveURL(/\/portal\?view=build$/);
    await expect(page.locator("#consoleViewTitle")).toHaveText("Build");
    await expect(page.locator("#buildStepTitle")).toBeFocused();
    await page.keyboard.press("Control+Enter");
    await expect.poll(() => page.evaluate(() => window.__uxRuntimeShortcutCalls)).toEqual({ dispatch: 0, copy: 0 });
    await page.keyboard.press("Control+Alt+C");
    await expect.poll(() => page.evaluate(() => window.__uxRuntimeShortcutCalls)).toEqual({ dispatch: 0, copy: 0 });

    await page.locator("#buildStepTab4").click();
    const dispatchButton = page.locator("#runJobBtn");
    await expect(dispatchButton).toBeEnabled();

    await page.evaluate(() => {
      document.getElementById("runJobBtn").disabled = true;
    });
    await page.keyboard.press("Control+Enter");
    await expect.poll(() => page.evaluate(() => window.__uxRuntimeShortcutCalls.dispatch)).toBe(0);

    await page.evaluate(() => {
      document.getElementById("runJobBtn").disabled = false;
      document.getElementById("buildStepTab4").focus();
    });
    await page.keyboard.press("Control+Enter");
    await page.keyboard.press("Control+Alt+C");
    await expect.poll(() => page.evaluate(() => window.__uxRuntimeShortcutCalls)).toEqual({ dispatch: 1, copy: 1 });

    await page.evaluate(() => {
      const typingTarget = document.createElement("input");
      typingTarget.type = "text";
      typingTarget.dataset.ui = "hydrated-shortcut-typing-target";
      typingTarget.value = "keep keyboard input isolated";
      document.getElementById("cli-shell").appendChild(typingTarget);
      typingTarget.focus();
    });
    await expect(page.locator('[data-ui="hydrated-shortcut-typing-target"]')).toBeFocused();
    await page.keyboard.press("Control+Enter");
    await page.keyboard.press("Control+Alt+C");
    await expect.poll(() => page.evaluate(() => window.__uxRuntimeShortcutCalls)).toEqual({ dispatch: 1, copy: 1 });
  });

  test("failed cancellation remains pending until response then restores Retry Cancel and focus", async ({ page }) => {
    const runningJob = {
      id: "job-running",
      pipeline: "lux-depth-v3",
      state: "running",
      progress: 42,
      logs_tail: ["[INFO] Processing source images."],
      artifacts: [],
      created_at: "2026-08-09T20:00:00Z",
      started_at: "2026-08-09T20:00:01Z",
      updated_at: "2026-08-09T20:00:05Z",
      events_url: "/v1/jobs/job-running/events",
    };
    const runtime = await installHydratedPortalRoutes(page, {
      jobs: [runningJob],
      cancelFailure: true,
      cancelDelayMs: 400,
    });
    await gotoHydratedPortal(page, "/portal?view=operate");

    const cancelButton = page.locator('[data-action="cancel-job"][data-job-id="job-running"]');
    const queueRow = page.locator('[data-ui="queue-row"][data-job-id="job-running"]');
    await expect(cancelButton).toBeVisible();
    await expect(cancelButton).toHaveText("Cancel");
    await expect(page.locator("#portalA11yStatus")).toHaveCount(1);
    await page.evaluate(() => {
      const statusRegion = document.getElementById("portalA11yStatus");
      const failureMessage = "Cancellation was not confirmed for job job-running. The job remains active. Retry Cancel.";
      window.__cancelFailureAnnouncementCount = 0;
      new MutationObserver(() => {
        if (statusRegion.textContent.trim() === failureMessage) {
          window.__cancelFailureAnnouncementCount += 1;
        }
      }).observe(statusRegion, { childList: true, characterData: true, subtree: true });
    });

    await cancelButton.click();
    await expect(cancelButton).toHaveAttribute("aria-disabled", "true");
    await expect(cancelButton).toHaveAttribute("aria-busy", "true");
    await expect(cancelButton).toHaveText("Canceling…");
    await expect(cancelButton).toBeFocused();
    await expect(page.locator("#portalA11yStatus")).toContainText("Canceling job job-running.");

    await expect(cancelButton).toBeEnabled();
    await expect(cancelButton).toHaveText("Retry Cancel");
    await expect(cancelButton).toBeFocused();
    await expect(queueRow).toContainText("running");
    await expect(queueRow).toContainText("Cancellation was not confirmed");
    await expect(page.locator("#portalA11yStatus")).toContainText(
      "Cancellation was not confirmed for job job-running. The job remains active. Retry Cancel.",
    );
    await expect.poll(() => page.evaluate(() => window.__cancelFailureAnnouncementCount)).toBe(1);
    expect(runtime.cancelRequests).toBe(1);
  });

  test("Operate exposes semantic queue controls, inspector keyboarding, and successful cancel focus", async ({ page }) => {
    const runningJob = {
      id: "job-cancel-success",
      pipeline: "lux-depth-v3",
      state: "running",
      progress: 61,
      logs_tail: ["[INFO] Rendering governed output."],
      artifacts: { items: [] },
      created_at: "2026-08-09T20:00:00Z",
      started_at: "2026-08-09T20:00:01Z",
      updated_at: "2026-08-09T20:00:05Z",
      events_url: "",
    };
    const runtime = await installHydratedPortalRoutes(page, {
      jobs: [runningJob],
      keepEventStreamOpen: true,
    });
    await gotoHydratedPortal(page, "/portal?view=operate");
    expect(await page.evaluate(() => window.EventSource.name)).toBe("HydratedUxEventSource");

    const queue = page.locator("#jobList");
    const row = page.locator('[data-ui="queue-row"][data-job-id="job-cancel-success"]');
    const inspectButton = row.locator('[data-action="inspect-job"]');
    const cancelButton = row.locator('[data-action="cancel-job"]');
    await expect(queue).toHaveAttribute("role", "list");
    await expect(row).toHaveCount(1);
    await expect.poll(() => row.evaluate((element) => element.tagName)).toBe("LI");
    await expect(inspectButton).toHaveAttribute("aria-pressed", "true");
    await expect(cancelButton).toHaveText("Cancel");
    await expect(page.locator("#queueDeltaStatus")).toContainText("Queue has 1 job; 1 active.");

    const timelineTab = page.locator("#inspectorTimelineTab");
    const logsTab = page.locator("#inspectorLogsTab");
    const overviewTab = page.locator("#inspectorOverviewTab");
    await expect(timelineTab).toHaveAttribute("aria-selected", "true");
    await timelineTab.focus();
    await page.keyboard.press("End");
    await expect(logsTab).toBeFocused();
    await expect(logsTab).toHaveAttribute("aria-selected", "true");
    await page.keyboard.press("Home");
    await expect(overviewTab).toBeFocused();
    await expect(overviewTab).toHaveAttribute("aria-selected", "true");

    await cancelButton.click();
    await expect(row).toContainText("canceled");
    await expect(cancelButton).toBeHidden();
    await expect(inspectButton).toBeFocused();
    await expect(page.locator("#portalA11yStatus")).toContainText("Job job-cancel-success canceled.");
    await expect(page.locator("#queueDeltaStatus")).toContainText("Queue has 1 job; 1 active.");
    await expect(page.locator("#queueDeltaStatus")).not.toContainText("Job job-cancel-success is now canceled.");
    expect(runtime.cancelRequests).toBe(1);
    expect(runtime.eventStreamRequests).toBe(0);
    await expectNoWcagViolations(page, "Portal Operate surface");
  });

  test("hung cancellation is bounded and restores Retry Cancel before detail refresh settles", async ({ page }) => {
    const runningJob = {
      id: "job-cancel-timeout",
      pipeline: "lux-depth-v3",
      state: "running",
      progress: 27,
      logs_tail: [],
      artifacts: { items: [] },
      created_at: "2026-08-09T20:00:00Z",
      updated_at: "2026-08-09T20:00:05Z",
      events_url: "/v1/jobs/job-cancel-timeout/events",
    };
    const runtime = await installHydratedPortalRoutes(page, {
      jobs: [runningJob],
      cancelFailure: true,
      cancelDelayMs: 7000,
      jobDetailDelayMs: 7000,
    });
    await gotoHydratedPortal(page, "/portal?view=operate");

    const cancelButton = page.locator('[data-action="cancel-job"][data-job-id="job-cancel-timeout"]');
    await cancelButton.click();
    await expect(cancelButton).toHaveText("Canceling…");
    await expect(cancelButton).toHaveAttribute("aria-busy", "true");
    await expect(cancelButton).toHaveText("Retry Cancel", { timeout: 6500 });
    await expect(cancelButton).not.toHaveAttribute("aria-busy", /.+/);
    await expect(cancelButton).toBeFocused();
    await expect(page.locator("#portalA11yStatus")).toContainText("Retry Cancel");
    expect(runtime.cancelRequests).toBe(1);
  });

  test("dispatch exposes an Open Live Job handoff into Operate", async ({ page }) => {
    const runtime = await installHydratedPortalRoutes(page);
    await gotoHydratedPortal(page, "/portal?view=build");
    await page.locator("#buildStepTab4").click();
    const dispatchButton = page.locator("#runJobBtn");
    await expect(dispatchButton).toBeEnabled();
    await dispatchButton.click();
    await expect(dispatchButton).toHaveText("Open Live Job");
    await expect(dispatchButton).toBeFocused();
    expect(runtime.jobSubmissions).toBe(1);

    await dispatchButton.click();
    await expect(page).toHaveURL(/view=operate.*job=job-dispatched|job=job-dispatched.*view=operate/);
    await expect(page.locator("#operateViewTitle")).toBeFocused();
    await expect(page.locator('[data-ui="queue-row"][data-job-id="job-dispatched"]')).toBeVisible();
  });

  for (const previewImageFails of [false, true]) {
    test(`Review exposes artifact text with preview failure=${previewImageFails}`, async ({ page }) => {
      const completedJob = {
        id: "job-reviewable",
        pipeline: "lux-depth-v3",
        state: "succeeded",
        progress: 100,
        logs_tail: ["[INFO] Output indexed."],
        artifacts: {
          items: [
            {
              path: "outputs/depth-primary.png",
              relative_path: "outputs/depth-primary.png",
              artifact_type: "image",
              media_kind: "image",
              previewable: true,
              browser_previewable: true,
              preview_url: "/v1/jobs/job-reviewable/artifacts/outputs%2Fdepth-primary.png",
              content_type: "image/png",
              size_bytes: 68,
              sha256: "a".repeat(64),
              display_hint: { role: "primary", label: "Primary depth", priority: 1 },
            },
          ],
        },
        created_at: "2026-08-09T20:00:00Z",
        finished_at: "2026-08-09T20:00:05Z",
        updated_at: "2026-08-09T20:00:05Z",
      };
      completedJob.artifacts.items.push({
        ...completedJob.artifacts.items[0],
        path: "outputs/secondary.png",
        relative_path: "outputs/secondary.png",
        preview_url: "/v1/jobs/job-reviewable/artifacts/outputs%2Fsecondary.png",
        display_hint: { role: "secondary", label: "Secondary depth", priority: 0 },
      });
      const runtime = await installHydratedPortalRoutes(page, { jobs: [completedJob], previewImageFails });
      await gotoHydratedPortal(page, "/portal?view=review");
      await page.locator('#artifactThumbnailRail [data-artifact-path="outputs/depth-primary.png"]').click();

      const preview = page.locator("#artifactPreviewSoloImage");
      if (previewImageFails) {
        await expect(preview).toBeHidden();
        await expect(page.locator("#artifactMetadataCard")).toContainText("Preview could not be loaded");
        await expect(page.locator("#openArtifactBtn")).toBeEnabled();
        await expect(page.locator("#downloadArtifactBtn")).toBeEnabled();
        // Re-render the selection: a failed image should stay in its useful fallback.
        await page.locator('[data-view-link="operate"]').click();
        await page.locator('[data-view-link="review"]').click();
        await expect(preview).toBeHidden();
        await expect(page.locator("#artifactMetadataCard")).toContainText("Preview could not be loaded");
      } else {
        await expect(preview).toBeVisible();
        await expect.poll(() => preview.evaluate((image) => image.naturalWidth)).toBeGreaterThan(0);
      }
      await expect(preview).toHaveAttribute("alt", "Primary depth preview: outputs/depth-primary.png");
      await expect(page.locator("#artifactThumbnailRail")).toHaveAttribute("role", "group");
      await expect(page.locator('#artifactThumbnailRail [data-artifact-path="outputs/depth-primary.png"]'))
        .toHaveAccessibleName(/depth-primary\.png Primary depth.*68 B$/);
      await expect(page.locator('#artifactThumbnailRail [data-artifact-path="outputs/secondary.png"]'))
        .toHaveAccessibleName(/secondary\.png Secondary depth.*68 B$/);
      await expect(page.locator('#artifactThumbnailRail [data-artifact-path="outputs/depth-primary.png"]'))
        .toHaveAccessibleDescription("outputs/depth-primary.png");
      await expect(page.locator('#artifactThumbnailRail [data-artifact-path="outputs/secondary.png"]'))
        .toHaveAccessibleDescription("outputs/secondary.png");
      await expect(page.locator("#reviewStatusBanner")).toContainText(/Review|artifact/i);
      await expectNoWcagViolations(page, "Portal Review surface");

      const thumbnails = page.locator("#artifactThumbnailRail img");
      await expect(thumbnails).toHaveCount(2);
      await expect.poll(() => thumbnails.evaluateAll((images) => images.every((image) => image.complete))).toBe(true);
      const thumbnailNodes = await thumbnails.elementHandles();
      const initialRequests = runtime.artifactRequests.length;
      for (let index = 0; index < 3; index += 1) {
        await page.locator('[data-view-link="operate"]').click();
        await page.locator('[data-view-link="review"]').click();
      }
      expect(runtime.artifactRequests).toHaveLength(initialRequests);
      for (const node of thumbnailNodes) expect(await node.evaluate((image) => image.isConnected)).toBe(true);

      if (!previewImageFails) {
        const compare = page.locator("#artifactCompareBtn");
        await compare.focus();
        await page.keyboard.press("Enter");
        await expect(compare).toHaveAttribute("aria-pressed", "true");
        await expect(page.locator("#artifactPreviewPrimaryCaption")).toHaveText("Selected · outputs/depth-primary.png");
        await expect(page.locator("#artifactCompareCaption")).toHaveText("Comparison · outputs/secondary.png");
        await expect(page.locator("#reviewCompareTitle")).toHaveText("Side-by-side comparison");
        for (const theme of ["light", "dark"]) {
          await page.emulateMedia({ colorScheme: theme, reducedMotion: "reduce" });
          for (const width of [390, 1280]) {
            await page.setViewportSize({ width, height: 900 });
            await expect(page.locator("#artifactPreviewImage")).toBeVisible();
            await expect(page.locator("#artifactCompareImage")).toBeVisible();
            const artboard = await page.locator("#artifactPreviewStage").evaluate((element) => ({
              background: getComputedStyle(element).backgroundColor.match(/\d+/g).slice(0, 3).map(Number),
              height: element.getBoundingClientRect().height,
            }));
            expect(Math.max(...artboard.background) - Math.min(...artboard.background), "Review surrounds photographs with neutral gray").toBeLessThanOrEqual(1);
            expect(artboard.height, "Review provides a substantial image area").toBeGreaterThanOrEqual(280);
            await expectNoHorizontalOverflow(page, `populated comparison ${theme} at ${width}px`);
            await expectNoWcagViolations(page, `populated comparison ${theme} at ${width}px`);
            await page.locator("#artifactPreviewStage").scrollIntoViewIfNeeded();
            await expect.poll(() => page.locator("#artifactPreviewImage").evaluate((image) =>
              image.checkVisibility({ contentVisibilityAuto: true })
            ), { message: "Scrolled Review preview has left content-visibility deferral" }).toBe(true);
            await page.screenshot({ path: test.info().outputPath(`review-comparison-${theme}-${width}.png`) });
          }
        }
        await compare.focus();
        await page.keyboard.press("Enter");
        await expect(compare).toHaveAttribute("aria-pressed", "false");
        await expect(page.locator("#artifactPreviewSoloImage")).toBeVisible();
      }

      const secondary = page.locator('#artifactThumbnailRail [data-artifact-path="outputs/secondary.png"]');
      await secondary.click();
      await expect(secondary).toHaveAttribute("aria-pressed", "true");
      await expect(preview).toHaveAttribute("alt", "Secondary depth preview: outputs/secondary.png");
      for (const node of thumbnailNodes) expect(await node.evaluate((image) => image.isConnected)).toBe(true);
    });
  }

  test("Review updates changed artifact metadata and removes stale thumbnails after detail hydration", async ({ page }) => {
    const artifact = (path, label) => ({
      path, relative_path: path, artifact_type: "image", media_kind: "image",
      previewable: true, browser_previewable: true, content_type: "image/png",
      preview_url: `/v1/jobs/job-changing-artifacts/artifacts/${encodeURIComponent(path)}`,
      display_hint: { role: "primary", label, priority: 1 },
    });
    const job = {
      id: "job-changing-artifacts", pipeline: "lux-depth-v3", state: "succeeded", progress: 100,
      artifacts: { items: [artifact("outputs/first.png", "Initial preview"), artifact("outputs/old.png", "Old preview")] },
      created_at: "2026-08-09T20:00:00Z", finished_at: "2026-08-09T20:00:05Z", logs_tail: [],
    };
    await installHydratedPortalRoutes(page, { jobs: [job] });
    let releaseDetail;
    const detailGate = new Promise((resolve) => { releaseDetail = resolve; });
    await page.route("**/v1/jobs/job-changing-artifacts", async (route) => {
      await detailGate;
      await fulfillJson(route, { success: true, data: job });
    });
    await gotoHydratedPortal(page, "/portal?view=review");
    const rail = page.locator("#artifactThumbnailRail");
    await expect(rail.locator("button")).toHaveCount(2);
    const original = await rail.locator("img").first().elementHandle();
    job.artifacts.items = [artifact("outputs/first.png", "Updated preview")];
    releaseDetail();
    await expect(rail.locator("button")).toHaveCount(1);
    await expect(rail).toContainText("Updated preview");
    expect(await original.evaluate((image) => image.isConnected)).toBe(false);
    await expect(page.locator("#artifactPreviewSoloImage")).toHaveAttribute("alt", "Updated preview preview: outputs/first.png");
  });

  test("Build and profile management execute with valid semantics and protected names", async ({ page }) => {
    const runtime = await installHydratedPortalRoutes(page);
    const primaryActor = { ...runtime.actor };
    const primaryStoreKey = managedProfileStorageKey(primaryActor);
    await gotoHydratedPortal(page, "/portal?view=build");
    await expect(page.locator("#buildStepTitle")).toBeVisible();
    await expectNoWcagViolations(page, "Portal Build surface");

    const manageButton = page.locator("#saveProfileBtn");
    await expect(manageButton).toHaveAccessibleName(/^Save Profile\. Manage saved profiles\./);
    await manageButton.click();
    const dialog = page.locator("#profileManagerDialog");
    const nameInput = page.locator("#profileManagerName");
    const saveButton = page.locator('[data-profile-action="save"]');
    const renameButton = page.locator('[data-profile-action="rename"]');
    const deleteButton = page.locator('[data-profile-action="delete"]');
    const readProfileStore = (key = primaryStoreKey) => page.evaluate(
      (profileKey) => JSON.parse(localStorage.getItem(profileKey) || "{}"),
      key,
    );
    await expect(dialog).toBeVisible();

    await page.locator('[data-profile-action="close"]').focus();
    await page.keyboard.type("?");
    await expect(page.locator("#shortcutsModal")).toBeHidden();
    await expect(dialog).toBeVisible();

    await nameInput.fill("__proto__");
    await expect(nameInput).toHaveAttribute("aria-invalid", "true");
    await expect(page.locator("#profileManagerMessage")).toContainText("reserved object key");
    await expect(saveButton).toBeDisabled();

    await nameInput.fill("toString");
    await saveButton.click();
    await expect(page.locator("#profileSelect")).toHaveValue("toString");
    await expect(dialog.locator(":focus")).toHaveCount(1);
    await deleteButton.click();
    await deleteButton.click();
    await expect(page.locator("#profileSelect")).toHaveValue("");
    await expect(dialog.locator(":focus")).toHaveCount(1);

    await nameInput.fill("Morning Run");
    await saveButton.click();
    await expect(page.locator("#profileManagerMessage")).toContainText("Morning Run” saved");
    await expect(page.locator("#profileSelect")).toHaveValue("Morning Run");
    await expect
      .poll(async () => Object.keys(await readProfileStore()))
      .toEqual(["Morning Run"]);
    await expect.poll(() => page.evaluate((key) => localStorage.getItem(key) !== null, primaryStoreKey)).toBe(true);

    await page.locator('[data-profile-action="close"]').click();
    await page.locator("#qualityTier").selectOption("standard");
    await expect(manageButton).toHaveText("Save Changes");
    await expect(manageButton).toHaveAccessibleName(/^Save Changes\. Manage saved profile Morning Run\./);
    await expect(manageButton).toHaveAttribute("data-profile-state", "dirty");
    await manageButton.click();
    await expect(nameInput).toHaveValue("Morning Run");
    await expect(saveButton).toHaveText("Overwrite Profile");
    await saveButton.click();
    await expect(saveButton).toHaveText("Confirm Overwrite");
    await saveButton.click();
    await expect(page.locator("#profileManagerMessage")).toContainText("Morning Run” saved");
    await expect(manageButton).toHaveText("Saved");
    await page.locator('[data-profile-action="close"]').click();
    await expect(manageButton).toHaveAccessibleName(/^Saved\. Manage saved profile Morning Run\./);

    await manageButton.click();
    await nameInput.fill("Alternate Run");
    await expect(saveButton).toHaveText("Save New Profile");
    await saveButton.click();
    await expect(page.locator("#profileSelect")).toHaveValue("Alternate Run");
    await page.locator('[data-profile-action="close"]').click();

    await page.locator("#qualityTier").selectOption("premium");
    await expect(manageButton).toHaveAttribute("data-profile-state", "dirty");
    await manageButton.click();
    await nameInput.fill("Morning Run");
    await saveButton.click();
    await expect(saveButton).toHaveText("Confirm Overwrite");
    await deleteButton.click();
    await expect(deleteButton).toHaveText("Confirm Delete");
    await expect(saveButton).toHaveText("Overwrite Profile");
    await page.locator('[data-profile-action="close"]').click();
    await page.locator("#profileSelect").selectOption("");
    await expect(dialog).toBeVisible();
    await expect(page.locator("#profileSelect")).toHaveValue("Alternate Run");
    await expect(page.locator("#profileManagerMessage")).toContainText("before clearing the selection");
    await page.locator('[data-profile-action="close"]').click();
    await expect(manageButton).toHaveAttribute("data-profile-state", "dirty");
    await page.locator("#profileSelect").selectOption("Morning Run");
    const pendingLoadButton = page.locator('[data-profile-action="load-pending"]');
    await expect(dialog).toBeVisible();
    await expect(page.locator("#profileSelect")).toHaveValue("Alternate Run");
    await expect(pendingLoadButton).toContainText("Morning Run");
    await page.locator('[data-profile-action="close"]').click();
    await expect(page.locator("#profileSelect")).toHaveValue("Alternate Run");
    await expect(page.locator("#qualityTier")).toHaveValue("premium");

    await page.locator("#profileSelect").selectOption("Morning Run");
    await pendingLoadButton.click();
    await expect(dialog).toBeHidden();
    await expect(page.locator("#profileSelect")).toHaveValue("Morning Run");
    await expect(page.locator("#qualityTier")).toHaveValue("standard");
    await manageButton.click();
    await nameInput.fill("Afternoon Run");
    await renameButton.click();
    await expect(page.locator("#profileSelect")).toHaveValue("Afternoon Run");
    await expect(page.locator("#profileManagerMessage")).toContainText("renamed to “Afternoon Run”");

    await deleteButton.click();
    await expect(deleteButton).toHaveText("Confirm Delete");
    await deleteButton.click();
    await expect(page.locator("#profileSelect")).toHaveValue("");
    await expect(page.locator("#profileManagerMessage")).toContainText("deleted");
    await expect
      .poll(async () => Object.keys(await readProfileStore()))
      .toEqual(["Alternate Run"]);
    await expect(dialog.locator(":focus")).toHaveCount(1);
    // Earlier notifications can be fading over the dialog while axe samples
    // contrast. Audit the settled modal after those notifications expire.
    await expect(page.locator('#toastContainer > *')).toHaveCount(0, { timeout: 6000 });
    await expectNoWcagViolations(page, "Portal profile manager");

    const secondaryActor = {
      username: "other-admin",
      accessEmail: primaryActor.accessEmail,
      role: "admin",
    };
    const secondaryStoreKey = managedProfileStorageKey(secondaryActor);
    runtime.actor = secondaryActor;
    await page.goto("/portal?view=build");
    await expect(page.locator("body")).toHaveAttribute("data-bootstrap-status", "ready");
    await expect(page.locator("#profileSelect option")).toHaveCount(1);
    await expect(page.locator("#profileSelect")).toHaveValue("");

    await manageButton.click();
    await nameInput.fill("Other Admin Run");
    await saveButton.click();
    await page.locator('[data-profile-action="close"]').click();
    await expect
      .poll(async () => Object.keys(await readProfileStore(secondaryStoreKey)))
      .toEqual(["Other Admin Run"]);

    runtime.actor = primaryActor;
    await page.goto("/portal?view=build");
    await expect(page.locator("body")).toHaveAttribute("data-bootstrap-status", "ready");
    await expect(page.locator('#profileSelect option[value="Alternate Run"]')).toHaveCount(1);
    await expect(page.locator('#profileSelect option[value="Other Admin Run"]')).toHaveCount(0);
    const expectedScopedKeys = [primaryStoreKey, secondaryStoreKey].sort();
    const emailOnlyKey = legacyEmailProfileStorageKey(primaryActor);
    await expect
      .poll(() => page.evaluate(({ primaryKey, secondaryKey, legacyKey, profilePrefix }) => ({
        primary: Object.keys(JSON.parse(localStorage.getItem(primaryKey) || "{}")),
        secondary: Object.keys(JSON.parse(localStorage.getItem(secondaryKey) || "{}")),
        legacy: localStorage.getItem(legacyKey),
        scopedKeys: Array.from({ length: localStorage.length }, (_, index) => localStorage.key(index) || "")
          .filter((key) => key.startsWith(`${profilePrefix}:`))
          .sort(),
      }), {
        primaryKey: primaryStoreKey,
        secondaryKey: secondaryStoreKey,
        legacyKey: emailOnlyKey,
        profilePrefix: PROFILE_STORAGE_KEY,
      }))
      .toEqual({
        primary: ["Alternate Run"],
        secondary: ["Other Admin Run"],
        legacy: null,
        scopedKeys: expectedScopedKeys,
      });
  });

  test("restored unprofiled drafts survive delayed profile loading and require discard confirmation", async ({ page }) => {
    await installHydratedPortalRoutes(page, { profileAssetDelayMs: 700 });
    await gotoHydratedPortal(page, "/portal?view=build");

    const manageButton = page.locator("#saveProfileBtn");
    const profileSelect = page.locator("#profileSelect");
    await manageButton.click();
    await page.locator("#profileManagerName").fill("Baseline Run");
    await page.locator('[data-profile-action="save"]').click();
    await page.locator('[data-profile-action="close"]').click();

    await page.locator("#qualityTier").selectOption("standard");
    await expect(manageButton).toHaveText("Save Changes");
    await expect
      .poll(() =>
        page.evaluate(() => {
          const raw = sessionStorage.getItem("tp_portal_transient_draft") || "";
          return raw.includes("standard");
        }),
      )
      .toBe(true);

    await page.reload();
    await expect(page.locator("body")).toHaveAttribute("data-bootstrap-status", "ready");
    await expect(page.locator("#qualityTier")).toHaveValue("standard");
    await expect(profileSelect.locator('option[value="Baseline Run"]')).toHaveCount(1);
    await expect(manageButton).toHaveText("Save Profile");
    await expect(manageButton).toHaveAttribute("data-profile-state", "unsaved");

    await profileSelect.selectOption("Baseline Run");
    const dialog = page.locator("#profileManagerDialog");
    await expect(dialog).toBeVisible();
    await expect(profileSelect).toHaveValue("");
    await expect(page.locator("#qualityTier")).toHaveValue("standard");
    await expect(page.locator('[data-profile-action="load-pending"]')).toContainText("Baseline Run");
    await expect(page.locator("#profileManagerMessage")).toContainText("Current draft has unsaved changes");

    await page.locator('[data-profile-action="close"]').click();
    await expect(dialog).toBeHidden();
    await expect(profileSelect).toHaveValue("");
    await expect(page.locator("#qualityTier")).toHaveValue("standard");

    await profileSelect.selectOption("Baseline Run");
    await expect(dialog).toBeVisible();
    await page.evaluate(() => {
      for (let index = localStorage.length - 1; index >= 0; index -= 1) {
        const key = localStorage.key(index) || "";
        if (key.startsWith("tp_orchestrator_profiles_final:")) localStorage.removeItem(key);
      }
    });
    await page.locator('[data-profile-action="load-pending"]').click();
    await expect(dialog).toBeVisible();
    await expect(page.locator("#profileManagerMessage")).toContainText("no longer available");
    await expect(profileSelect.locator('option[value="Baseline Run"]')).toHaveCount(0);
    await expect(profileSelect).toHaveValue("");
    await expect(page.locator("#qualityTier")).toHaveValue("standard");
    await expect(manageButton).toHaveText("Save Profile");
  });

  test("pre-v2 managed drafts remain preserved until explicit claim or discard", async ({ page }) => {
    const runtime = await installHydratedPortalRoutes(page);
    await gotoHydratedPortal(page, "/portal?view=build");

    const qualityTier = page.locator("#qualityTier");
    const defaultTier = await qualityTier.inputValue();
    const tierValues = await qualityTier.locator("option").evaluateAll((options) =>
      options.map((option) => option.value).filter(Boolean),
    );
    const editedTier = tierValues.find((value) => value !== defaultTier);
    expect(editedTier).toBeTruthy();
    await qualityTier.selectOption(editedTier);
    await expect
      .poll(() => page.evaluate(() => sessionStorage.getItem("tp_portal_transient_draft")))
      .toContain(editedTier);

    const legacyDraft = await page.evaluate((legacyOwnerKey) => {
      const snapshot = JSON.parse(sessionStorage.getItem("tp_portal_transient_draft") || "null");
      if (!snapshot) throw new Error("Expected a persisted transient draft");
      return { ...snapshot, ownerKey: legacyOwnerKey };
    }, `managed:${runtime.actor.accessEmail.toLowerCase()}`);
    const legacyRaw = JSON.stringify(legacyDraft);
    const expectedOwnerKey = managedDraftOwnerKey(runtime.actor);
    const recoveryPage = await page.context().newPage();
    const discardPage = await page.context().newPage();
    const unrelatedPage = await page.context().newPage();

    try {
      const recoveryRuntime = await installHydratedPortalRoutes(recoveryPage, {
        initialTransientDraft: legacyDraft,
        bootstrapFailureCount: 1,
        bootstrapRecoveryDelayMs: 250,
        presetDelayMs: 250,
      });
      const recoveryResponse = await recoveryPage.goto("/portal?view=build");
      expect(recoveryResponse?.status()).toBe(200);
      await expect(recoveryPage.locator("body")).toHaveAttribute("data-bootstrap-status", "degraded");
      await expect
        .poll(() => recoveryPage.evaluate(() => sessionStorage.getItem("tp_portal_transient_draft")))
        .toBe(legacyRaw);
      await recoveryPage.locator("#shortcutsBtn").click();
      await expect(recoveryPage.locator("#shortcutsModal")).toBeVisible();
      await expect(recoveryPage.locator("body")).toHaveAttribute("data-bootstrap-status", "ready");
      const recoveryModal = recoveryPage.locator("#legacyDraftRecoveryModal");
      await expect(recoveryModal).toBeVisible();
      await expect(recoveryPage.locator("#shortcutsModal")).toBeHidden();
      await expect(recoveryPage.locator("#claimLegacyDraftBtn")).toBeFocused();
      await expect(recoveryPage.locator("#qualityTier")).toHaveValue(defaultTier);
      await expect
        .poll(() => recoveryPage.evaluate(() => sessionStorage.getItem("tp_portal_transient_draft")))
        .toBe(legacyRaw);
      await expect
        .poll(() =>
          recoveryPage.evaluate(() => {
            const topbar = document.querySelector('[data-ui="portal-topbar"]');
            const main = document.getElementById("main-content");
            return [topbar, main].map((element) => ({
              inert: element.inert,
              ariaHidden: element.getAttribute("aria-hidden"),
            }));
          }),
        )
        .toEqual([
          { inert: true, ariaHidden: "true" },
          { inert: true, ariaHidden: "true" },
        ]);
      expect(recoveryRuntime.presetRequests).toBe(0);

      await recoveryPage.keyboard.press("Tab");
      await expect(recoveryPage.locator("#discardLegacyDraftBtn")).toBeFocused();
      await recoveryPage.keyboard.press("Shift+Tab");
      await expect(recoveryPage.locator("#claimLegacyDraftBtn")).toBeFocused();
      await recoveryPage.keyboard.press("Escape");
      await recoveryModal.click({ position: { x: 5, y: 5 } });
      await recoveryPage.evaluate(() => window.dispatchEvent(new Event("pagehide")));
      await expect(recoveryModal).toBeVisible();
      await expect
        .poll(() => recoveryPage.evaluate(() => sessionStorage.getItem("tp_portal_transient_draft")))
        .toBe(legacyRaw);
      await expectNoWcagViolations(recoveryPage, "Portal legacy draft recovery");

      await recoveryPage.evaluate(() => {
        const nativeSetItem = Storage.prototype.setItem;
        let failNextDraftWrite = true;
        Object.defineProperty(Storage.prototype, "setItem", {
          configurable: true,
          value(key, value) {
            if (failNextDraftWrite && key === "tp_portal_transient_draft") {
              failNextDraftWrite = false;
              throw new DOMException("Injected quota failure", "QuotaExceededError");
            }
            return nativeSetItem.call(this, key, value);
          },
        });
      });
      await recoveryPage.locator("#claimLegacyDraftBtn").click();
      await expect(recoveryPage.locator("#legacyDraftRecoveryStatus")).toContainText("Draft kept");
      await expect(recoveryModal).toBeVisible();
      await expect
        .poll(() => recoveryPage.evaluate(() => sessionStorage.getItem("tp_portal_transient_draft")))
        .toBe(legacyRaw);

      await recoveryPage.locator("#claimLegacyDraftBtn").click();
      await expect(recoveryModal).toBeHidden();
      await expect(recoveryPage.locator("#qualityTier")).toHaveValue(editedTier);
      await expect
        .poll(() =>
          recoveryPage.evaluate(() => JSON.parse(sessionStorage.getItem("tp_portal_transient_draft") || "{}").ownerKey),
        )
        .toBe(expectedOwnerKey);
      await expect.poll(() => recoveryRuntime.presetRequests).toBeGreaterThan(0);

      await installHydratedPortalRoutes(discardPage, { initialTransientDraft: legacyDraft });
      await gotoHydratedPortal(discardPage, "/portal?view=build");
      await expect(discardPage.locator("#legacyDraftRecoveryModal")).toBeVisible();
      await discardPage.locator("#discardLegacyDraftBtn").click();
      await expect(discardPage.locator("#legacyDraftRecoveryModal")).toBeHidden();
      await expect(discardPage.locator("#qualityTier")).toHaveValue(defaultTier);
      await expect
        .poll(() =>
          discardPage.evaluate(() => JSON.parse(sessionStorage.getItem("tp_portal_transient_draft") || "{}").ownerKey),
        )
        .toBe(expectedOwnerKey);

      const unrelatedActor = {
        ...runtime.actor,
        accessEmail: "unrelated-operator@example.com",
      };
      await installHydratedPortalRoutes(unrelatedPage, {
        actor: unrelatedActor,
        initialTransientDraft: legacyDraft,
      });
      await gotoHydratedPortal(unrelatedPage, "/portal?view=build");
      await expect(unrelatedPage.locator("#legacyDraftRecoveryModal")).toBeHidden();
      await expect(unrelatedPage.locator("#qualityTier")).toHaveValue(defaultTier);
      await expect
        .poll(() =>
          unrelatedPage.evaluate(() => JSON.parse(sessionStorage.getItem("tp_portal_transient_draft") || "{}").ownerKey),
        )
        .toBe(managedDraftOwnerKey(unrelatedActor));
    } finally {
      await recoveryPage.close();
      await discardPage.close();
      await unrelatedPage.close();
    }
  });

  test("managed actors claim legacy browser profiles explicitly", async ({ page }) => {
    const runtime = await installHydratedPortalRoutes(page);
    const scopedKey = managedProfileStorageKey(runtime.actor);
    await gotoHydratedPortal(page, "/portal?view=build");

    const manageButton = page.locator("#saveProfileBtn");
    const profileSelect = page.locator("#profileSelect");
    await manageButton.click();
    await page.locator("#profileManagerName").fill("Legacy Run");
    await page.locator('[data-profile-action="save"]').click();
    await page.locator('[data-profile-action="close"]').click();

    await page.evaluate(({ legacyKey, actorKey }) => {
      localStorage.setItem(legacyKey, localStorage.getItem(actorKey) || "{}");
      localStorage.removeItem(actorKey);
    }, { legacyKey: PROFILE_STORAGE_KEY, actorKey: scopedKey });

    await page.reload();
    await expect(page.locator("body")).toHaveAttribute("data-bootstrap-status", "ready");
    await expect(profileSelect.locator("option")).toHaveCount(1);
    await manageButton.click();
    const importButton = page.locator('[data-profile-action="import-legacy"]');
    await expect(importButton).toBeVisible();
    await expect(importButton).toHaveText("Import 1 Legacy Profile");

    await importButton.click();
    await expect(page.locator("#profileManagerMessage")).toContainText("shared by multiple portal accounts");
    await expect(importButton).toHaveText("Confirm Claim & Import");
    await expect
      .poll(() => page.evaluate(() => localStorage.getItem("tp_orchestrator_profiles_final") !== null))
      .toBe(true);

    await importButton.click();
    await expect(page.locator("#profileManagerMessage")).toContainText("1 legacy profile imported");
    await expect(importButton).toBeHidden();
    await expect(profileSelect.locator('option[value="Legacy Run"]')).toHaveCount(1);
    await expect
      .poll(() =>
        page.evaluate(({ legacyKey, actorKey }) => ({
          legacy: localStorage.getItem(legacyKey),
          scoped: localStorage.getItem(actorKey) === null ? "" : actorKey,
        }), { legacyKey: PROFILE_STORAGE_KEY, actorKey: scopedKey }),
      )
      .toEqual({ legacy: null, scoped: scopedKey });
  });

  test("managed actors explicitly claim prior email-only profile stores", async ({ page }) => {
    const runtime = await installHydratedPortalRoutes(page);
    const scopedKey = managedProfileStorageKey(runtime.actor);
    const emailOnlyKey = legacyEmailProfileStorageKey(runtime.actor);
    await gotoHydratedPortal(page, "/portal?view=build");

    const manageButton = page.locator("#saveProfileBtn");
    const profileSelect = page.locator("#profileSelect");
    await manageButton.click();
    await page.locator("#profileManagerName").fill("Collision");
    await page.locator('[data-profile-action="save"]').click();
    await page.locator('[data-profile-action="close"]').click();

    const originalCurrentStore = await page.evaluate(({ actorKey, oldEmailKey, browserWideKey }) => {
      const currentRaw = localStorage.getItem(actorKey) || "{}";
      const currentProfiles = JSON.parse(currentRaw);
      const base = currentProfiles.Collision;
      localStorage.setItem(browserWideKey, "{");
      localStorage.setItem(oldEmailKey, JSON.stringify({
        Collision: { ...base, pipeline: "legacy-collision-pipeline" },
        "Legacy Only": { ...base, pipeline: "legacy-only-pipeline" },
      }));
      return currentRaw;
    }, { actorKey: scopedKey, oldEmailKey: emailOnlyKey, browserWideKey: PROFILE_STORAGE_KEY });

    await page.reload();
    await expect(page.locator("body")).toHaveAttribute("data-bootstrap-status", "ready");
    await expect(profileSelect.locator('option[value="Collision"]')).toHaveCount(1);
    await expect(profileSelect.locator('option[value="Legacy Only"]')).toHaveCount(0);
    await manageButton.click();
    const importButton = page.locator('[data-profile-action="import-legacy"]');
    await expect(importButton).toBeVisible();
    await expect(importButton).toHaveText("Import 2 Legacy Profiles");

    const legacyStoresBeforeClaim = await page.evaluate(({ browserWideKey, oldEmailKey }) => ({
      browserWide: localStorage.getItem(browserWideKey),
      emailOnly: localStorage.getItem(oldEmailKey),
    }), { browserWideKey: PROFILE_STORAGE_KEY, oldEmailKey: emailOnlyKey });
    await importButton.click();
    await expect(page.locator("#profileManagerMessage")).toContainText("shared by multiple portal accounts");
    await expect(importButton).toHaveText("Confirm Claim & Import");
    await expect.poll(() => page.evaluate(
      ({ actorKey, browserWideKey, oldEmailKey }) => ({
        current: localStorage.getItem(actorKey),
        browserWide: localStorage.getItem(browserWideKey),
        emailOnly: localStorage.getItem(oldEmailKey),
      }),
      { actorKey: scopedKey, browserWideKey: PROFILE_STORAGE_KEY, oldEmailKey: emailOnlyKey },
    )).toEqual({ current: originalCurrentStore, ...legacyStoresBeforeClaim });

    await page.evaluate((actorKey) => {
      const originalSetItem = Storage.prototype.setItem;
      Storage.prototype.setItem = function setItemWithOneShotFailure(key, value) {
        if (this === localStorage && key === actorKey) {
          Storage.prototype.setItem = originalSetItem;
          throw new DOMException("Simulated profile storage failure", "QuotaExceededError");
        }
        return originalSetItem.call(this, key, value);
      };
    }, scopedKey);
    await importButton.click();
    await expect(page.locator("#toastContainer")).toContainText("Saved profiles could not be updated");
    await expect.poll(() => page.evaluate(
      ({ browserWideKey, oldEmailKey }) => ({
        browserWide: localStorage.getItem(browserWideKey),
        emailOnly: localStorage.getItem(oldEmailKey),
      }),
      { browserWideKey: PROFILE_STORAGE_KEY, oldEmailKey: emailOnlyKey },
    )).toEqual(legacyStoresBeforeClaim);

    await page.evaluate((browserWideKey) => {
      const originalRemoveItem = Storage.prototype.removeItem;
      Storage.prototype.removeItem = function removeItemWithOneShotFailure(key) {
        if (this === localStorage && key === browserWideKey) {
          Storage.prototype.removeItem = originalRemoveItem;
          throw new DOMException("Simulated legacy cleanup failure", "InvalidStateError");
        }
        return originalRemoveItem.call(this, key);
      };
    }, PROFILE_STORAGE_KEY);
    await importButton.click();
    await expect(page.locator("#profileManagerMessage")).toContainText("1 legacy profile imported");
    await expect(page.locator("#toastContainer")).toContainText("shared browser copy could not be removed");
    await expect(importButton).toBeHidden();
    await expect(profileSelect.locator('option[value="Legacy Only"]')).toHaveCount(1);
    await expect.poll(() => page.evaluate(
      ({ actorKey, browserWideKey, oldEmailKey }) => {
        const profiles = JSON.parse(localStorage.getItem(actorKey) || "{}");
        return {
          browserWide: localStorage.getItem(browserWideKey),
          emailOnly: localStorage.getItem(oldEmailKey),
          names: Object.keys(profiles),
          collisionPipeline: profiles.Collision?.pipeline,
          importedPipeline: profiles["Legacy Only"]?.pipeline,
        };
      },
      { actorKey: scopedKey, browserWideKey: PROFILE_STORAGE_KEY, oldEmailKey: emailOnlyKey },
    )).toEqual({
      browserWide: "{",
      emailOnly: null,
      names: ["Collision", "Legacy Only"],
      collisionPipeline: "lux-depth-v3",
      importedPipeline: "legacy-only-pipeline",
    });
  });

  test("drafts remain protected when another tab removes the active profile", async ({ page }) => {
    await installHydratedPortalRoutes(page);
    await gotoHydratedPortal(page, "/portal?view=build");

    const manageButton = page.locator("#saveProfileBtn");
    const profileSelect = page.locator("#profileSelect");
    const qualityTier = page.locator("#qualityTier");
    const initialTier = await qualityTier.inputValue();
    const editedTier = initialTier === "standard" ? "premium" : "standard";
    await manageButton.click();
    const nameInput = page.locator("#profileManagerName");
    const saveButton = page.locator('[data-profile-action="save"]');
    await nameInput.fill("Primary Run");
    await saveButton.click();
    await nameInput.fill("Removed Elsewhere");
    await saveButton.click();
    await page.locator('[data-profile-action="close"]').click();

    await qualityTier.selectOption(editedTier);
    await expect(manageButton).toHaveText("Save Changes");
    await page.evaluate(() => {
      const scopedKey = Array.from({ length: localStorage.length }, (_, index) => localStorage.key(index) || "")
        .find((key) => key.startsWith("tp_orchestrator_profiles_final:"));
      if (!scopedKey) throw new Error("Expected an actor-scoped profile store");
      const profiles = JSON.parse(localStorage.getItem(scopedKey) || "{}");
      delete profiles["Removed Elsewhere"];
      localStorage.setItem(scopedKey, JSON.stringify(profiles));
    });

    await profileSelect.selectOption("Primary Run");
    const dialog = page.locator("#profileManagerDialog");
    const pendingLoadButton = page.locator('[data-profile-action="load-pending"]');
    await expect(dialog).toBeVisible();
    await expect(profileSelect).toHaveValue("Removed Elsewhere");
    await expect(qualityTier).toHaveValue(editedTier);
    await expect(pendingLoadButton).toContainText("Primary Run");

    await page.locator('[data-profile-action="close"]').click();
    await expect(qualityTier).toHaveValue(editedTier);
    await profileSelect.selectOption("Primary Run");
    await pendingLoadButton.click();
    await expect(dialog).toBeHidden();
    await expect(profileSelect).toHaveValue("Primary Run");
    await expect(qualityTier).toHaveValue(initialTier);
  });

  test("preview field errors expose relationships and reveal the first invalid control", async ({ page }) => {
    await installHydratedPortalRoutes(page, {
      preview: {
        field_errors: [
          {
            field: "input_dir",
            code: "input_directory_unavailable",
            message: "Choose an input directory that the managed worker can read.",
          },
        ],
      },
    });
    await gotoHydratedPortal(page, "/portal?view=build");

    const input = page.locator("#inputDir");
    await expect(input).toHaveAttribute("aria-invalid", "true");
    await expect(input).toHaveAttribute("aria-errormessage", "inputDirStatus");
    await expect(input).toHaveAttribute("aria-describedby", /\binputDirStatus\b/);
    await expect(page.locator("#inputDirStatus")).toContainText("managed worker can read");

    await page.locator("#buildStepTab4").click();
    await expect(input).toBeHidden();
    await page.evaluate(() => {
      const dispatchButton = document.getElementById("runJobBtn");
      dispatchButton.disabled = false;
      dispatchButton.click();
    });

    await expect(page.locator("#buildStepTab2")).toHaveAttribute("aria-pressed", "true");
    await expect(page.locator("#buildStepTab2")).toHaveAttribute("aria-current", "step");
    await expect(input).toBeVisible();
    await expect(input).toBeFocused();
  });

  test("modal isolation covers the topbar and main content and restores both focus and state", async ({ page }) => {
    await installHydratedPortalRoutes(page);
    await gotoHydratedPortal(page);

    const trigger = page.locator("#shortcutsBtn");
    const modal = page.locator("#shortcutsModal");
    await trigger.click();
    await expect(modal).toBeVisible();
    await expect(modal).toHaveAttribute("aria-hidden", "false");
    await expect(page.locator("#closeShortcutsBtn")).toBeFocused();
    await expect
      .poll(() =>
        page.evaluate(() => {
          const topbar = document.querySelector('[data-ui="portal-topbar"]');
          const main = document.getElementById("main-content");
          return [topbar, main].map((element) => ({
            inert: element.inert,
            ariaHidden: element.getAttribute("aria-hidden"),
          }));
        }),
      )
      .toEqual([
        { inert: true, ariaHidden: "true" },
        { inert: true, ariaHidden: "true" },
      ]);

    await page.keyboard.press("Escape");
    await expect(modal).toBeHidden();
    await expect(trigger).toBeFocused();
    await expect
      .poll(() =>
        page.evaluate(() => {
          const topbar = document.querySelector('[data-ui="portal-topbar"]');
          const main = document.getElementById("main-content");
          return [topbar, main].map((element) => ({
            inert: element.inert,
            ariaHidden: element.getAttribute("aria-hidden"),
          }));
        }),
      )
      .toEqual([
        { inert: false, ariaHidden: null },
        { inert: false, ariaHidden: null },
      ]);
  });
});


for (const width of [390, 1280]) {
  test(`@portal-browser photography journey uploads, configures, processes, reviews, and downloads at ${width}px`, async ({ page }) => {
    await page.setViewportSize({ width, height: 900 });
    await page.emulateMedia({ reducedMotion: "reduce" });
    const jobs = [];
    const runtime = await installHydratedPortalRoutes(page, { jobs, stagedUploads: true });
    const jobId = "job-dispatched";
    const previewUrl = `/v1/jobs/${jobId}/artifacts/photography/preview.png`;
    const downloadUrl = `/v1/jobs/${jobId}/artifacts/photography/delivery.tif`;
    const downloadBytes = await readFile(path.resolve(SPEC_DIR, "../../../../tests/fixtures/pipelines/750_picacho_lane/input/750Picacho_Pool_UltraQuality.tif"));
    const artifact = {
      name: "delivery.tif", path: "photography/delivery.tif", relative_path: "photography/delivery.tif",
      artifact_type: "image", media_kind: "image", previewable: true, browser_previewable: false,
      content_type: "image/tiff", mime_type: "image/tiff", size_bytes: downloadBytes.length,
      url: downloadUrl, download_url: downloadUrl, preview_url: previewUrl, preview_mime_type: "image/png",
      display_hint: { priority: 1200, label: "Photographic delivery", role: "primary_preview" },
    };
    let finishProcessing;
    const processingGate = new Promise((resolve) => { finishProcessing = resolve; });
    await page.route(`**/v1/jobs/${jobId}/events`, async (route) => {
      await processingGate;
      await route.fulfill({
        status: 200,
        contentType: "text/event-stream; charset=utf-8",
        headers: { "Cache-Control": "no-store", "Access-Control-Allow-Origin": "*" },
        body: [
          `event: state\ndata: ${JSON.stringify({ state: "running" })}\n\n`,
          `event: log\ndata: ${JSON.stringify({ line: "[INFO] Photographic outputs published." })}\n\n`,
          `event: done\ndata: ${JSON.stringify({ state: "succeeded", exit_code: 0, artifacts: { items: [artifact] } })}\n\n`,
        ].join(""),
      });
    });
    await page.route(`**${downloadUrl}`, (route) => route.continue());

    await gotoHydratedPortal(page, "/portal?view=build");
    await page.locator("#pipelineSelect").selectOption("lux-depth");
    await page.locator("#buildStepTab2").click();
    const dropzone = page.locator("#stagedUploadDropzone");
    await expect(dropzone).toHaveAccessibleName((await dropzone.innerText()).trim());
    const chooserPromise = page.waitForEvent("filechooser");
    await page.locator('[data-ui="staged-upload-pick-files"]').click();
    await (await chooserPromise).setFiles({
      name: "photograph.png", mimeType: "image/png",
      buffer: Buffer.from("iVBORw0KGgoAAAANSUhEUgAAAAEAAAABCAQAAAC1HAwCAAAAC0lEQVR42mNk+A8AAQUBAScY42YAAAAASUVORK5CYII=", "base64"),
    });
    await expect(page.locator("#stagedUploadSummary")).toContainText("Staged 1 file");
    await expect(page.locator("#inputDir")).toHaveValue("/tenant/uploads/batch-photography/input");
    await page.locator("#outputDir").fill("/tenant/output/photography-journey");
    await page.locator("#buildStepTab3").click();
    await page.locator("#v6InputColor").selectOption("srgb");
    await page.locator("#v6ExposureStops").fill("0.25");
    await page.locator("#v6ExposureStops").blur();
    await page.locator("#buildStepTab4").click();
    await expect(page.locator("#runJobBtn")).toBeEnabled();
    await expectNoHorizontalOverflow(page, `dispatch at ${width}px`);
    await page.locator("#runJobBtn").click();
    await expect(page.locator("#runJobBtn")).toHaveText("Open Live Job");
    expect(runtime.stagedUploadRequests).toHaveLength(1);
    expect(runtime.jobSubmissions).toBe(1);
    const submitted = runtime.submittedPayloads[0];
    expect(submitted.pipeline).toBe("lux-depth");
    expect(submitted.args).toMatchObject({
      workflow: "process", input_dir: "/tenant/uploads/batch-photography/input",
      output_dir: "/tenant/output/photography-journey", input_color: "srgb", exposure_stops: 0.25,
    });
    expect(runtime.previewPayloads.filter((payload) => payload.pipeline === "lux-depth").at(-1)).toEqual(submitted);
    await page.locator("#runJobBtn").click();
    await expect(page.locator("body")).toHaveAttribute("data-console-view", "operate");
    await expect(page.locator("#selectedJobProgressBar")).toHaveAttribute("data-progress-state", "waiting");

    jobs.push({
      id: jobId, pipeline: "lux-depth", state: "succeeded", progress: 100,
      logs_tail: ["[INFO] Photographic outputs published."], artifacts: { items: [artifact] },
      created_at: "2026-08-09T20:00:00Z", finished_at: "2026-08-09T20:00:06Z",
    });
    finishProcessing();
    await expect(page.locator("#selectedJobProgressText")).toHaveText("100%");
    await page.locator('[data-view-link="review"]').click();
    await expect(page.locator("#artifactSelectionTitle")).toContainText("delivery.tif");
    await expect(page.locator("#artifactPreviewSoloImage")).toHaveAttribute("src", previewUrl);
    await expect.poll(() => page.locator("#artifactPreviewSoloImage").evaluate((image) => image.naturalWidth)).toBeGreaterThan(0);
    await expect(page.locator("#downloadArtifactBtn")).toHaveAttribute("data-url", downloadUrl);
    await expectNoHorizontalOverflow(page, `review at ${width}px`);
    const downloadPromise = page.waitForEvent("download");
    await page.locator("#downloadArtifactBtn").click();
    const download = await downloadPromise;
    expect(download.suggestedFilename()).toBe("delivery.tif");
    expect(new URL(download.url()).pathname).toBe(downloadUrl);
    expect(await readFile(await download.path())).toEqual(downloadBytes);
    await page.screenshot({ path: test.info().outputPath(`photography-journey-${width}.png`) });
  });
}

test("@portal-browser invalid upload receipts remain unresolved without losing draft paths or repeating POST", async ({ page }) => {
  const runtime = await installHydratedPortalRoutes(page, { stagedUploads: true });
  let malformedReceipt = true;
  await page.route("**/v1/uploads/staging", async (route) => {
    if (malformedReceipt) {
      malformedReceipt = false;
      await fulfillJson(route, { success: true, data: {} });
    } else {
      await route.fallback();
    }
  });
  const pageErrors = [];
  page.on("pageerror", (error) => pageErrors.push(error.message));
  await gotoHydratedPortal(page, "/portal?view=build");
  await page.locator("#pipelineSelect").selectOption("lux-depth-v5");
  await page.locator("#buildStepTab2").click();
  const originalInput = await page.locator("#inputDir").inputValue();
  const originalOutput = await page.locator("#outputDir").inputValue();
  const file = { name: "photo.png", mimeType: "image/png", buffer: Buffer.from("fixture") };
  await page.locator("#stagedUploadFilesInput").setInputFiles(file);
  await expect(page.locator("#stagedUploadError")).toContainText("outcome is unknown");
  await expect(page.locator('[data-ui="staged-upload-shell"]')).toHaveAttribute("data-outcome", "outcome_unknown");
  await expect(page.locator('[data-ui="staged-upload-pick-files"]')).toBeDisabled();
  await expect(page.locator("#inputDir")).toHaveValue(originalInput);
  await expect(page.locator("#outputDir")).toHaveValue(originalOutput);
  expect(runtime.outputDirectoryRequests).toEqual([]);

  await page.locator('[data-ui="upload-recovery-check"]').click();
  await expect(page.locator('[data-ui="upload-recovery-attempt"]')).toContainText("Receipt recovery is unavailable");
  expect(runtime.stagedUploadRequests).toHaveLength(0);
  expect(pageErrors).toEqual([]);
});

for (const selection of ["files", "folder"]) {
  test(`@portal-browser V5 staged uploads accept Choose ${selection} and refresh the draft`, async ({ page }, testInfo) => {
    const runtime = await installHydratedPortalRoutes(page, { stagedUploads: true, stagedUploadBatchId: "upload-v5-fixture" });
    await gotoHydratedPortal(page, "/portal?view=build");
    await page.locator("#pipelineSelect").selectOption("lux-depth-v5");
    await page.locator("#buildStepTab2").click();
    await expect(page.locator('[data-ui="staged-upload-shell"]')).toBeVisible();
    await expect(page.locator('[data-ui="staged-upload-shell"]')).toHaveAttribute("data-capability-status", "available");
    const imageBytes = Buffer.from(
      "iVBORw0KGgoAAAANSUhEUgAAAAEAAAABCAQAAAC1HAwCAAAAC0lEQVR42mNk+A8AAQUBAScY42YAAAAASUVORK5CYII=",
      "base64",
    );
    let selectedFiles = { name: "sample.png", mimeType: "image/png", buffer: imageBytes };
    const expectedPaths = selection === "folder"
      ? ["photography/nested/detail.png", "photography/sample.png"]
      : ["sample.png"];
    if (selection === "folder") {
      const directory = testInfo.outputPath("photography");
      await mkdir(path.join(directory, "nested"), { recursive: true });
      await writeFile(path.join(directory, "sample.png"), imageBytes);
      await writeFile(path.join(directory, "nested", "detail.png"), imageBytes);
      selectedFiles = directory;
    }
    const fileChooserPromise = page.waitForEvent("filechooser");
    await page.locator(`[data-ui="staged-upload-pick-${selection}"]`).click();
    const fileChooser = await fileChooserPromise;
    await fileChooser.setFiles(selectedFiles);
    await expect.poll(() => runtime.stagedUploadRequests.length).toBe(1);
    const upload = runtime.stagedUploadRequests[0];
    expect(upload.manifest.schema).toBe("tp.portal.upload_manifest.v1");
    expect(upload.manifest.files.map((file) => file.relative_path).sort()).toEqual(expectedPaths);
    expect(upload.files.map((file) => file.name))
      .toEqual(upload.manifest.files.map((file) => file.relative_path));
    expect(upload.manifest.files.map((file) => file.size_bytes)).toEqual(expectedPaths.map(() => imageBytes.length));
    expect(upload.headers["x-csrf-token"]).toBe("hydrated-ux-csrf");
    const stagedInput = "/tenant/uploads/upload-v5-fixture/input";
    await expect(page.locator("#inputDir")).toHaveValue(stagedInput);
    await expect.poll(() => runtime.outputDirectoryRequests).toMatchObject([
      { pipeline: "lux-depth-v5", input_dir: stagedInput, request_id: expect.any(String) },
    ]);
    const outputDirectory = allocatedOutputDirectory(runtime.outputDirectoryRequests[0]);
    await expect(page.locator("#outputDir")).toHaveValue(outputDirectory);
    await expect(page.locator("#stagedUploadSummary")).toContainText(`Staged ${expectedPaths.length} file`);
    await expect(page.locator("#stagedUploadError")).toBeEmpty();
    await expect.poll(() => runtime.previewPayloads.filter((payload) => payload.pipeline === "lux-depth-v5").at(-1)?.args)
      .toMatchObject({ input_dir: stagedInput, output_dir: outputDirectory });
    await expect(page.locator("#stagedUploadFilesInput")).toHaveValue("");
    await expect(page.locator("#stagedUploadFolderInput")).toHaveValue("");
    expect(runtime.jobSubmissions).toBe(0);
    await page.screenshot({ path: testInfo.outputPath(`lux-v5-staged-${selection}.png`), fullPage: true });
    await testInfo.attach(`LuxDepthV5 staged ${selection}`, {
      path: testInfo.outputPath(`lux-v5-staged-${selection}.png`), contentType: "image/png",
    });
  });
}

test("@portal-browser V5 staged uploads remain disabled outside the rollout cohort", async ({ page }) => {
  const runtime = await installHydratedPortalRoutes(page, { stagedUploads: false });
  await gotoHydratedPortal(page, "/portal?view=build");
  await page.locator("#pipelineSelect").selectOption("lux-depth-v5");
  await page.locator("#buildStepTab2").click();
  const shell = page.locator('[data-ui="staged-upload-shell"]');
  await expect(shell).toBeVisible();
  await expect(shell).toHaveAttribute("data-capability-status", "gated");
  await expect(page.locator("#stagedUploadStatus")).toContainText("gated for this portal cohort");
  for (const selector of ["#stagedUploadPickFilesBtn", "#stagedUploadPickFolderBtn", "#stagedUploadFilesInput", "#stagedUploadFolderInput"]) {
    await expect(page.locator(selector)).toBeDisabled();
  }
  await expect(page.locator("#stagedUploadDropzone")).toHaveAttribute("aria-disabled", "true");
  expect(runtime.stagedUploadRequests).toHaveLength(0);
  expect(runtime.jobSubmissions).toBe(0);
});

test("@portal-browser V5 photography uses isolated controls and preview-backed dispatch", async ({ page }, testInfo) => {
  const runtime = await installHydratedPortalRoutes(page, { keepEventStreamOpen: true, previewDelayMs: 100 });
  await gotoHydratedPortal(page, "/portal?view=build");
  await expect(page.locator("#pipelineSelect")).toHaveValue("lux-depth-v3");
  await page.locator("#pipelineSelect").selectOption("lux-depth-v5");
  await page.locator("#buildStepTab3").click();
  await expect(page.locator('[data-ui="lux-v5-controls"]')).toBeVisible();
  await expect(page.locator("#fieldsLuxDepth")).toBeHidden();
  await expect(page.locator("#fieldsArchiveGate")).toBeHidden();
  await expect(page.locator("#v5TargetSize")).toHaveValue("518");
  await expect(page.locator("#v5Precision")).toHaveValue("fp32");
  await page.locator("#v5InputColor").selectOption("srgb");
  await page.locator("#v5Strength").fill("0.35");
  await page.locator("#v5Strength").blur();
  await page.locator("#v5PreviewMaps").check();
  await expect.poll(() => runtime.previewPayloads.filter((payload) => payload.pipeline === "lux-depth-v5").at(-1)?.args.strength).toBe(0.35);
  await expectNoHorizontalOverflow(page);
  await expectNoWcagViolations(page, "V5 photography controls");
  await page.evaluate(() => window.scrollTo(0, 0));
  await page.screenshot({ path: testInfo.outputPath("lux-v5-controls.png"), fullPage: true });
  await testInfo.attach("LuxDepthV5 controls", { path: testInfo.outputPath("lux-v5-controls.png"), contentType: "image/png" });
  await page.locator("#buildStepTab4").click();
  await expect(page.locator("#runJobBtn")).toBeEnabled();
  await expect(page.locator("#cliPreview")).toContainText("Managed LuxDepthV5 dispatch");
  await expect(page.locator("#expectedOutputsList")).toContainText("Enhanced photography");
  await page.locator("#runJobBtn").click();
  await expect.poll(() => runtime.jobSubmissions).toBe(1);
  const submitted = runtime.submittedPayloads[0];
  expect(submitted.pipeline).toBe("lux-depth-v5");
  expect(submitted.args).toMatchObject({ target_size: 518, precision: "fp32", input_color: "srgb", strength: 0.35, preview_maps: true });
  for (const key of ["archive_command", "manifest_jsonl", "preset", "materials_v3", "enable_segmentation", "runtime_python", "cache_dir"]) {
    expect(submitted.args).not.toHaveProperty(key);
  }
});

test("@portal-browser V5 server opt-in gate blocks dispatch and switching back preserves V3", async ({ page }, testInfo) => {
  const runtime = await installHydratedPortalRoutes(page, { photographyBlocked: true });
  await gotoHydratedPortal(page, "/portal?view=build");
  await page.locator("#pipelineSelect").selectOption("lux-depth-v5");
  await page.locator("#buildStepTab4").click();
  await expect(page.locator("#runJobBtn")).toBeDisabled();
  await expect(page.locator("#nextBestActionDetail")).toContainText("Managed LuxDepthV5 is not enabled");
  expect(runtime.jobSubmissions).toBe(0);
  await expectNoHorizontalOverflow(page);
  await page.evaluate(() => window.scrollTo(0, 0));
  await page.screenshot({ path: testInfo.outputPath("lux-v5-blocked.png"), fullPage: true });
  await testInfo.attach("LuxDepthV5 server gate", { path: testInfo.outputPath("lux-v5-blocked.png"), contentType: "image/png" });
  await page.locator("#pipelineSelect").selectOption("lux-depth-v3");
  await expect(page.locator("#runJobBtn")).toBeEnabled();
  await page.locator("#buildStepTab3").click();
  await expect(page.locator("#fieldsLuxDepth")).toBeVisible();
  await expect(page.locator("#fieldsLuxV5")).toBeHidden();
  await expect(page.locator("#modelKey")).toHaveValue("da3-metric");
});

test("@portal-browser V5 preview errors cannot bypass the dispatch guard", async ({ page }) => {
  const runtime = await installHydratedPortalRoutes(page, { preview: { field_errors: [{ field: "precision", code: "invalid_argument", message: "CPU requires FP32 precision." }] } });
  await gotoHydratedPortal(page, "/portal?view=build");
  await page.locator("#pipelineSelect").selectOption("lux-depth-v5");
  await page.locator("#buildStepTab4").click();
  await expect(page.locator("#runJobBtn")).toBeDisabled();
  await expect(page.locator("#nextBestActionDetail")).toContainText("CPU requires FP32 precision");
  expect(runtime.jobSubmissions).toBe(0);
});


test("@portal-browser V5 photography profiles retain successor settings after reload", async ({ page }) => {
  const runtime = await installHydratedPortalRoutes(page);
  await gotoHydratedPortal(page, "/portal?view=build");
  await page.locator("#pipelineSelect").selectOption("lux-depth-v5");
  await page.locator("#buildStepTab3").click();
  await page.locator("#v5TargetSize").selectOption("1008");
  await page.locator("#v5Refinement").selectOption("bilinear");
  await page.locator("#saveProfileBtn").click();
  await page.locator("#profileManagerName").fill("V5 comparison");
  await page.locator('[data-profile-action="save"]').click();
  await expect(page.locator("#profileSelect")).toHaveValue("V5 comparison");
  const profile = await page.evaluate((key) => JSON.parse(localStorage.getItem(key))["V5 comparison"], managedProfileStorageKey(runtime.actor));
  expect(profile.pipeline).toBe("lux-depth-v5");
  expect(profile.config.photography.targetSize).toBe("1008");
  await page.locator('[data-profile-action="close"]').click();
  await page.reload();
  await expect(page.locator("body")).toHaveAttribute("data-bootstrap-status", "ready");
  await expect(page.locator("#pipelineSelect")).toHaveValue("lux-depth-v5");
  await page.locator("#buildStepTab3").click();
  await expect(page.locator("#v5TargetSize")).toHaveValue("1008");
  await expect(page.locator("#v5Refinement")).toHaveValue("bilinear");
});

test("@portal-browser V5 Review displays the verified PNG proxy and retains the archival TIFF download target", async ({ page }, testInfo) => {
  const jobId = "job-v5-review";
  const deliveryPath = "input-0000/delivery.tif";
  const previewPath = "input-0000/preview.png";
  const deliveryUrl = `/v1/jobs/${jobId}/artifacts/${deliveryPath}`;
  const previewUrl = `/v1/jobs/${jobId}/artifacts/${previewPath}`;
  // Matches PortalPhotographyGenerationPublisher: same-input verified proxy,
  // archival TIFF stays non-browser-previewable and owns its download URL.
  const completedJob = {
    id: jobId,
    pipeline: "lux-depth-v5",
    state: "succeeded",
    progress: 100,
    logs_tail: ["[INFO] Verified photography outputs published."],
    artifacts: {
      schema: "tp.lux.delivery.v3",
      execution_evidence: "execution-evidence.json",
      items: [
        {
          name: "delivery.tif", path: deliveryPath, relative_path: deliveryPath,
          artifact_type: "image", media_kind: "image", previewable: true, browser_previewable: false,
          content_type: "image/tiff", mime_type: "image/tiff", url: deliveryUrl, download_url: deliveryUrl,
          preview_url: previewUrl, preview_mime_type: "image/png", size_bytes: 4096,
          sha256: "a".repeat(64), fingerprint_status: "ok",
          display_hint: { role: "review_preview", priority: 850, label: "Review Preview" },
        },
        {
          name: "preview.png", path: previewPath, relative_path: previewPath,
          artifact_type: "image", media_kind: "image", previewable: true, browser_previewable: true,
          content_type: "image/png", mime_type: "image/png", url: previewUrl, download_url: previewUrl,
          size_bytes: 68, sha256: "b".repeat(64), fingerprint_status: "ok",
          display_hint: { role: "supporting_preview", priority: 700, label: "Supporting Preview" },
        },
      ],
      indexed_count: 2,
      truncated: false,
    },
    created_at: "2026-09-21T20:00:00Z",
    finished_at: "2026-09-21T20:00:05Z",
    updated_at: "2026-09-21T20:00:05Z",
  };
  await installHydratedPortalRoutes(page, { jobs: [completedJob] });
  const imageRequests = [];
  page.on("request", (request) => {
    if (request.resourceType() === "image") imageRequests.push(new URL(request.url()).pathname);
  });
  await gotoHydratedPortal(page, `/portal?view=review&job=${jobId}&artifact=${encodeURIComponent(deliveryPath)}`);
  const image = page.locator("#artifactPreviewSoloImage");
  await expect(image).toBeVisible();
  await expect(image).toHaveAttribute("src", new RegExp(`${previewPath.replaceAll(".", "\\.")}$`));
  await expect.poll(() => image.evaluate((element) => element.naturalWidth)).toBeGreaterThan(0);
  await expect(page.locator("#artifactSelectionTitle")).toContainText("delivery.tif");
  expect(imageRequests).toContain(previewUrl);
  expect(imageRequests).not.toContain(deliveryUrl);
  await expect(page.locator("#artifactCompareBtn")).toBeHidden();
  await expect(page.locator("#reviewCompareSummary")).not.toContainText("Paired comparison available");
  const downloadButton = page.locator("#downloadArtifactBtn");
  await expect(downloadButton).toBeEnabled();
  await expect(downloadButton).toHaveAttribute("data-url", deliveryUrl);
  await expect(downloadButton).toHaveAttribute("data-filename", "delivery.tif");
  await expect(downloadButton).toHaveAttribute("aria-label", "Download full file: delivery.tif (4.0 KB)");
  // Exercise the actual button -> download-anchor binding. Artifact byte serving
  // is independently covered by managed service tests; avoid a browser download
  // transport dependency on this intercepted, synthetic response fixture.
  await page.evaluate(() => {
    document.addEventListener("click", (event) => {
      const anchor = event.target.closest?.("a[download]");
      if (!anchor) return;
      event.preventDefault();
      window.__v5DownloadTarget = { href: anchor.getAttribute("href"), filename: anchor.download };
    });
  });
  await downloadButton.click();
  await expect.poll(() => page.evaluate(() => window.__v5DownloadTarget)).toEqual({ href: deliveryUrl, filename: "delivery.tif" });
  await expectNoHorizontalOverflow(page);
  await page.evaluate(() => window.scrollTo(0, 0));
  await page.screenshot({ path: testInfo.outputPath("lux-v5-review.png"), fullPage: true });
  await testInfo.attach("LuxDepthV5 TIFF with verified PNG preview", { path: testInfo.outputPath("lux-v5-review.png"), contentType: "image/png" });
});

for (const width of [390, 1440]) {
  test(`@portal-browser Overview hides completed skeletons and explains V5 path denial at ${width}px`, async ({ page }, testInfo) => {
    let releaseBootstrap;
    const bootstrapGate = new Promise((resolve) => { releaseBootstrap = resolve; });
    const runtime = await installHydratedPortalRoutes(page, { bootstrapGate, previewTenantDenied: true });
    await page.setViewportSize({ width, height: 1000 });
    await page.goto('/portal?view=overview');
    await expect(page.locator('#overviewStatsSkeletonState')).toBeVisible();
    await expect(page.locator('#overviewStatsRow')).toBeHidden();
    releaseBootstrap();
    await expect(page.locator('body')).toHaveAttribute('data-bootstrap-status', 'ready');
    await expect(page.locator('#overviewStatsSkeletonState')).toBeHidden();
    await expect(page.locator('#overviewStatsRow')).toBeVisible();
    await page.locator('[data-view-link="build"]').click();
    await page.locator('#pipelineSelect').selectOption('lux-depth-v5');
    await page.locator('#buildStepTab4').click();
    await expect(page.locator('#nextBestActionDetail')).toContainText('path authorized for this workspace');
    await expect(page.locator('#runJobBtn')).toBeDisabled();
    await page.locator('[data-view-link="overview"]').click();
    await expect(page.locator('#heroReadinessLabel')).toHaveText('Dispatch blocked');
    await expect(page.locator('#backendModeBadge')).toHaveText('Backend connected');
    await expect(page.locator('#heroModeValue')).toHaveText('Backend connected');
    await expect(page.locator('#overviewNextAction')).toContainText('path authorized for this workspace');
    await expect(page.locator('#heroWarningCount')).toContainText('1 blocking');
    await expect(page.locator('#capabilitySummaryDetail')).not.toContainText('Use managed login');
    await expect(page.locator('#capabilitySummaryBadge')).not.toContainText('/26');
    await page.locator('#overviewCapabilityRow > summary').click();
    await expect(page.locator('#capabilityMatrix [data-capability-id="lux_depth_v5"]')).toHaveAttribute('data-capability-status', 'blocked');
    await expect(page.locator('#capabilityMatrix [data-capability-id="segmentation"]')).toHaveCount(0);
    await expect(page.locator('#capabilityOtherMatrix [data-capability-id="segmentation"]')).toBeHidden();
    await page.locator('[data-ui="other-workflow-capabilities"] > summary').click();
    await expect(page.locator('#capabilityOtherMatrix [data-capability-id="segmentation"]')).toBeVisible();
    for (const capability of ['direct_debug', 'plugin_trust']) {
      const label = page.locator(`#capabilityOtherMatrix [data-capability-id="${capability}"] .capability-row__copy`);
      await expect(label).toBeVisible();
      expect((await label.boundingBox()).width).toBeGreaterThanOrEqual(100);
    }
    await expectNoHorizontalOverflow(page);
    await expectNoWcagViolations(page, `Overview path denial ${width}`);
    await page.evaluate(() => window.scrollTo(0, 0));
    await page.screenshot({ path: testInfo.outputPath(`overview-path-denial-${width}.png`), fullPage: true });
    await testInfo.attach(`Overview path denial ${width}`, { path: testInfo.outputPath(`overview-path-denial-${width}.png`), contentType: 'image/png' });
    await page.locator('[data-view-link="build"]').click();
    await page.locator('#buildStepTab2').click();
    await expect(page.locator('#inputDirStatus')).toContainText('path authorized for this workspace');
    await expect(page.locator('#inputDir')).toHaveAttribute('aria-invalid', 'true');
    await page.locator('#inputDir').fill('/tenant/input');
    await page.locator('#inputDir').blur();
    await page.locator('#buildStepTab4').click();
    await expect(page.locator('#runJobBtn')).toBeEnabled();
    await page.locator('[data-view-link="overview"]').click();
    await expect(page.locator('#heroReadinessLabel')).toHaveText('Ready with advisories');
    await expect(page.locator('#heroWarningCount')).toHaveText('0 blocking · 1 advisory');
    expect(runtime.jobSubmissions).toBe(0);
  });
}

test('@portal-browser Overview never treats a pending V5 preview as ready', async ({ page }) => {
  let releasePreview;
  const photographyPreviewGate = new Promise((resolve) => { releasePreview = resolve; });
  await installHydratedPortalRoutes(page, { photographyPreviewGate });
  await gotoHydratedPortal(page, '/portal?view=build');
  await page.locator('#pipelineSelect').selectOption('lux-depth-v5');
  await page.locator('[data-view-link="overview"]').click();
  await expect(page.locator('#heroReadinessLabel')).toHaveText('Preview pending');
  await expect(page.locator('#capabilitySummaryDetail')).toContainText('Open Build');
  await expect(page.locator('#backendModeBadge')).toHaveText('Backend connected');
  await expect(page.locator('[data-capability-id="lux_depth_v5"]')).toHaveAttribute('data-capability-status', 'gated');
  releasePreview();
  await expect(page.locator('#heroReadinessLabel')).toHaveText('Ready with advisories');
  await expect(page.locator('[data-capability-id="lux_depth_v5"]')).toHaveAttribute('data-capability-status', 'enabled');
});

for (const pipeline of ['lux-depth-v6', 'lux-depth']) {
const unified = pipeline === 'lux-depth';
test(`@portal-browser ${unified ? 'Unified process' : 'V6'} exposes every finishing control and dispatches only the current closed request`, async ({ page }, testInfo) => {
  const runtime = await installHydratedPortalRoutes(page, { keepEventStreamOpen: true, previewDelayMs: 100 });
  await gotoHydratedPortal(page, '/portal?view=build');
  await page.locator('#pipelineSelect').selectOption(pipeline);
  await page.locator('#buildStepTab3').click();
  await expect(page.locator('[data-ui="lux-v6-controls"]')).toBeVisible();
  await expect(page.locator('#fieldsLuxV5')).toBeHidden();
  await expect(page.locator('#fieldsLuxDepth')).toBeHidden();
  for (const [id, value] of Object.entries({ InputColor: 'srgb', Device: 'mps', Precision: 'fp16', Refinement: 'bilinear', Render: 'soft_srgb', DepthRefinement: 'guided_bilinear_v3' })) {
    await page.locator(`#v6${id}`).selectOption(value);
  }
  for (const [id, value] of Object.entries({ TargetSize: '1008', Strength: '0', Clarity: '0.2', ExposureStops: '-1.25', WhiteBalanceR: '1.1', WhiteBalanceG: '0.9', WhiteBalanceB: '1.2', Contrast: '1.2', Pivot: '0.2', Saturation: '0', Shoulder: '0.75', CompanionsManifest: '/inputs/camera.json' })) {
    await page.locator(`#v6${id}`).fill(value);
  }
  await page.locator('#v6ResourceLimits > summary').click();
  await expect(page.locator('#v6MaxPixels')).toHaveAttribute('max', '100000000');
  for (const [id, value] of Object.entries({ MaxPixels: '20000000', MaxInputBytes: '209715200', MaxOutputBytes: '4294967296', WallTimeSeconds: '7200', MemoryMib: '8192' })) {
    await page.locator(`#v6${id}`).fill(value);
  }
  await page.locator('#v6MemoryMib').blur();
  await expectNoHorizontalOverflow(page);
  await expectNoWcagViolations(page, unified ? 'Unified process controls' : 'V6 finishing controls');
  await page.evaluate(() => window.scrollTo(0, 0));
  await page.screenshot({ path: testInfo.outputPath(unified ? 'lux-unified-process-controls.png' : 'lux-v6-controls.png'), fullPage: true });
  await testInfo.attach(unified ? 'Lux Depth Unified controls' : 'LuxDepthV6 controls', { path: testInfo.outputPath(unified ? 'lux-unified-process-controls.png' : 'lux-v6-controls.png'), contentType: 'image/png' });
  await page.locator('#buildStepTab4').click();
  await expect(page.locator('#runJobBtn')).toBeEnabled();
  await expect(page.locator('#cliPreview')).toContainText(unified ? 'Managed Lux Depth Unified dispatch (process)' : 'Managed LuxDepthV6 dispatch');
  for (const label of ['16-bit TIFF photography', 'Draft PNG', 'Float depth TIFF and arrays', '16-bit depth preview and validity masks']) {
    await expect(page.locator('#expectedOutputsList')).toContainText(label);
  }
  await page.locator('#runJobBtn').click();
  await expect.poll(() => runtime.jobSubmissions).toBe(1);
  const submitted = runtime.submittedPayloads[0];
  expect(submitted.pipeline).toBe(pipeline);
  expect(submitted.args).toEqual({
    ...(unified ? { workflow: 'process' } : {}),
    input_dir: './input_images', output_dir: unified ? './output/lux_depth' : './output/lux_depth_v6', model_key: 'da3-metric',
    input_color: 'srgb', device: 'mps', precision: 'fp16', target_size: 1008, refinement: 'bilinear', strength: 0, clarity: 0.2,
    exposure_stops: -1.25, white_balance: [1.1, 0.9, 1.2], contrast: 1.2, pivot: 0.2, saturation: 0,
    render: 'soft_srgb', shoulder: 0.75, depth_refinement: 'guided_bilinear_v3', companions_manifest: '/inputs/camera.json',
    max_pixels: 20000000, max_input_bytes: 209715200, max_output_bytes: 4294967296, wall_time_seconds: 7200, memory_mib: 8192
  });
  expect(runtime.previewPayloads.filter((payload) => payload.pipeline === pipeline).at(-1)).toEqual(submitted);
});

}

test('@portal-browser V6 profiles persist all finishing settings without changing V5 or V3 drafts', async ({ page }) => {
  const runtime = await installHydratedPortalRoutes(page);
  await gotoHydratedPortal(page, '/portal?view=build');
  await page.locator('#pipelineSelect').selectOption('lux-depth-v5');
  await page.locator('#buildStepTab3').click();
  await page.locator('#v5Strength').fill('0.7');
  await page.locator('#v5Strength').blur();
  await page.locator('#pipelineSelect').selectOption('lux-depth-v6');
  await page.locator('#buildStepTab3').click();
  await expect(page.locator('#v6Strength')).toHaveValue('0.25');
  await page.locator('#v6ExposureStops').fill('1.5');
  await page.locator('#v6ExposureStops').blur();
  await page.locator('#v6Render').selectOption('clip_srgb');
  await page.locator('#v6DepthRefinement').selectOption('bilinear');
  await page.locator('#saveProfileBtn').click();
  await page.locator('#profileManagerName').fill('V6 finishing');
  await page.locator('[data-profile-action="save"]').click();
  await expect(page.locator('#profileSelect')).toHaveValue('V6 finishing');
  const saved = await page.evaluate((key) => JSON.parse(localStorage.getItem(key))['V6 finishing'], managedProfileStorageKey(runtime.actor));
  expect(saved.config.photography.strength).toBe('0.7');
  expect(saved.config.photographyV6).toMatchObject({ exposureStops: '1.5', render: 'clip_srgb', depthRefinement: 'bilinear' });
  await page.locator('[data-profile-action="close"]').click();
  await page.reload();
  await expect(page.locator('body')).toHaveAttribute('data-bootstrap-status', 'ready');
  await expect(page.locator('#pipelineSelect')).toHaveValue('lux-depth-v6');
  await page.locator('#buildStepTab3').click();
  await expect(page.locator('#v6ExposureStops')).toHaveValue('1.5');
  await expect(page.locator('#v6Render')).toHaveValue('clip_srgb');
  await expect(page.locator('#v6DepthRefinement')).toHaveValue('bilinear');
  await page.locator('#pipelineSelect').selectOption('lux-depth-v5');
  await page.locator('#buildStepTab3').click();
  await expect(page.locator('#v5Strength')).toHaveValue('0.7');
  await page.locator('#pipelineSelect').selectOption('lux-depth-v3');
  await page.locator('#buildStepTab3').click();
  await expect(page.locator('#fieldsLuxDepth')).toBeVisible();
  await expect(page.locator('#modelKey')).toHaveValue('da3-metric');
});

for (const scenario of [
  { name: 'server opt-in', options: { photographyBlocked: true }, message: 'Managed LuxDepthV6 is not enabled' },
  { name: 'grade validation', options: { preview: { field_errors: [{ field: 'white_balance', code: 'invalid_argument', message: 'White balance requires three finite gains.' }] } }, message: 'White balance requires three finite gains.' },
  { name: 'resource validation', options: { preview: { field_errors: [{ field: 'memory_mib', code: 'invalid_argument', message: 'Memory budget exceeds the server limit.' }] } }, message: 'Memory budget exceeds the server limit.' }
]) {
  test(`@portal-browser V6 ${scenario.name} fails closed before dispatch`, async ({ page }) => {
    const runtime = await installHydratedPortalRoutes(page, { ...scenario.options, preview: { ...EMPTY_PREVIEW, ...scenario.options.preview, estimate_summary: { summary_label: 'Color preparation is ready.' } } });
    await gotoHydratedPortal(page, '/portal?view=build');
    await page.locator('#pipelineSelect').selectOption('lux-depth-v6');
    await page.locator('#buildStepTab4').click();
    await expect(page.locator('#runJobBtn')).toBeDisabled();
    await expect(page.locator('#nextBestActionDetail')).toContainText(scenario.message);
    expect(runtime.jobSubmissions).toBe(0);
  });
}

test('@portal-browser V6 pending preview remains gated in Build and Overview', async ({ page }) => {
  let releasePreview;
  const photographyPreviewGate = new Promise((resolve) => { releasePreview = resolve; });
  const runtime = await installHydratedPortalRoutes(page, { photographyPreviewGate });
  await gotoHydratedPortal(page, '/portal?view=build');
  await page.locator('#pipelineSelect').selectOption('lux-depth-v6');
  await page.locator('#buildStepTab4').click();
  await expect(page.locator('#runJobBtn')).toBeDisabled();
  await page.locator('[data-view-link="overview"]').click();
  await expect(page.locator('#heroReadinessLabel')).toHaveText('Preview pending');
  await expect(page.locator('[data-capability-id="lux_depth_v6"]')).toHaveAttribute('data-capability-status', 'gated');
  expect(runtime.jobSubmissions).toBe(0);
  releasePreview();
  await expect(page.locator('[data-capability-id="lux_depth_v6"]')).toHaveAttribute('data-capability-status', 'enabled');
});

test('@portal-browser module path guidance follows access loss and upload feature recovery', async ({ page }) => {
  const options = { stagedUploads: true };
  await installHydratedPortalRoutes(page, options);
  await gotoHydratedPortal(page, '/portal?view=build');
  await page.locator('#buildStepTab2').click();
  await expect(page.locator('#inputDirGuidance')).toContainText('Choose files or Choose folder');
  options.bootstrapFailureCount = Infinity;
  await page.evaluate(() => window.loadPortalBootstrap());
  await expect(page.locator('body')).toHaveAttribute('data-bootstrap-status', 'degraded');
  await expect(page.locator('#stagedUploadShell')).toBeHidden();
  await expect(page.locator('#inputDirGuidance')).toContainText('Uploads are unavailable');
  options.bootstrapFailureCount = 0;
  options.stagedUploads = false;
  await page.evaluate(() => window.loadPortalBootstrap());
  await expect(page.locator('body')).toHaveAttribute('data-bootstrap-status', 'ready');
  await expect(page.locator('#inputDirGuidance')).toContainText('Uploads are unavailable');
  options.stagedUploads = true;
  await page.evaluate(() => window.loadPortalBootstrap());
  await expect(page.locator('#stagedUploadShell')).toBeVisible();
  await expect(page.locator('#inputDirGuidance')).toContainText('Choose files or Choose folder');
});

test('@portal-browser module path guidance follows workflow changes and preserves custom paths', async ({ page }) => {
  const runtime = await installHydratedPortalRoutes(page);
  await gotoHydratedPortal(page, '/portal?view=build');
  await page.locator('#buildStepTab2').click();
  await page.locator('#inputDir').fill('/tenant/input/custom-source');
  await page.locator('#outputDir').fill('/tenant/output/custom-run');
  const cases = [
    ['lux-depth-v3', null, /source-image folder/, /enhanced images and depth products/],
    ['lux-depth-v5', null, /original photographs for V5 inference/, /enhanced photographs/],
    ['lux-depth-v6', null, /original photographs for V6 grading/, /TIFF photographs/],
    ['lux-depth', 'process', /Unified grading/, /TIFF photographs/],
    ['lux-depth', 'infer', /Unified inference/, /enhanced photographs/],
    ['archive-gate-a', null, /archive root.*Archive Index/, /hash manifest.*Merkle roots/],
    ['archive-gate-b', null, /relative file paths.*Rights Manifest/, /BagIt.*build report/],
    ['archive-gate-c', null, /dispatch validation.*METS export/, /METS XML/],
  ];
  for (const [pipeline, workflow, input, output] of cases) {
    await page.locator('#pipelineSelect').selectOption(pipeline);
    if (workflow) {
      await page.locator('#buildStepTab3').click();
      await page.locator('#unifiedWorkflow').selectOption(workflow);
    }
    await page.locator('#buildStepTab2').click();
    await expect(page.locator('#inputDirGuidance')).toHaveText(input);
    await expect(page.locator('#outputDirGuidance')).toHaveText(output);
    await expect(page.locator('#pathGuidanceSummary')).toContainText('Example defaults do not grant access');
    await expect(page.locator('#inputDirGuidance')).not.toContainText('Local example');
    await expect(page.locator('#inputDir')).toHaveValue('/tenant/input/custom-source');
    await expect(page.locator('#outputDir')).toHaveValue('/tenant/output/custom-run');
    await expect(page.locator('#inputDir')).toHaveAttribute('aria-describedby', /inputDirGuidance.*inputDirStatus/);
  }
  await expect(page.locator('#rightsManifestGuidance')).toBeVisible();
  await expect(page.locator('#rightsManifestGuidance')).toContainText('approved output location');
  await page.reload();
  await expect(page.locator('body')).toHaveAttribute('data-bootstrap-status', 'ready');
  await page.locator('#buildStepTab2').click();
  await expect(page.locator('#pipelineSelect')).toHaveValue('archive-gate-c');
  await expect(page.locator('#inputDirGuidance')).toContainText('METS export');
  await expect(page.locator('#inputDir')).toHaveValue('/tenant/input/custom-source');
  await expect(page.locator('#outputDir')).toHaveValue('/tenant/output/custom-run');
  expect(runtime.jobSubmissions).toBe(0);
});

test('@portal-browser V6 allocates a fresh destination for each committed input and ignores older replies', async ({ page }) => {
  const firstInput = '/tenant/input/first-scene';
  const secondInput = '/tenant/input/second-scene';
  let releaseFirst;
  const firstAllocation = new Promise(resolve => { releaseFirst = resolve; });
  const runtime = await installHydratedPortalRoutes(page, {
    outputDirectoryResponse: ({ input_dir }) => input_dir === firstInput ? firstAllocation : undefined,
  });
  try {
    await gotoHydratedPortal(page, '/portal?view=build');
    await page.locator('#pipelineSelect').selectOption('lux-depth-v6');
    await page.locator('#buildStepTab2').click();
    const input = page.locator('#inputDir');
    const output = page.locator('#outputDir');
    const committedInput = await input.inputValue();
    await input.fill('/tenant/input/first');
    await input.fill(firstInput);
    const previewCount = runtime.previewPayloads.length;
    await output.dispatchEvent('change');
    await expect.poll(() => runtime.previewPayloads.length).toBeGreaterThan(previewCount);
    expect(runtime.previewPayloads.at(-1)?.args.input_dir).toBe(committedInput);
    expect(runtime.outputDirectoryRequests).toEqual([]);
    const requestSent = page.waitForRequest(request => new URL(request.url()).pathname === '/v1/portal/output-directories');
    await input.blur();
    const requestHeaders = (await requestSent).headers();
    expect(requestHeaders['x-csrf-token']).toBe('hydrated-ux-csrf');
    expect(requestHeaders['x-api-key']).toBeUndefined();
    await expect.poll(() => runtime.outputDirectoryRequests).toEqual([
      { pipeline: 'lux-depth-v6', input_dir: firstInput, request_id: expect.stringMatching(/^[a-f0-9-]{36}$/) },
    ]);
    await expect(output).toHaveValue('');
    await expect(page.locator('#outputDirStatus')).toContainText('Creating a fresh output directory');
    await page.locator('#buildStepTab4').click();
    await expect(page.locator('#runJobBtn')).toBeDisabled();

    await page.locator('#buildStepTab2').click();
    await input.fill(secondInput);
    await input.blur();
    await expect.poll(() => runtime.outputDirectoryRequests).toHaveLength(2);
    const [firstRequest, secondRequest] = runtime.outputDirectoryRequests;
    expect(secondRequest).toEqual({
      pipeline: 'lux-depth-v6', input_dir: secondInput, request_id: expect.stringMatching(/^[a-f0-9-]{36}$/),
    });
    expect(firstRequest.request_id).not.toBe(secondRequest.request_id);
    const secondOutput = allocatedOutputDirectory(secondRequest);
    await expect(output).toHaveValue(secondOutput);
    const olderResponse = page.waitForResponse(response => {
      const request = response.request();
      return new URL(response.url()).pathname === '/v1/portal/output-directories'
        && request.postDataJSON()?.request_id === firstRequest.request_id;
    });
    releaseFirst();
    await (await olderResponse).finished();
    await page.locator('#buildStepTab4').click();
    await expect(page.locator('#runJobBtn')).toBeEnabled();
    await expect.poll(() => runtime.previewPayloads.filter(({ pipeline }) => pipeline === 'lux-depth-v6').at(-1)?.args)
      .toMatchObject({ input_dir: secondInput, output_dir: secondOutput });
    await page.locator('#runJobBtn').click();
    await expect.poll(() => runtime.submittedPayloads).toMatchObject([
      { pipeline: 'lux-depth-v6', args: { input_dir: secondInput, output_dir: secondOutput } },
    ]);
  } finally {
    releaseFirst();
  }
});

test('@portal-browser switching pipelines replaces an in-flight output allocation for the same source', async ({ page }) => {
  const inputDir = '/tenant/input/pipeline-switch';
  let releaseFirst;
  const firstAllocation = new Promise(resolve => { releaseFirst = resolve; });
  const runtime = await installHydratedPortalRoutes(page, {
    outputDirectoryResponse: ({ pipeline }) => pipeline === 'lux-depth-v6' ? firstAllocation : undefined,
  });
  try {
    await gotoHydratedPortal(page, '/portal?view=build');
    const pipeline = page.locator('#pipelineSelect');
    await pipeline.selectOption('lux-depth-v6');
    await page.locator('#buildStepTab2').click();
    const input = page.locator('#inputDir');
    const output = page.locator('#outputDir');
    await input.fill(inputDir);
    await input.blur();
    await expect.poll(() => runtime.outputDirectoryRequests).toHaveLength(1);
    await expect(output).toHaveValue('');

    await pipeline.selectOption('lux-depth-v5');
    await expect.poll(() => runtime.outputDirectoryRequests).toHaveLength(2);
    const [firstRequest, secondRequest] = runtime.outputDirectoryRequests;
    expect(secondRequest).toMatchObject({ pipeline: 'lux-depth-v5', input_dir: inputDir });
    expect(secondRequest.request_id).not.toBe(firstRequest.request_id);
    const newOutput = allocatedOutputDirectory(secondRequest);
    await expect(output).toHaveValue(newOutput);

    const olderResponse = page.waitForResponse(response => {
      const request = response.request();
      return new URL(response.url()).pathname === '/v1/portal/output-directories'
        && request.postDataJSON()?.request_id === firstRequest.request_id;
    });
    releaseFirst();
    await (await olderResponse).finished();
    await expect(input).toHaveValue(inputDir);
    await expect(output).toHaveValue(newOutput);
    await expect.poll(() => runtime.previewPayloads.filter(({ pipeline }) => pipeline === 'lux-depth-v5').at(-1)?.args)
      .toMatchObject({ input_dir: inputDir, output_dir: newOutput });
    expect(runtime.jobSubmissions).toBe(0);
  } finally {
    releaseFirst();
  }
});

test('@portal-browser V6 output allocation can retry and honors an approved override', async ({ page }) => {
  let responseCount = 0;
  let releaseRetry;
  const retryAllocation = new Promise(resolve => { releaseRetry = resolve; });
  const runtime = await installHydratedPortalRoutes(page, {
    outputDirectoryResponse: () => ++responseCount > 1 ? retryAllocation : {
      status: 503,
      payload: { success: false, data: null, error: { code: 'SERVICE_UNAVAILABLE', message: 'Output storage unavailable.' } },
    },
  });
  try {
    await gotoHydratedPortal(page, '/portal?view=build');
    await page.locator('#pipelineSelect').selectOption('lux-depth-v6');
    await page.locator('#buildStepTab2').click();
    await page.locator('#inputDir').fill('/tenant/input/storage-recovery');
    await page.locator('#inputDir').blur();
    await expect(page.locator('#outputDirStatus')).toContainText('Could not create an output directory');
    await expect(page.locator('#outputDir')).toHaveValue('');
    await page.locator('#buildStepTab4').click();
    await expect(page.locator('#runJobBtn')).toBeDisabled();
    expect(runtime.jobSubmissions).toBe(0);
    await page.locator('#buildStepTab2').click();
    await page.locator('[data-ui="output-directory-retry"]').click();
    await expect.poll(() => runtime.outputDirectoryRequests).toHaveLength(2);
    expect(runtime.outputDirectoryRequests[1]).toEqual(runtime.outputDirectoryRequests[0]);
    await page.locator('#outputDir').fill('/tenant/outputs/operator-approved');
    await page.locator('#outputDir').blur();
    const retryResponse = page.waitForResponse(response => response.ok()
      && new URL(response.url()).pathname === '/v1/portal/output-directories');
    releaseRetry();
    await (await retryResponse).finished();
    await expect(page.locator('#outputDir')).toHaveValue('/tenant/outputs/operator-approved');
    await page.locator('#buildStepTab4').click();
    await expect(page.locator('#runJobBtn')).toBeEnabled();
    await expect.poll(() => runtime.previewPayloads.filter(({ pipeline }) => pipeline === 'lux-depth-v6').at(-1)?.args.output_dir)
      .toBe('/tenant/outputs/operator-approved');
  } finally {
    releaseRetry();
  }
});

for (const width of [390, 1440]) {
  test(`@portal-browser module path guidance survives denied paths and staged-upload recovery at ${width}px`, async ({ page }, testInfo) => {
    const stagedInput = '/tenant/uploads/batch-photography/input';
    const approvedOutput = '/tenant/output/new-photo-run';
    const runtime = await installHydratedPortalRoutes(page, {
      stagedUploads: true,
      previewHttpErrorForPayload: ({ args }) => {
        const allocatedOutput = runtime.outputDirectoryRequests[0] && allocatedOutputDirectory(runtime.outputDirectoryRequests[0]);
        const outputApproved = args.output_dir === approvedOutput || (allocatedOutput && args.output_dir === allocatedOutput);
        const field = args.input_dir !== stagedInput ? 'input_dir' : outputApproved ? null : 'output_dir';
        return field ? { status: 403, payload: { schema: 'tp.orchestrator.error.v1', success: false, data: null,
          error: { code: 'FORBIDDEN', message: 'tenant admission failed', details: { field, reason: 'tenant_path_outside_workspace' } }
        } } : null;
      },
    });
    await page.setViewportSize({ width, height: 1000 });
    await gotoHydratedPortal(page, '/portal?view=build');
    await page.locator('#pipelineSelect').selectOption('lux-depth');
    await page.locator('#buildStepTab2').click();
    await expect(page.locator('#inputDir')).toHaveAttribute('aria-invalid', 'true');
    await expect(page.locator('#inputDirStatus')).toContainText('path authorized for this workspace');
    await expect(page.locator('#inputDirGuidance')).toContainText('Choose files or Choose folder');
    await expect(page.locator('#outputDirGuidance')).toContainText('source');
    await page.locator('#inputDir').focus();
    await page.keyboard.press('Tab');
    await expect(page.locator('#outputDir')).toBeFocused();
    await page.locator('#stagedUploadFilesInput').setInputFiles({ name: 'photo.tif', mimeType: 'image/tiff', buffer: Buffer.from('fixture') });
    await expect(page.locator('#inputDir')).toHaveValue(stagedInput);
    await expect.poll(() => runtime.outputDirectoryRequests).toHaveLength(1);
    await expect(page.locator('#outputDir')).toHaveValue(allocatedOutputDirectory(runtime.outputDirectoryRequests[0]));
    await expect(page.locator('#inputDir')).not.toHaveAttribute('aria-invalid', 'true');
    await expect(page.locator('#outputDir')).not.toHaveAttribute('aria-invalid', 'true');
    await page.locator('#outputDir').fill('/other-tenant/output');
    await page.locator('#outputDir').blur();
    await expect(page.locator('#outputDir')).toHaveAttribute('aria-invalid', 'true');
    await expect(page.locator('#outputDirGuidance')).toBeVisible();
    await expect(page.locator('#outputDirStatus')).toContainText('path authorized for this workspace');
    await expect(page.locator('#stagedUploadSummary')).toContainText('Staged 1 file');
    const [input, output, status, staging] = await Promise.all(
      ['#inputDir', '#outputDir', '#outputDirStatus', '#stagedUploadShell']
        .map(selector => page.locator(selector).boundingBox())
    );
    expect(staging.y, 'Staging and its receipt follow the destination and its validation message')
      .toBeGreaterThanOrEqual(status.y + status.height);
    if (width === 390) {
      expect(output.y).toBeGreaterThanOrEqual(input.y + input.height);
    } else {
      expect(output.x).toBeGreaterThanOrEqual(input.x + input.width);
      expect(output.y).toBeCloseTo(input.y, 0);
    }
    await expectNoHorizontalOverflow(page);
    await expectNoWcagViolations(page, `Module path guidance ${width}`);
    await page.screenshot({ path: testInfo.outputPath(`module-path-guidance-${width}.png`), fullPage: true });
    await testInfo.attach(`Module path guidance ${width}`, { path: testInfo.outputPath(`module-path-guidance-${width}.png`), contentType: 'image/png' });
    await page.locator('#buildStepTab4').click();
    await expect(page.locator('#runJobBtn')).toBeDisabled();
    await page.locator('#buildStepTab2').click();
    await page.locator('#outputDir').fill(approvedOutput);
    await page.locator('#outputDir').blur();
    await expect(page.locator('#outputDir')).not.toHaveAttribute('aria-invalid', 'true');
    await page.locator('#buildStepTab4').click();
    await expect(page.locator('#runJobBtn')).toBeEnabled();
    expect(runtime.jobSubmissions).toBe(0);
  });
}

test('@portal-browser module path guidance maps Gate A archive root rejection to Input Directory', async ({ page }) => {
  const runtime = await installHydratedPortalRoutes(page, {
    previewHttpErrorForPayload: ({ pipeline, args }) => pipeline === 'archive-gate-a' && args.archive_root !== '/tenant/archive' ? {
      status: 403, payload: { success: false, data: null, error: { code: 'FORBIDDEN', message: 'tenant admission failed',
        details: { field: 'archive_root', reason: 'tenant_path_outside_workspace' } } }
    } : null,
  });
  await gotoHydratedPortal(page, '/portal?view=build');
  await page.locator('#pipelineSelect').selectOption('archive-gate-a');
  await page.locator('#buildStepTab2').click();
  await expect(page.locator('#inputDir')).toHaveAttribute('aria-invalid', 'true');
  await expect(page.locator('#inputDirStatus')).toContainText('path authorized for this workspace');
  await expect(page.locator('#inputDirGuidance')).toContainText('archive root');
  await page.locator('#inputDir').fill('/tenant/archive');
  await page.locator('#inputDir').blur();
  await expect(page.locator('#inputDir')).not.toHaveAttribute('aria-invalid', 'true');
  await expect(page.locator('#archiveIndexGuidance')).toContainText('CSV or CSV.gz');
  expect(runtime.jobSubmissions).toBe(0);
});

for (const [pipeline, field, selector] of [
  ['archive-gate-a', 'archive_index', '#archiveIndexPath'],
  ['archive-gate-b', 'manifest_jsonl', '#rightsManifestPath'],
  ['archive-gate-c', 'manifest_jsonl', '#rightsManifestPath'],
]) {
  test(`@portal-browser ${pipeline} gates dispatch on the current server preview`, async ({ page }) => {
    const validPath = '/tenant/input/valid';
    const invalidPath = '/tenant/input/invalid';
    const deniedPath = '/tenant/input/denied';
    const validationMessage = 'The supplied archive prerequisite is invalid.';
    let resolveInvalidPreview;
    const invalidPreview = new Promise(resolve => { resolveInvalidPreview = resolve; });
    const runtime = await installHydratedPortalRoutes(page, {
      readinessPipelines: { [pipeline]: { status: 'ready', missing_prerequisites: [] } },
      previewForPayload: async ({ args }) => {
        if (args[field] !== invalidPath) return EMPTY_PREVIEW;
        await invalidPreview;
        return { ...EMPTY_PREVIEW, field_errors: [{ field, code: 'invalid_path', message: validationMessage }] };
      },
      previewHttpErrorForPayload: ({ args }) => args[field] === deniedPath ? {
        status: 403,
        payload: { success: false, data: null, error: { code: 'FORBIDDEN', message: 'tenant admission failed',
          details: { field, reason: 'tenant_path_outside_workspace' } } },
      } : null,
    });
    await gotoHydratedPortal(page, '/portal?view=build');
    await page.locator('#pipelineSelect').selectOption(pipeline);
    await page.locator('#buildStepTab2').click();
    await page.locator('#inputDir').fill('/tenant/archive');
    await page.locator('#inputDir').blur();
    await page.locator('#outputDir').fill('/tenant/output');
    await page.locator('#outputDir').blur();
    const run = page.locator('#runJobBtn');
    const path = page.locator(selector);
    const setPath = async (value) => {
      await page.locator('#buildStepTab2').click();
      await path.fill(value);
      await path.blur();
      await page.locator('#buildStepTab4').click();
      await expect.poll(() => runtime.previewPayloads.at(-1)?.args[field]).toBe(value);
    };
    try {
      await setPath(validPath);
      await expect(run).toBeEnabled();
      await setPath(invalidPath);
      await expect(run).toBeDisabled();
      resolveInvalidPreview();
      await expect(page.locator('#nextBestActionDetail')).toHaveText(validationMessage);
      await expect(run).toBeDisabled();
      await setPath(deniedPath);
      await expect(page.locator('#dispatchReadinessReason')).toContainText('path authorized for this workspace');
      await expect(run).toBeDisabled();
      expect(runtime.jobSubmissions).toBe(0);
      await setPath(validPath);
      await expect(run).toBeEnabled();
      await run.click();
      await expect.poll(() => runtime.jobSubmissions).toBe(1);
      expect(runtime.submittedPayloads[0]).toEqual(runtime.previewPayloads.at(-1));
    } finally {
      resolveInvalidPreview();
    }
  });
}

test('@portal-browser Gate B output paths are optional and follow the current preview', async ({ page }) => {
  const invalid = '/tenant/sibling/bag_complete.zip';
  const message = 'Choose a path inside Output Directory.';
  const runtime = await installHydratedPortalRoutes(page, {
    readinessPipelines: { 'archive-gate-b': { status: 'ready', missing_prerequisites: [] } },
    previewForPayload: ({ args }) => args.report_json === invalid
      ? { ...EMPTY_PREVIEW, field_errors: [{ field: 'report_json', code: 'archive_output_outside_output_dir', message }] }
      : EMPTY_PREVIEW,
  });
  await gotoHydratedPortal(page, '/portal?view=build');
  await page.locator('#pipelineSelect').selectOption('archive-gate-b');
  await page.locator('#buildStepTab2').click();
  const bag = page.getByRole('textbox', { name: 'Bag Directory (Optional)' });
  const report = page.getByRole('textbox', { name: 'Build Report Path (Optional)' });
  const fill = async (control, value) => {
    await control.fill(value);
    await control.blur();
  };
  const current = () => runtime.previewPayloads.at(-1)?.args;
  await fill(page.locator('#inputDir'), '/tenant/archive');
  await fill(page.locator('#outputDir'), '/tenant/output');
  await fill(page.locator('#rightsManifestPath'), '/tenant/rights.jsonl');
  await expect(bag).toHaveValue('');
  await expect(report).toHaveValue('');
  await expect.poll(() => current()?.manifest_jsonl).toBe('/tenant/rights.jsonl');
  expect(current()).not.toHaveProperty('bag_dir');
  expect(current()).not.toHaveProperty('report_json');

  await fill(bag, '/tenant/output/custom/bag');
  await fill(report, invalid);
  await expect(report).toHaveAttribute('aria-invalid', 'true');
  await expect(page.locator('#bagReportStatus')).toHaveText(message);
  await page.locator('#buildStepTab4').click();
  await expect(page.locator('#runJobBtn')).toBeDisabled();
  await page.locator('#buildStepTab2').click();

  await fill(report, '');
  await expect.poll(() => current()?.report_json).toBeUndefined();
  await expect(report).not.toHaveAttribute('aria-invalid', 'true');
  expect(current()?.bag_dir).toBe('/tenant/output/custom/bag');
  await fill(report, '/tenant/output/bag_complete.zip');

  await page.locator('#pipelineSelect').selectOption('archive-gate-c');
  await expect(report).toBeHidden();
  await expect.poll(() => runtime.previewPayloads.at(-1)?.pipeline).toBe('archive-gate-c');
  expect(current()).not.toHaveProperty('bag_dir');
  expect(current()).not.toHaveProperty('report_json');
  await page.locator('#pipelineSelect').selectOption('archive-gate-b');
  await page.locator('#buildStepTab2').click();
  await expect(report).toHaveValue('/tenant/output/bag_complete.zip');
  await page.locator('#buildStepTab4').click();
  await expect(page.locator('#runJobBtn')).toBeEnabled();
  await page.locator('#runJobBtn').click();
  await expect.poll(() => runtime.jobSubmissions).toBe(1);
  expect(runtime.submittedPayloads[0]).toEqual(runtime.previewPayloads.at(-1));
  expect(runtime.submittedPayloads[0].args).toMatchObject({
    bag_dir: '/tenant/output/custom/bag',
    report_json: '/tenant/output/bag_complete.zip',
  });
});

test('@portal-browser Gate B Review keeps distinct artifact paths through selection and reload', async ({ page }) => {
  const jobId = 'job-bag-paths';
  const plain = 'bag/data/asset.txt';
  const spaced = `${plain} `;
  const artifactUrl = (path) => `/v1/jobs/${jobId}/artifacts/${path.split('/').map(encodeURIComponent).join('/')}`;
  await installHydratedPortalRoutes(page, { jobs: [{
    id: jobId,
    pipeline: 'archive-gate-b',
    state: 'succeeded',
    progress: 100,
    artifacts: { items: [plain, spaced].map(path => ({ path, relative_path: path, url: artifactUrl(path) })) },
    events_url: '',
  }] });
  await page.addInitScript(() => {
    Object.defineProperty(navigator, 'clipboard', {
      value: { writeText: async (path) => { window.copiedArtifactPath = path; } },
    });
    const clickAnchor = HTMLAnchorElement.prototype.click;
    HTMLAnchorElement.prototype.click = function () {
      if (this.hasAttribute('download')) window.requestedArtifactFilename = this.download;
      return clickAnchor.call(this);
    };
  });
  await gotoHydratedPortal(page, `/portal?view=review&job=${jobId}`);
  const rail = page.locator('#artifactThumbnailRail');
  const plainButton = rail.locator(`[data-artifact-path="${plain}"]`);
  const spacedButton = rail.locator(`[data-artifact-path="${spaced}"]`);
  const downloadButton = page.locator('#downloadArtifactBtn');
  for (const [button, path, filename] of [[plainButton, plain, 'asset.txt'], [spacedButton, spaced, 'asset.txt ']]) {
    await button.click();
    await expect(downloadButton).toHaveAttribute('data-url', artifactUrl(path));
    await expect(downloadButton).toHaveAttribute('data-filename', filename);
    const downloadEvent = page.waitForEvent('download');
    await downloadButton.click();
    const download = await downloadEvent;
    expect(new URL(download.url()).pathname).toBe(artifactUrl(path));
    expect(await page.evaluate(() => window.requestedArtifactFilename)).toBe(filename);
    if (path === plain) expect(download.suggestedFilename()).toBe(filename);
  }
  await expect(spacedButton).toHaveAttribute('aria-pressed', 'true');
  await expect(plainButton).toHaveAttribute('aria-pressed', 'false');
  await expect.poll(() => new URL(page.url()).searchParams.get('artifact')).toBe(spaced);
  await expect(page.locator('#downloadArtifactBtn')).toHaveAttribute('data-url', artifactUrl(spaced));
  const copyPath = page.locator('#copyArtifactPathBtn');
  await expect(copyPath).toHaveAttribute('data-path', spaced);
  await copyPath.click();
  await expect.poll(() => page.evaluate(() => window.copiedArtifactPath)).toBe(spaced);
  await page.reload();
  await expect(spacedButton).toHaveAttribute('aria-pressed', 'true');
  await expect(downloadButton).toHaveAttribute('data-url', artifactUrl(spaced));
  await expect(downloadButton).toHaveAttribute('data-filename', 'asset.txt ');
  await expect(copyPath).toHaveAttribute('data-path', spaced);
  await page.locator('#openArtifactBtn').click();
  await expect(page.locator('#artifactViewerModal')).toBeVisible();
  const viewerCopyPath = page.locator('#artifactViewerCopyPathBtn');
  await expect(viewerCopyPath).toHaveAttribute('data-path', spaced);
  await viewerCopyPath.click();
  await expect.poll(() => page.evaluate(() => window.copiedArtifactPath)).toBe(spaced);
});

for (const [pipeline, workflow] of [['lux-depth-v5'], ['lux-depth-v6'], ['lux-depth', 'process'], ['lux-depth', 'infer']]) {
  test(`@portal-browser ${pipeline}${workflow ? ` ${workflow}` : ''} stages selected files and folder paths through the existing upload contract`, async ({ page }) => {
    const runtime = await installHydratedPortalRoutes(page, { stagedUploads: true });
    await gotoHydratedPortal(page, '/portal?view=build');
    await page.locator('#pipelineSelect').selectOption(pipeline);
    if (workflow) {
      await page.locator('#buildStepTab3').click();
      await page.locator('#unifiedWorkflow').selectOption(workflow);
    }
    await page.locator('#buildStepTab2').click();
    await expect(page.locator('#stagedUploadPickFilesBtn')).toBeEnabled();
    await expect(page.locator('#stagedUploadPickFolderBtn')).toBeEnabled();
    await page.locator('#stagedUploadFilesInput').setInputFiles({ name: 'photo.tif', mimeType: 'image/tiff', buffer: Buffer.from('fixture1') });
    await expect.poll(() => runtime.uploadBodies.length).toBe(1);
    await expect(page.locator('#inputDir')).toHaveValue('/tenant/uploads/batch-photography/input');
    await expect.poll(() => runtime.outputDirectoryRequests).toHaveLength(1);
    const firstOutput = allocatedOutputDirectory(runtime.outputDirectoryRequests[0]);
    await expect(page.locator('#outputDir')).toHaveValue(firstOutput);
    expect(runtime.uploadBodies[0]).toContain('photo.tif');
    // Use the browser File API to preserve the directory picker relative path.
    // Selection traversals remain governed by the shared upload normalizer.
    await page.locator('#stagedUploadFolderInput').evaluate((input) => {
      const file = new File(['fixture2'], 'other.tif', { type: 'image/tiff' });
      Object.defineProperty(file, 'webkitRelativePath', { value: 'scene/other.tif' });
      const transfer = new DataTransfer();
      transfer.items.add(file);
      input.files = transfer.files;
      input.dispatchEvent(new Event('change', { bubbles: true }));
    });
    await expect.poll(() => runtime.uploadBodies.length).toBe(2);
    expect(runtime.uploadBodies[1]).toContain('scene/other.tif');
    expect(runtime.uploadBodies[1]).toContain('tp.portal.upload_manifest.v1');
    await expect(page.locator('#stagedUploadError')).toBeEmpty();
    const secondInput = '/tenant/uploads/batch-photography-2/input';
    await expect(page.locator('#inputDir')).toHaveValue(secondInput);
    await expect.poll(() => runtime.outputDirectoryRequests).toHaveLength(2);
    const secondOutput = allocatedOutputDirectory(runtime.outputDirectoryRequests[1]);
    expect(secondOutput).not.toBe(firstOutput);
    await expect(page.locator('#outputDir')).toHaveValue(secondOutput);
    await expect.poll(() => runtime.previewPayloads.filter((payload) => payload.pipeline === pipeline).at(-1)?.args)
      .toMatchObject({ input_dir: secondInput, output_dir: secondOutput });
  });
}

for (const pipeline of ['lux-depth-v6', 'lux-depth']) {
const unified = pipeline === 'lux-depth';
test(`@portal-browser ${unified ? 'Unified' : 'V6'} Review prioritizes photography and previews depth without replacing precision downloads`, async ({ page }, testInfo) => {
  const jobId = unified ? 'job-unified-review' : 'job-v6-review';
  const prefix = 'v6/input-0000/';
  const artifactUrl = (name) => `/v1/jobs/${jobId}/artifacts/${prefix}${name}`;
  const artifact = (name, { priority, label, preview, role = 'supporting_preview' }) => ({
    name, path: `${prefix}${name}`, relative_path: `${prefix}${name}`, artifact_type: 'image', media_kind: 'image',
    previewable: true, browser_previewable: name.endsWith('.png'),
    content_type: name.endsWith('.png') ? 'image/png' : 'image/tiff', mime_type: name.endsWith('.png') ? 'image/png' : 'image/tiff',
    url: artifactUrl(name), download_url: artifactUrl(name), size_bytes: 4096,
    sha256: 'a'.repeat(64), fingerprint_status: 'ok', display_hint: { priority, label, role,
      compare_group: `${pipeline}|input-0000|${name.startsWith('depth-preview-valid') ? 'depth-validity' : name.startsWith('depth-') ? 'relative-depth' : 'photograph'}` },
    ...(preview ? { preview_url: artifactUrl(preview), preview_mime_type: 'image/png' } : {})
  });
  const job = {
    id: jobId, pipeline, state: 'succeeded', progress: 100,
    logs_tail: ['[INFO] Verified V6 photography and depth products published.'],
    created_at: '2026-09-23T20:00:00Z', finished_at: '2026-09-23T20:00:05Z', updated_at: '2026-09-23T20:00:05Z',
    artifacts: { schema: 'tp.lux.delivery.v4', indexed_count: 5, truncated: false, execution_evidence: 'execution-evidence.json', items: [
      artifact('depth-relative.tif', { priority: 650, label: 'Relative depth · float32 TIFF', preview: 'depth-preview.png' }),
      artifact('depth-preview.png', { priority: 600, label: 'Relative depth preview' }),
      artifact('depth-preview-valid.png', { priority: 550, label: 'Depth preview validity' }),
      artifact('preview.png', { priority: 1100, label: 'V6 photographic draft · PNG' }),
      artifact('delivery.tif', { priority: 1200, label: 'V6 photographic delivery · 16-bit TIFF', preview: 'preview.png', role: 'primary_preview' }),
    ] }
  };
  await installHydratedPortalRoutes(page, { jobs: [job] });
  const imageRequests = [];
  page.on('request', (request) => {
    if (request.resourceType() === 'image') imageRequests.push(new URL(request.url()).pathname);
  });
  await gotoHydratedPortal(page, `/portal?view=review&job=${jobId}`);
  await expect(page.locator('#artifactSelectionTitle')).toContainText('delivery.tif');
  await expect(page.locator('#artifactCompareBtn')).toBeHidden();
  await expect(page.locator('#reviewCompareSummary')).not.toContainText('Paired comparison available');
  await expect(page.locator('#artifactPreviewSoloImage')).toHaveAttribute('src', artifactUrl('preview.png'));
  await expect(page.locator('#downloadArtifactBtn')).toHaveAttribute('data-url', artifactUrl('delivery.tif'));
  await expect.poll(() => page.locator('#artifactPreviewSoloImage').evaluate((image) => image.naturalWidth)).toBeGreaterThan(0);
  await expectNoHorizontalOverflow(page);
  await page.evaluate(() => window.scrollTo(0, 0));
  await page.screenshot({ path: testInfo.outputPath(unified ? 'lux-unified-review.png' : 'lux-v6-review.png'), fullPage: true });
  await testInfo.attach('V6 photographic delivery with verified PNG preview', { path: testInfo.outputPath(unified ? 'lux-unified-review.png' : 'lux-v6-review.png'), contentType: 'image/png' });
  await page.goto(`/portal?view=review&job=${jobId}&artifact=${encodeURIComponent(`${prefix}depth-relative.tif`)}`);
  await expect(page.locator('#artifactSelectionTitle')).toContainText('depth-relative.tif');
  await expect(page.locator('#artifactCompareBtn')).toBeHidden();
  await expect(page.locator('#artifactPreviewSoloImage')).toHaveAttribute('src', artifactUrl('depth-preview.png'));
  await expect(page.locator('#downloadArtifactBtn')).toHaveAttribute('data-url', artifactUrl('depth-relative.tif'));
  await expect.poll(() => page.locator('#artifactPreviewSoloImage').evaluate((image) => image.naturalWidth)).toBeGreaterThan(0);
  expect(imageRequests).not.toContain(artifactUrl('delivery.tif'));
  expect(imageRequests).not.toContain(artifactUrl('depth-relative.tif'));
  expect(imageRequests).toContain(artifactUrl('preview.png'));
  expect(imageRequests).toContain(artifactUrl('depth-preview.png'));
});

}

for (const pipeline of ['lux-depth-v6', 'lux-depth']) {
const unified = pipeline === 'lux-depth';
test(`@portal-browser ${unified ? 'Unified' : 'V6'} controls remain usable at mobile width in dark mode`, async ({ page }, testInfo) => {
  await installHydratedPortalRoutes(page);
  await page.setViewportSize({ width: 390, height: 844 });
  await page.emulateMedia({ colorScheme: 'dark' });
  await gotoHydratedPortal(page, '/portal?view=build');
  await page.locator('#pipelineSelect').selectOption(pipeline);
  await page.locator('#buildStepTab3').click();
  await expect(page.locator('#v6InputColor')).toBeVisible();
  await page.locator('#v6ExposureStops').fill('0.5');
  await page.locator('#v6ExposureStops').blur();
  await page.locator('#v6ResourceLimits > summary').click();
  await expect(page.locator('#v6MemoryMib')).toBeVisible();
  await expectNoHorizontalOverflow(page);
  await expectNoWcagViolations(page, unified ? 'Unified mobile controls' : 'V6 mobile controls');
  await page.evaluate(() => window.scrollTo(0, 0));
  await page.screenshot({ path: testInfo.outputPath(unified ? 'lux-unified-mobile.png' : 'lux-v6-mobile.png'), fullPage: true });
  await testInfo.attach(unified ? 'Unified mobile controls' : 'V6 mobile controls', { path: testInfo.outputPath(unified ? 'lux-unified-mobile.png' : 'lux-v6-mobile.png'), contentType: 'image/png' });
});

}

test('@portal-browser Unified infer dispatches its current closed request and keeps grading fields out', async ({ page }, testInfo) => {
  const runtime = await installHydratedPortalRoutes(page, { keepEventStreamOpen: true });
  await gotoHydratedPortal(page, '/portal?view=build');
  await expect(page.locator('#pipelineSelect')).toHaveValue('lux-depth-v3');
  await page.locator('#pipelineSelect').selectOption('lux-depth');
  await page.locator('#buildStepTab3').click();
  await expect(page.locator('#unifiedWorkflow')).toHaveValue('process');
  await page.locator('#unifiedWorkflow').selectOption('infer');
  await expect(page.locator('#photographyV5Heading')).toHaveText('Lux Depth Unified inference');
  await expect(page.locator('#fieldsLuxV6')).toBeHidden();
  await page.locator('#v5InputColor').selectOption('srgb');
  await page.locator('#v5Strength').fill('0');
  await page.locator('#v5MaterialsManifest').fill('/inputs/materials.json');
  await page.locator('#v5CompanionsManifest').fill('/inputs/camera.json');
  await page.locator('#v5PreviewMaps').check();
  await page.locator('#v5CompanionsManifest').blur();
  await expectNoHorizontalOverflow(page);
  await expectNoWcagViolations(page, 'Unified inference controls');
  await page.screenshot({ path: testInfo.outputPath('lux-unified-infer-controls.png'), fullPage: true });
  await testInfo.attach('Lux Depth Unified inference controls', { path: testInfo.outputPath('lux-unified-infer-controls.png'), contentType: 'image/png' });
  await page.locator('#buildStepTab4').click();
  await expect(page.locator('#runJobBtn')).toBeEnabled();
  await expect(page.locator('#cliPreview')).toContainText('Managed Lux Depth Unified dispatch (infer)');
  await expect(page.locator('#expectedOutputsList')).toContainText('MaterialsV4 response evidence');
  await expect(page.locator('#expectedOutputsList')).not.toContainText('Draft PNG');
  await page.locator('#runJobBtn').click();
  await expect.poll(() => runtime.jobSubmissions).toBe(1);
  expect(runtime.submittedPayloads[0]).toEqual({ pipeline: 'lux-depth', args: {
    input_dir: './input_images', output_dir: './output/lux_depth', workflow: 'infer', model_key: 'da3-metric',
    input_color: 'srgb', device: 'cpu', precision: 'fp32', target_size: 518, refinement: 'guided_bilinear',
    strength: 0, clarity: 0, preview_maps: true, materials_manifest: '/inputs/materials.json', companions_manifest: '/inputs/camera.json'
  } });
  expect(runtime.previewPayloads.filter((payload) => payload.pipeline === 'lux-depth').at(-1)).toEqual(runtime.submittedPayloads[0]);
});

for (const [pipeline, workflow] of [['lux-depth-v5'], ['lux-depth-v6'], ['lux-depth', 'process'], ['lux-depth', 'infer']]) {
test(`@portal-browser ${pipeline} ${workflow || ''} color preparation requires an explicit untagged assumption and still blocks invalid profiles`, async ({ page }) => {
  const missingMetadata = 'This image has no color metadata. Choose Auto; assume sRGB when untagged only if that assumption is appropriate.';
  const assumptionWarning = '1 image lacks color metadata; sRGB was explicitly assumed during preparation.';
  const invalidProfile = 'The embedded ICC profile is invalid. Re-export this image with a valid color profile.';
  const taggedSummary = 'Color preparation: 1 image, 1 profile conversion, 0 sRGB assumptions.';
  const runtime = await installHydratedPortalRoutes(page, {
    keepEventStreamOpen: true,
    previewForPayload: ({ pipeline: selectedPipeline, args }) => {
      if (selectedPipeline === 'lux-depth-v3') return EMPTY_PREVIEW;
      if (args.input_dir === '/inputs/invalid-profile') return { ...EMPTY_PREVIEW, estimate_summary: { summary_label: taggedSummary }, field_errors: [{ field: 'input_color', code: 'input_color_unsupported_icc', message: invalidProfile }] };
      if (args.input_dir === '/inputs/tagged') return { ...EMPTY_PREVIEW, estimate_summary: { summary_label: taggedSummary } };
      return args.input_color === 'auto_assume_srgb'
        ? { ...EMPTY_PREVIEW, estimate_summary: { summary_label: taggedSummary }, field_warnings: [{ field: 'input_color', code: 'input_color_assumed_srgb', message: assumptionWarning }] }
        : { ...EMPTY_PREVIEW, field_errors: [{ field: 'input_color', code: 'input_color_ambiguous', message: missingMetadata }] };
    },
  });
  await gotoHydratedPortal(page, '/portal?view=build');
  await page.locator('#pipelineSelect').selectOption(pipeline);
  await page.locator('#buildStepTab3').click();
  if (workflow) await page.locator('#unifiedWorkflow').selectOption(workflow);
  const prefix = pipeline === 'lux-depth-v5' || workflow === 'infer' ? 'v5' : 'v6';
  const inputColor = page.locator(`#${prefix}InputColor`);
  await expect(inputColor).toHaveValue('auto');
  await expect(inputColor).toHaveAttribute('aria-describedby', `${prefix}InputColorGuidance`);
  await expect(page.locator(`#${prefix}InputColorGuidance`)).toContainText('convert supported tagged images to the linear sRGB working space');
  await page.locator('#buildStepTab4').click();
  await expect(page.locator('#runJobBtn')).toBeDisabled();
  await expect(page.locator('#nextBestActionDetail')).toHaveText(missingMetadata);
  await page.locator('#buildStepTab3').click();
  await inputColor.selectOption('auto_assume_srgb');
  await page.locator('#buildStepTab4').click();
  await expect(page.locator('#runJobBtn')).toBeEnabled();
  await expect(page.locator('#buildPreviewStatus')).toHaveText('Preview ready with warnings');
  await expect(page.locator('#nextBestActionDetail')).toHaveText(assumptionWarning);
  await page.reload();
  await expect(page.locator('body')).toHaveAttribute('data-bootstrap-status', 'ready');
  await expect(page.locator('#pipelineSelect')).toHaveValue(pipeline);
  await page.locator('#buildStepTab3').click();
  if (workflow) await expect(page.locator('#unifiedWorkflow')).toHaveValue(workflow);
  await expect(inputColor).toHaveValue('auto_assume_srgb');
  await page.locator('#buildStepTab2').click();
  await page.locator('#inputDir').fill('/inputs/invalid-profile');
  await page.locator('#inputDir').blur();
  await page.locator('#buildStepTab4').click();
  await expect(page.locator('#runJobBtn')).toBeDisabled();
  await expect(page.locator('#nextBestActionDetail')).toHaveText(invalidProfile);
  expect(runtime.jobSubmissions).toBe(0);
  await page.locator('#buildStepTab2').click();
  await page.locator('#inputDir').fill('/inputs/tagged');
  await page.locator('#inputDir').blur();
  await page.locator('#buildStepTab4').click();
  await expect(page.locator('#runJobBtn')).toBeEnabled();
  await expect(page.locator('#nextBestActionDetail')).toHaveText(taggedSummary);
  await page.locator('#buildStepTab2').click();
  await page.locator('#inputDir').fill('./input_images');
  await page.locator('#inputDir').blur();
  await page.locator('#buildStepTab4').click();
  await expect(page.locator('#runJobBtn')).toBeEnabled();
  await expect(page.locator('#nextBestActionDetail')).toHaveText(assumptionWarning);
  await page.locator('#runJobBtn').click();
  await expect.poll(() => runtime.jobSubmissions).toBe(1);
  expect(runtime.submittedPayloads[0]).toMatchObject({ pipeline, args: { input_color: 'auto_assume_srgb', ...(workflow ? { workflow } : {}) } });
  expect(runtime.previewPayloads.at(-1)).toEqual(runtime.submittedPayloads[0]);
});
}

test('@portal-browser Unified workflow drafts and profiles remain isolated from V5 and V6', async ({ page }) => {
  const runtime = await installHydratedPortalRoutes(page);
  await gotoHydratedPortal(page, '/portal?view=build');
  await page.locator('#pipelineSelect').selectOption('lux-depth');
  await page.locator('#buildStepTab3').click();
  await page.locator('#v6ExposureStops').fill('1.5');
  await page.locator('#v6ExposureStops').blur();
  await page.locator('#v6InputColor').selectOption('auto_assume_srgb');
  await page.locator('#unifiedWorkflow').selectOption('infer');
  await expect(page.locator('#v5InputColor')).toHaveValue('auto');
  await page.locator('#v5Strength').fill('0.7');
  await page.locator('#v5Strength').blur();
  await page.locator('#pipelineSelect').selectOption('lux-depth-v5');
  await expect(page.locator('#v5Strength')).toHaveValue('0.25');
  await expect(page.locator('#v5InputColor')).toHaveValue('auto');
  await expect(page.locator('#unifiedWorkflow')).toBeHidden();
  await page.locator('#pipelineSelect').selectOption('lux-depth-v6');
  await expect(page.locator('#v6ExposureStops')).toHaveValue('0');
  await expect(page.locator('#v6InputColor')).toHaveValue('auto');
  await page.locator('#pipelineSelect').selectOption('lux-depth');
  await expect(page.locator('#unifiedWorkflow')).toHaveValue('infer');
  await expect(page.locator('#v5Strength')).toHaveValue('0.7');
  await page.locator('#unifiedWorkflow').selectOption('process');
  await expect(page.locator('#v6ExposureStops')).toHaveValue('1.5');
  await expect(page.locator('#v6InputColor')).toHaveValue('auto_assume_srgb');
  await page.locator('#saveProfileBtn').click();
  await page.locator('#profileManagerName').fill('Unified workflows');
  await page.locator('[data-profile-action="save"]').click();
  await expect(page.locator('#profileSelect')).toHaveValue('Unified workflows');
  const saved = await page.evaluate((key) => JSON.parse(localStorage.getItem(key))['Unified workflows'], managedProfileStorageKey(runtime.actor));
  expect(saved.config.photographyUnified).toMatchObject({ workflow: 'process', process: { exposureStops: '1.5', inputColor: 'auto_assume_srgb' }, infer: { strength: '0.7', inputColor: 'auto' } });
  expect(saved.config.photographyV6.exposureStops).toBe(0);
  expect(saved.config.photography.strength).toBe(0.25);
  await page.locator('[data-profile-action="close"]').click();
  await page.reload();
  await expect(page.locator('body')).toHaveAttribute('data-bootstrap-status', 'ready');
  await expect(page.locator('#pipelineSelect')).toHaveValue('lux-depth');
  await page.locator('#buildStepTab3').click();
  await expect(page.locator('#v6ExposureStops')).toHaveValue('1.5');
  await expect(page.locator('#v6InputColor')).toHaveValue('auto_assume_srgb');
  await page.locator('#unifiedWorkflow').selectOption('infer');
  await expect(page.locator('#v5Strength')).toHaveValue('0.7');
  await expect(page.locator('#v5InputColor')).toHaveValue('auto');
});

test('@portal-browser Unified changed workflow cannot reuse the previous successful preview', async ({ page }) => {
  let releasePreview;
  const inferPreviewGate = new Promise((resolve) => { releasePreview = resolve; });
  const runtime = await installHydratedPortalRoutes(page, { inferPreviewGate });
  await gotoHydratedPortal(page, '/portal?view=build');
  await page.locator('#pipelineSelect').selectOption('lux-depth');
  await page.locator('#buildStepTab4').click();
  await expect(page.locator('#runJobBtn')).toBeEnabled();
  await page.locator('#buildStepTab3').click();
  await page.locator('#unifiedWorkflow').selectOption('infer');
  await page.locator('#buildStepTab4').click();
  await expect(page.locator('#runJobBtn')).toBeDisabled();
  await page.locator('[data-view-link="overview"]').click();
  await expect(page.locator('[data-capability-id="lux_depth_unified"]')).toHaveAttribute('data-capability-status', 'gated');
  expect(runtime.jobSubmissions).toBe(0);
  releasePreview();
  await expect(page.locator('[data-capability-id="lux_depth_unified"]')).toHaveAttribute('data-capability-status', 'enabled');
});

test('@portal-browser Unified unsupported backend preserves the draft and recovers only after a fresh preview', async ({ page }, testInfo) => {
  let backendUpdated = false;
  const runtime = await installHydratedPortalRoutes(page, {
    keepEventStreamOpen: true,
    previewHttpErrorForPayload: (payload) => payload.pipeline === 'lux-depth' && !backendUpdated ? {
      status: 400,
      payload: { schema: 'tp.orchestrator.error.v1', success: false, data: null,
        error: { code: 'INVALID_ARGUMENT', message: 'Traceback with private-server-token',
          details: { field: 'payload', reason: 'unsupported_pipeline' } } }
    } : null
  });
  await gotoHydratedPortal(page, '/portal?view=build');
  await page.locator('#pipelineSelect').selectOption('lux-depth');
  await page.locator('#buildStepTab3').click();
  await page.locator('#v6ExposureStops').fill('1.5');
  await page.locator('#v6ExposureStops').blur();
  await page.locator('#buildStepTab4').click();
  await expect(page.locator('#buildPreviewStatus')).toHaveText('Backend update required');
  await expect(page.locator('#nextBestActionLabel')).toHaveText('Backend update required');
  await expect(page.locator('#nextBestActionDetail')).toContainText('Update and restart the backend API and workers');
  await expect(page.locator('#nextBestActionDetail')).toContainText('then refresh the preview. Your draft is preserved.');
  await expect(page.locator('#preRunWarnings [data-tone="block"]')).toContainText('Backend update required');
  await expect(page.locator('#preRunWarnings')).not.toContainText('invalid_argument');
  await expect(page.locator('body')).not.toContainText('private-server-token');
  await expect(page.locator('#runJobBtn')).toBeDisabled();
  expect(runtime.jobSubmissions).toBe(0);
  const rejectedPayload = runtime.previewPayloads.filter((payload) => payload.pipeline === 'lux-depth').at(-1);
  expect(rejectedPayload.args).toMatchObject({ workflow: 'process', exposure_stops: 1.5 });
  await expectNoHorizontalOverflow(page);
  await page.evaluate(() => window.scrollTo(0, 0));
  await page.screenshot({ path: testInfo.outputPath('unified-backend-update-required.png'), fullPage: true });
  await testInfo.attach('Unified backend update required', { path: testInfo.outputPath('unified-backend-update-required.png'), contentType: 'image/png' });

  backendUpdated = true;
  const priorPreviewCount = runtime.previewPayloads.length;
  await page.reload();
  await expect(page.locator('#pipelineSelect')).toHaveValue('lux-depth');
  await page.locator('#buildStepTab3').click();
  await expect(page.locator('#unifiedWorkflow')).toHaveValue('process');
  await expect(page.locator('#v6ExposureStops')).toHaveValue('1.5');
  await page.locator('#buildStepTab4').click();
  await expect(page.locator('#runJobBtn')).toBeEnabled();
  await expect(page.locator('#buildPreviewStatus')).not.toHaveText('Backend update required');
  expect(runtime.previewPayloads.length).toBeGreaterThan(priorPreviewCount);
  expect(runtime.previewPayloads.at(-1)).toEqual(rejectedPayload);
  await page.evaluate(() => window.scrollTo(0, 0));
  await page.screenshot({ path: testInfo.outputPath('unified-backend-preview-recovered.png'), fullPage: true });
  await testInfo.attach('Unified current preview recovered', { path: testInfo.outputPath('unified-backend-preview-recovered.png'), contentType: 'image/png' });
  await page.locator('#runJobBtn').click();
  await expect.poll(() => runtime.jobSubmissions).toBe(1);
  expect(runtime.submittedPayloads[0]).toEqual(rejectedPayload);
});

for (const workflow of ['process', 'infer']) {
  test(`@portal-browser Unified ${workflow} requires managed server opt-in`, async ({ page }) => {
    const runtime = await installHydratedPortalRoutes(page, { photographyBlocked: true });
    await gotoHydratedPortal(page, '/portal?view=build');
    await page.locator('#pipelineSelect').selectOption('lux-depth');
    await page.locator('#buildStepTab3').click();
    await page.locator('#unifiedWorkflow').selectOption(workflow);
    await page.locator('#buildStepTab4').click();
    await expect(page.locator('#runJobBtn')).toBeDisabled();
    await expect(page.locator('#nextBestActionDetail')).toContainText('Managed Lux Depth Unified is not enabled');
    expect(runtime.jobSubmissions).toBe(0);
  });
}

test('@portal-browser Unified request imports select their workflow and reject unknown workflow values', async ({ page }) => {
  page.on('dialog', dialog => dialog.accept());
  const runtime = await installHydratedPortalRoutes(page, { previewForPayload: (payload) =>
    payload.pipeline === 'lux-depth' && !['process', 'infer'].includes(payload.args.workflow)
      ? { ...EMPTY_PREVIEW, field_errors: [{ field: 'workflow', code: 'invalid_argument', message: 'Choose process or infer.' }] }
      : EMPTY_PREVIEW
  });
  await gotoHydratedPortal(page, '/portal?view=build');
  const importRequest = async (args) => {
    await page.locator('#fileInput').setInputFiles({ name: 'unified.json', mimeType: 'application/json',
      buffer: Buffer.from(JSON.stringify({ pipeline: 'lux-depth', args })) });
  };
  await importRequest({ workflow: 'infer', input_dir: '/inputs/photos', output_dir: '/outputs/imported', strength: 0, preview_maps: true, materials_manifest: '/inputs/materials.json' });
  await expect(page.locator('#pipelineSelect')).toHaveValue('lux-depth');
  await page.locator('#buildStepTab3').click();
  await expect(page.locator('#unifiedWorkflow')).toHaveValue('infer');
  await expect(page.locator('#v5Strength')).toHaveValue('0');
  await expect(page.locator('#v5PreviewMaps')).toBeChecked();
  await expect(page.locator('#v5MaterialsManifest')).toHaveValue('/inputs/materials.json');
  await importRequest({ workflow: 'process', exposure_stops: 1.5, white_balance: [1.1, 1, 0.9], saturation: 0 });
  await expect(page.locator('#unifiedWorkflow')).toHaveValue('process');
  await expect(page.locator('#v6ExposureStops')).toHaveValue('1.5');
  await expect(page.locator('#v6WhiteBalanceB')).toHaveValue('0.9');
  await expect(page.locator('#v6Saturation')).toHaveValue('0');
  await page.locator('#unifiedWorkflow').selectOption('infer');
  await expect(page.locator('#v5MaterialsManifest')).toHaveValue('/inputs/materials.json');
  for (const workflow of ['unsupported', null]) {
    await importRequest({ workflow });
    await expect(page.locator('#unifiedWorkflow')).toHaveValue('');
    await expect(page.locator('#fieldsLuxV5')).toBeHidden();
    await expect(page.locator('#fieldsLuxV6')).toBeHidden();
    await page.locator('#buildStepTab4').click();
    await expect(page.locator('#runJobBtn')).toBeDisabled();
  }
  expect(runtime.jobSubmissions).toBe(0);
});

test('@portal-browser guided path recovery focuses the latest blocked field and preserves the draft', async ({ page }) => {
  let blockedField = 'output_dir';
  const messages = {
    output_dir: 'Choose an authorized output directory for this run.',
    input_dir: 'Choose an authorized source directory for this run.',
  };
  const runtime = await installHydratedPortalRoutes(page, {
    previewForPayload: () => ({
      ...EMPTY_PREVIEW,
      field_errors: [{ field: blockedField, code: 'invalid_argument', message: messages[blockedField] }],
    }),
  });
  await gotoHydratedPortal(page, '/portal?view=build');
  await page.locator('#buildStepTab2').click();
  const inputDir = '/tenant/input/guided-draft';
  const outputDir = '/tenant/output/guided-draft';
  await page.locator('#inputDir').fill(inputDir);
  await page.locator('#outputDir').fill(outputDir);
  await page.locator('#outputDir').blur();
  await expect(page.locator('#buildGuideDetail')).toContainText(messages.output_dir);
  await page.locator('#buildStepTab1').click();
  await expect(page.locator('[data-ui="build-guide"]')).toBeVisible();
  await page.locator('#buildGuideActionBtn').click();
  await expect(page.locator('#buildStepTab2')).toHaveAttribute('aria-current', 'step');
  await expect(page.locator('#outputDir')).toBeFocused();
  await expect(page.locator('#inputDir')).toHaveValue(inputDir);
  await expect(page.locator('#outputDir')).toHaveValue(outputDir);
  expect(runtime.jobSubmissions).toBe(0);

  blockedField = 'input_dir';
  const updatedOutputDir = `${outputDir}-updated`;
  await page.locator('#outputDir').fill(updatedOutputDir);
  await page.locator('#outputDir').blur();
  await expect(page.locator('#buildGuideDetail')).toContainText(messages.input_dir);
  await page.locator('#buildStepTab1').click();
  await page.locator('#buildGuideActionBtn').click();
  await expect(page.locator('#inputDir')).toBeFocused();
  await expect(page.locator('#inputDir')).toHaveValue(inputDir);
  await expect(page.locator('#outputDir')).toHaveValue(updatedOutputDir);
  expect(runtime.jobSubmissions).toBe(0);
});

test('@portal-browser guided unknown prerequisites open dispatch review without submitting', async ({ page }) => {
  const message = 'The configured runtime requires an operator review.';
  const runtime = await installHydratedPortalRoutes(page, {
    preview: {
      field_errors: [{ field: 'runtime', code: 'runtime_unavailable', message }],
    },
  });
  await gotoHydratedPortal(page, '/portal?view=build');
  await expect(page.locator('#buildGuideDetail')).toContainText(message);
  await page.locator('#buildGuideActionBtn').click();
  await expect(page.locator('#buildStepTab4')).toHaveAttribute('aria-current', 'step');
  await expect(page.locator('#buildStepTitle')).toBeFocused();
  await expect(page.locator('#runJobBtn')).toBeDisabled();
  expect(runtime.jobSubmissions).toBe(0);
});

test('@portal-browser Overview guidance opens a ready draft for review without launching it', async ({ page }, testInfo) => {
  await page.setViewportSize({ width: 1440, height: 1000 });
  await page.emulateMedia({ reducedMotion: 'reduce' });
  const runtime = await installHydratedPortalRoutes(page);
  await gotoHydratedPortal(page);
  await expect(page.locator('#heroReadinessLabel')).toContainText('Ready');
  await expect(page.locator('[data-ui="overview-guide"]')).toBeVisible();
  await page.locator('#overviewGuideActionBtn').click();
  await expect(page.locator('body')).toHaveAttribute('data-console-view', 'build');
  await expect(page.locator('#buildStepTab4')).toHaveAttribute('aria-current', 'step');
  await expect(page.locator('#runJobBtn')).toBeEnabled();
  await expect(page.locator('#runJobBtn')).toBeFocused();
  expect(runtime.jobSubmissions).toBe(0);
  await page.evaluate(() => window.scrollTo(0, 0));
  expect(await page.locator('#buildGuide .workspace-guide__copy').evaluate((el) => el.getBoundingClientRect().width)).toBeGreaterThan(140);
  await page.screenshot({ path: testInfo.outputPath('guided-workspace-desktop.png'), fullPage: false });
});

test('@portal-browser guided access distinguishes terminal recovery from pending authentication', async ({ page }) => {
  const runtime = await installHydratedPortalRoutes(page);
  let releaseBootstrap;
  const bootstrapGate = new Promise((resolve) => { releaseBootstrap = resolve; });
  let bootstrapRequests = 0;
  await page.route('**/portal/bootstrap', async (route) => {
    bootstrapRequests += 1;
    await bootstrapGate;
    await fulfillJson(route, { reason: 'config_failure' }, 503);
  });
  try {
    const response = await page.goto('/portal?view=build');
    expect(response?.status()).toBe(200);
    await expect(page.locator('body')).toHaveAttribute('data-bootstrap-status', 'pending');
    await expect(page.locator('#buildGuideTitle')).toHaveText('Confirming access');
    await expect(page.locator('[data-ui="build-guide"]')).toHaveAttribute('data-tone', 'info');
    await expect(page.locator('#buildGuideActionBtn')).toBeDisabled();
    releaseBootstrap();
    await expect(page.locator('body')).toHaveAttribute('data-bootstrap-status', 'unavailable');
    await expect(page.locator('#buildGuideTitle')).toHaveText('Recovery required');
    await expect(page.locator('#buildGuideDetail')).toContainText(/resolve.*configuration/i);
    await expect(page.locator('[data-ui="build-guide"]')).toHaveAttribute('data-tone', 'error');
    await expect(page.locator('#buildGuideActionBtn')).toBeDisabled();
    await expect(page.locator('#runJobBtn')).toBeDisabled();
    expect(bootstrapRequests).toBe(1);
    expect(runtime.jobSubmissions).toBe(0);
  } finally {
    releaseBootstrap();
  }
});

for (const guidanceView of ['build', 'overview']) {
test(`@portal-browser ${guidanceView} guided submission follows its live job and allows an unchanged draft to run again`, async ({ page }) => {
  const runtime = await installHydratedPortalRoutes(page);
  let releaseSubmission;
  const submissionGate = new Promise((resolve) => { releaseSubmission = resolve; });
  let submissionRequests = 0;
  await page.route('**/v1/jobs', async (route) => {
    if (route.request().method() === 'POST') {
      submissionRequests += 1;
      await submissionGate;
    }
    await route.fallback();
  });
  try {
    await gotoHydratedPortal(page, '/portal?view=build');
    await page.locator('#buildStepTab4').click();
    await expect(page.locator('#runJobBtn')).toBeEnabled();
    await page.locator('#runJobBtn').click();
    await expect.poll(() => submissionRequests).toBe(1);
    await expect(page.locator('#buildGuideTitle')).toHaveText('Submitting your run');
    await expect(page.locator('#buildGuideActionBtn')).toBeDisabled();
    await expect(page.locator('#runJobBtn')).toBeDisabled();
    expect(runtime.jobSubmissions).toBe(0);
    releaseSubmission();
    await expect(page.locator('#runJobBtn')).toHaveText('Open Live Job');
    await expect(page.locator('#buildGuideTitle')).toHaveText('Your run has been submitted');
    await expect(page.locator('#buildGuideActionBtn')).toHaveText('Follow this run');
    await expect(page.locator('#buildGuideActionBtn')).toBeEnabled();
    expect(runtime.jobSubmissions).toBe(1);
    const submittedPayload = runtime.submittedPayloads[0];
    if (guidanceView === 'overview') await page.locator('[data-view-link="overview"]').click();
    await page.locator(`#${guidanceView}GuideActionBtn`).click();
    await expect(page).toHaveURL(/view=operate.*job=job-dispatched|job=job-dispatched.*view=operate/);
    await expect(page.locator('#operateViewTitle')).toBeFocused();
    await expect(page.locator('[data-ui="queue-row"][data-job-id="job-dispatched"]')).toBeVisible();
    expect(submissionRequests).toBe(1);
    expect(runtime.jobSubmissions).toBe(1);

    await page.locator('[data-view-link="build"]').click();
    await expect(page.locator('#buildStepTab4')).toHaveAttribute('aria-current', 'step');
    await expect(page.locator('#buildGuideTitle')).toHaveText('Your draft is ready to review');
    await expect(page.locator('#runJobBtn')).toHaveText('Dispatch Job');
    await expect(page.locator('#runJobBtn')).toBeEnabled();
    await page.locator('#runJobBtn').click();
    await expect.poll(() => submissionRequests).toBe(2);
    await expect.poll(() => runtime.jobSubmissions).toBe(2);
    expect(runtime.submittedPayloads[1]).toEqual(submittedPayload);
    await expect(page.locator('#runJobBtn')).toHaveText('Open Live Job');
  } finally {
    releaseSubmission();
  }
});
}

test('@portal-browser guided photography help follows Paths and Outputs using a native disclosure', async ({ page }) => {
  const runtime = await installHydratedPortalRoutes(page);
  await gotoHydratedPortal(page, '/portal?view=build');
  await page.locator('#pipelineSelect').selectOption('lux-depth');
  await page.locator('#buildStepTab2').click();
  const help = page.locator('details#buildGuideHelp');
  const question = help.locator('summary#buildGuideQuestion');
  await expect(question).not.toHaveText('');
  const pathsQuestion = await question.textContent();
  await question.focus();
  await page.keyboard.press('Enter');
  await expect(help).toHaveJSProperty('open', true);
  await expect(page.locator('#buildGuideAnswer')).toBeVisible();
  await expect(page.locator('#buildGuideAnswer')).toContainText(/source|input|output|workspace/i);

  await page.locator('#buildStepTab3').click();
  await expect(question).not.toHaveText(pathsQuestion);
  if (!await help.evaluate((element) => element.open)) await question.click();
  await expect(page.locator('#buildGuideAnswer')).toContainText(/color|metadata|profile/i);
  await question.focus();
  await page.keyboard.press('Enter');
  await expect(help).toHaveJSProperty('open', false);
  expect(runtime.jobSubmissions).toBe(0);
});

test('@portal-browser guided prompts keep pending photography validation gated', async ({ page }) => {
  let releasePreview;
  const photographyPreviewGate = new Promise((resolve) => { releasePreview = resolve; });
  const runtime = await installHydratedPortalRoutes(page, { photographyPreviewGate });
  try {
    await gotoHydratedPortal(page, '/portal?view=build');
    await page.locator('#pipelineSelect').selectOption('lux-depth');
    await page.locator('#buildStepTab4').click();
    await expect(page.locator('#runJobBtn')).toBeDisabled();
    await expect(page.locator('[data-ui="build-guide"]')).not.toHaveAttribute('data-tone', 'success');
    await expect(page.locator('#buildGuideTitle')).toHaveText('Checking this draft');
    await page.locator('[data-view-link="overview"]').click();
    await expect(page.locator('#heroReadinessLabel')).toContainText('pending');
    await expect(page.locator('[data-ui="overview-guide"]')).not.toHaveAttribute('data-tone', 'success');
    await page.locator('#overviewGuideActionBtn').click();
    await expect(page.locator('body')).toHaveAttribute('data-console-view', 'build');
    await expect(page.locator('#runJobBtn')).toBeDisabled();
    expect(runtime.jobSubmissions).toBe(0);
  } finally {
    releasePreview();
  }
});

for (const theme of ['light', 'dark']) {
  test(`@portal-browser guided prompts remain accessible on a phone in ${theme} reduced-motion mode`, async ({ page }, testInfo) => {
    await page.setViewportSize({ width: 390, height: 844 });
    await page.emulateMedia({ reducedMotion: 'reduce' });
    const runtime = await installHydratedPortalRoutes(page, {
      preview: {
        field_errors: [{ field: 'output_dir', code: 'invalid_argument', message: 'Choose an authorized output directory.' }],
      },
    });
    await gotoHydratedPortal(page, '/portal?view=build');
    if (await page.locator('html').evaluate((element) => element.classList.contains('dark')) !== (theme === 'dark')) {
      await page.locator('#themeBtn').click();
    }
    await expect(page.locator('html')).toHaveClass(theme === 'dark' ? /dark/ : /light/);
    await expect(page.locator('body')).toHaveCSS('color', theme === 'dark' ? 'rgb(241, 245, 249)' : 'rgb(15, 23, 42)');
    const action = page.locator('[data-ui="build-guide-action"]');
    await expect(action).toBeVisible();
    await action.focus();
    await page.keyboard.press('Enter');
    await expect(page.locator('#outputDir')).toBeFocused();
    await page.locator('#buildGuideQuestion').click();
    await expect(page.locator('#buildGuideAnswer')).toBeVisible();
    await expectNoHorizontalOverflow(page, `guided phone Build ${theme}`);
    await expectNoWcagViolations(page, `guided phone Build ${theme}`);
    if (theme === 'light') {
      await page.locator('[data-ui="build-guide"]').scrollIntoViewIfNeeded();
      await page.screenshot({ path: testInfo.outputPath('guided-workspace-phone.png'), fullPage: false });
    }
    await page.locator('[data-view-link="overview"]').click();
    await expect(page.locator('[data-ui="overview-guide"]')).toBeVisible();
    await expectNoHorizontalOverflow(page, `guided phone Overview ${theme}`);
    await expectNoWcagViolations(page, `guided phone Overview ${theme}`);
    expect(runtime.jobSubmissions).toBe(0);
  });
}

async function photographicFixturePng(width, height) {
  const { crc32, deflateSync } = await import("node:zlib");
  const chunk = (name, body) => {
    const type = Buffer.from(name);
    const length = Buffer.alloc(4); length.writeUInt32BE(body.length);
    const crc = Buffer.alloc(4); crc.writeUInt32BE(crc32(Buffer.concat([type, body])));
    return Buffer.concat([length, type, body, crc]);
  };
  const header = Buffer.alloc(13);
  header.writeUInt32BE(width, 0); header.writeUInt32BE(height, 4); header[8] = 8; header[9] = 2;
  const rows = Buffer.alloc((width * 3 + 1) * height, 128);
  for (let y = 0; y < height; y += 1) rows[y * (width * 3 + 1)] = 0;
  return Buffer.concat([Buffer.from([137, 80, 78, 71, 13, 10, 26, 10]), chunk("IHDR", header), chunk("IDAT", deflateSync(rows)), chunk("IEND", Buffer.alloc(0))]);
}

async function installPagedPhotographicStateRoutes(page, jobId, {
  sceneIds = ["input-0000", "input-0001"], labels = [], flatFilenames = false, workingMaster = false, nativeMaterials = false,
} = {}) {
  const base = `/v1/jobs/${jobId}/photographic-review`;
  const scenes = sceneIds.map((sceneId, index) => {
    const final = { role: "final", artifact_path: flatFilenames ? `${sceneId}.tif` : `${sceneId}/delivery.tif`,
      sha256: String(index + 1).repeat(64), width: 80, height: 60, bit_depth: 16, color_profile: "sRGB", intended_use: "Synthetic master" };
    if (nativeMaterials) {
      final.presentation_policy_sha256 = "b".repeat(64);
      final.presentation = { available_views: ["recorded", "clip_srgb"], policy: { stage: "display_referred" }, policy_sha256: final.presentation_policy_sha256 };
    }
    return { scene_id: sceneId, label: labels[index] || `Room ${index + 1}`, variants: [final, ...(workingMaster
      ? [{ ...final, role: "working_master", artifact_path: `${sceneId}/working-linear.tif`, sha256: "a".repeat(64), bit_depth: 32 }] : [])] };
  });
  const job = { id: jobId, pipeline: "lux-depth", state: "succeeded", progress: 100,
    created_at: "2026-10-25T01:00:00Z", finished_at: "2026-10-25T01:01:00Z", artifacts: { items: scenes.map((scene) => ({
      path: scene.variants[0].artifact_path, relative_path: scene.variants[0].artifact_path, name: "delivery.tif", media_kind: "image",
      artifact_type: "image", previewable: false, browser_previewable: false, content_type: "image/tiff", size_bytes: 4096,
      sha256: scene.variants[0].sha256, url: `/v1/jobs/${jobId}/artifacts/${scene.variants[0].artifact_path}`,
      display_hint: { role: "primary_preview", priority: 1200, label: `${scene.label} master` },
    })) } };
  const server = { scenes, committedVersion: 1, readVersion: 1, decisions: [], pageRequests: [], detailRequests: [], mutations: [], deliveries: [], decisionGate: null, unexpectedRequests: [] };
  if (nativeMaterials) Object.assign(server, { nativeMaterialsEnabled: true, revisions: [], revisionGate: null, previewReceiptChanges: null });
  const snapshots = new Map();
  const snapshot = () => ({ state_version: server.readVersion, catalogue_identity_sha256: server.readVersion.toString(16).padStart(64, "0"),
    decisions: server.readVersion >= server.committedVersion ? server.decisions.map((row) => ({ ...row })) : [],
    scenes: [...server.scenes], groups: [], presets: [{ schema: "tp.photo.export_preset.v1", name: "website", format: "jpeg",
      long_edge: 2560, jpeg_quality: 92, sharpen_amount: 0.2, intended_use: "Website delivery", render: "perceptual_srgb", shoulder: 0.8 }], scope: "human_review_required",
    native_display: "8bit_srgb_derivative_one_source_pixel_per_css_pixel",
    revision_constraints: { exposure_stops: [-1, 1], white_balance: [0.8, 1.25], saturation: [0.8, 1.2],
      ...(nativeMaterials ? { native_materials: { enabled: server.nativeMaterialsEnabled } } : {}) } });
  const png = await photographicFixturePng(80, 60);
  await installHydratedPortalRoutes(page, { jobs: [job], photographicPagedCatalogue: true, photographicRecordedPresentation: nativeMaterials });
  await page.route(`**${base}**`, async (route) => {
    const request = route.request(), url = new URL(request.url());
    if (request.method() === "GET" && url.pathname === `${base}/scenes`) {
      const current = snapshot();
      const filter = url.searchParams.get("status") || "all", sort = url.searchParams.get("sort") === "label" ? "label" : "scene_id";
      // UTF-8 byte order matches code-point order for these valid scalar strings.
      const filtered = current.scenes.filter((scene) => filter === "all"
        || (current.decisions.find((row) => row.scene_id === scene.scene_id)?.status || "unreviewed") === filter)
        .sort((left, right) => Buffer.compare(Buffer.from(left[sort]), Buffer.from(right[sort]))
          || Buffer.compare(Buffer.from(left.scene_id), Buffer.from(right.scene_id)));
      server.pageRequests.push(current.state_version); snapshots.set(current.catalogue_identity_sha256, current);
      await fulfillJson(route, { success: true, data: { ...current, schema: "tp.photo.scene_page.v1",
        scenes: filtered.map((scene) => ({ scene_id: scene.scene_id, label: scene.label,
          review_status: current.decisions.find((row) => row.scene_id === scene.scene_id)?.status || "unreviewed",
          recorded_decision: current.decisions.find((row) => row.scene_id === scene.scene_id) || null,
          source_validation: "not_checked", variant_count: scene.variants.length, variant_paths: scene.variants.map((row) => row.artifact_path),
          related_artifacts: [{ role: "master", artifact_path: scene.variants[0].artifact_path, sha256: scene.variants[0].sha256, size_bytes: 4096 }],
        })), total_scenes: current.scenes.length, total_filtered: filtered.length, limit: 8, filter, sort, next_cursor: null } });
      return;
    }
    if (request.method() === "GET" && url.pathname === `${base}/scene`) {
      server.detailRequests.push(url.searchParams.get("scene_id"));
      const current = snapshots.get(url.searchParams.get("catalogue_identity_sha256"));
      const scene = current?.scenes.find((row) => row.scene_id === url.searchParams.get("scene_id"));
      expect(scene).toBeTruthy();
      await fulfillJson(route, { success: true, data: { ...current, schema: "tp.photo.scene_detail.v1", scenes: [scene] } });
      return;
    }
    if (request.method() === "GET" && url.pathname === `${base}/render`) {
      const source = scenes.flatMap((scene) => scene.variants).find((variant) => variant.sha256 === url.searchParams.get("sha256"));
      await route.fulfill({ status: 200, contentType: "image/png", body: png, headers: {
        "Cache-Control": "no-store", "X-TP-Source-SHA256": url.searchParams.get("sha256"),
        "X-TP-Source-Identity-SHA256": url.searchParams.get("source_identity_sha256"),
        "X-TP-Presentation-View": url.searchParams.get("view") || "clip_srgb", "X-TP-Presentation-Policy-SHA256": source?.presentation_policy_sha256 || "none",
      } });
      return;
    }
    if (nativeMaterials && request.method() === "POST" && url.pathname === `${base}/revisions`) {
      const payload = request.postDataJSON();
      server.revisions.push({ payload, csrf: request.headers()["x-csrf-token"] });
      if (server.revisionGate) { const gate = server.revisionGate; server.revisionGate = null; await gate; }
      expect(payload.expected_version).toBe(server.committedVersion);
      const scene = scenes.find((item) => item.variants.some((variant) => variant.artifact_path === payload.artifact_path));
      const source = scene.variants.find((variant) => variant.artifact_path === payload.artifact_path);
      const revisionSha = "c".repeat(64);
      const receipt = {
        schema: "tp.photo.materials_revision.v1", processing_contract: "tp.photo.materials_revision_processing.v1",
        source_master_sha256: source.sha256, source_identity_sha256: source.source_identity_sha256 || source.sha256,
        source_bit_depth: source.bit_depth, width: source.width, height: source.height, output_bit_depth: 16,
        working_color: "linear_srgb", output_color: "display_encoded_srgb", precision_recovery: false,
        input_presentation_policy_sha256: source.presentation_policy_sha256, policy_sha256: "d".repeat(64),
        output_presentation: { schema: "tp.photo.revision_presentation.v1", stage: "display_referred" },
        review_status: "unreviewed", approval_transferred: false, recipe: payload.recipe,
        ...server.previewReceiptChanges,
      };
      if (payload.preview_only) {
        await fulfillJson(route, { success: true, data: { preview_data_url: `data:image/png;base64,${png.toString("base64")}`, receipt } });
        return;
      }
      source.role = "previous_revision";
      const outputPolicy = "e".repeat(64);
      const final = { ...source, role: "final", artifact_path: `revisions/native-${scene.scene_id}/master.tif`, sha256: revisionSha,
        bit_depth: 16, presentation_policy_sha256: outputPolicy,
        presentation: { ...source.presentation, policy_sha256: outputPolicy },
        diagnostics: ["materials-overlay.png", "materials-diagnostics.json", "materials-preview.png"].map((filename) => ({
          filename, sha256: "f".repeat(64), size_bytes: png.length, url: `${base}/files/native-${scene.scene_id}/${filename}`,
        })) };
      scene.variants.unshift(final);
      server.committedVersion += 1; server.readVersion = server.committedVersion;
      await fulfillJson(route, { success: true, data: { state_version: server.committedVersion,
        revision: { id: `native-${scene.scene_id}`, artifact_path: final.artifact_path, sha256: final.sha256,
          review_status: "unreviewed", receipt } } });
      return;
    }
    if (request.method() === "POST" && url.pathname === `${base}/decisions`) {
      const payload = request.postDataJSON(); server.mutations.push(payload);
      if (server.decisionGate) { const gate = server.decisionGate; server.decisionGate = null; await gate; }
      expect(payload.expected_version).toBe(server.committedVersion);
      const scene = scenes.find((row) => row.variants[0].artifact_path === payload.artifact_path);
      server.decisions = [...server.decisions.filter((row) => row.artifact_path !== payload.artifact_path),
        { ...payload, scene_id: scene.scene_id, label: scene.label, role: "final" }];
      server.committedVersion += 1;
      await fulfillJson(route, { success: true, data: { state_version: server.committedVersion } });
      return;
    }
    if (request.method() === "POST" && url.pathname === `${base}/delivery`) {
      const payload = request.postDataJSON(); server.deliveries.push(payload);
      expect(payload.expected_version).toBe(server.committedVersion);
      await fulfillJson(route, { success: true, data: { state_version: server.committedVersion,
        download_url: `${base}/files/remaining/approved.zip`, filename: "approved.zip", sha256: "9".repeat(64), size_bytes: 4096, inventory: [] } });
      return;
    }
    server.unexpectedRequests.push({ method: request.method(), pathname: url.pathname });
    await fulfillJson(route, { success: false, error: { message: "Unsupported paged photographic state fixture request." } }, 404);
  });
  return server;
}

test("@portal-browser native Materials editor previews and saves a separate unapproved SDR revision accessibly", async ({ page }, testInfo) => {
  const jobId = "job-native-materials-editor";
  const server = await installPagedPhotographicStateRoutes(page, jobId, { nativeMaterials: true });
  await gotoHydratedPortal(page, `/portal?view=review&job=${jobId}`);
  const mode = page.getByRole("combobox", { name: "Revision mode", exact: true });
  const preview = page.locator('[data-ui="photographic-preview-revision"]');
  const commit = page.locator('[data-ui="photographic-create-revision"]');
  await expect(mode).toBeVisible();
  await expect(mode.locator('option[value="native"]')).toHaveText("Native Materials · 8/16-bit display SDR");
  await mode.selectOption("native");
  await expect(page.locator('[data-ui="photographic-revision-exposure"]')).toBeDisabled();
  await expect(page.locator('[data-ui="photographic-reference"]')).toBeDisabled();
  await page.getByRole("button", { name: "Add local material region", exact: true }).click();
  const label = page.getByRole("combobox", { name: "Material", exact: true });
  await label.selectOption("glass");
  await page.getByRole("spinbutton", { name: "Material strength", exact: true }).fill("0.02");
  await expect(page.locator('[data-ui="photographic-materials-diagnostics"] a')).toHaveCount(0);
  await expect(commit).toBeDisabled();
  let releasePreview;
  server.revisionGate = new Promise((resolve) => { releasePreview = resolve; });
  const response = page.waitForResponse((candidate) => candidate.url().endsWith("/revisions") && candidate.request().method() === "POST");
  try {
    await preview.click();
    await expect.poll(() => server.revisions.length).toBe(1);
    await expect(mode).toBeDisabled();
    await expect(label).toBeDisabled();
    await expect(page.locator('[data-ui="photographic-scene-next"]')).toBeDisabled();
  } finally {
    releasePreview();
  }
  const rendered = (await (await response).json()).data;
  expect(rendered.receipt).toMatchObject({ schema: "tp.photo.materials_revision.v1",
    processing_contract: "tp.photo.materials_revision_processing.v1", output_bit_depth: 16,
    source_master_sha256: "1".repeat(64), source_identity_sha256: "1".repeat(64),
    input_presentation_policy_sha256: "b".repeat(64), review_status: "unreviewed", approval_transferred: false });
  await expect(page.locator('[data-ui="photographic-variant-preview"]')).toBeVisible();
  await expect(commit).toBeEnabled();
  expect(server.revisions[0]).toEqual({ csrf: "hydrated-ux-csrf", payload: {
    artifact_path: "input-0000/delivery.tif", sha256: "1".repeat(64), source_identity_sha256: "1".repeat(64),
    scene_id: "input-0000", expected_version: 1, preview_only: true, presentation_policy_sha256: "b".repeat(64), reference_sha256: null,
    recipe: { schema: "tp.photo.materials_recipe.v1", input_stage: "display_referred",
      regions: [{ id: "region-1", label: "glass", region: [0.25, 0.25, 0.75, 0.75], strength: 0.02 }] },
  } });
  await expectNoHorizontalOverflow(page, "Native Materials editor");
  await expect(page.locator('[data-ui="photographic-primary-viewport"]')).toHaveAttribute("role", "group");
  await expect(page.locator('[data-ui="photographic-comparison-viewport"]')).toHaveAttribute("role", "group");
  await expectNoWcagViolations(page, "Native Materials editor");
  await commit.click();
  const revisionPath = "revisions/native-input-0000/master.tif";
  await expect(page.locator('[data-ui="photographic-primary"]')).toHaveValue(revisionPath);
  await expect(page.locator('[data-ui="photographic-decision-status"]')).toContainText("Unreviewed");
  await expect(page.locator('[data-ui="photographic-primary-properties"]')).toContainText("16-bit");
  await expect(page.locator('[data-ui="photographic-materials-diagnostics"] a')).toHaveCount(3);
  await expect(page.getByRole("link", { name: "Matching photographic preview (PNG)", exact: true })).toHaveAttribute("href",
    `/v1/jobs/${jobId}/photographic-review/files/native-input-0000/materials-preview.png`);
  expect(server.revisions).toHaveLength(2);
  expect(server.revisions[1].payload).toEqual({ ...server.revisions[0].payload, preview_only: false });
  expect(server.decisions).toEqual([]);
  expect(server.scenes[0].variants.find((variant) => variant.artifact_path === "input-0000/delivery.tif")).toMatchObject({
    role: "previous_revision", sha256: "1".repeat(64), bit_depth: 16,
  });
  await page.reload();
  await expect(page.locator('[data-ui="photographic-primary"]')).toHaveValue(revisionPath);
  await expect(page.locator('[data-ui="photographic-decision-status"]')).toContainText("Unreviewed");
  await expect(page.locator('[data-ui="photographic-materials-diagnostics"] a')).toHaveCount(3);
  await page.locator('[data-ui="photographic-review"]').screenshot({ path: testInfo.outputPath("native-materials-editor-saved.png") });
});

test("@portal-browser native Materials editor rejects mismatched preview and retains native drafts through flag loss", async ({ page }) => {
  const jobId = "job-native-materials-flag-loss";
  const server = await installPagedPhotographicStateRoutes(page, jobId, { nativeMaterials: true });
  await gotoHydratedPortal(page, `/portal?view=review&job=${jobId}`);
  const mode = page.locator('[data-ui="photographic-native-materials"]');
  const exposure = page.locator('[data-ui="photographic-revision-exposure"]');
  const status = page.locator('[data-ui="photographic-review-status"]');
  const commit = page.locator('[data-ui="photographic-create-revision"]');
  await exposure.fill("-0.1");
  await mode.selectOption("native");
  await expect(mode).toHaveValue("legacy");
  await expect(exposure).toHaveValue("-0.1");
  await expect(status).toContainText("Clear global adjustments");
  await exposure.fill("0");
  await mode.selectOption("native");
  await page.locator('[data-ui="photographic-add-material"]').click();
  server.previewReceiptChanges = { source_identity_sha256: "9".repeat(64) };
  await page.locator('[data-ui="photographic-preview-revision"]').click();
  await expect(status).toContainText("preview identity or recipe could not be verified");
  await expect(commit).toBeDisabled();
  await expect(page.locator('[data-ui="photographic-variant-preview"]')).toBeHidden();
  server.nativeMaterialsEnabled = false;
  await page.locator('[data-ui="photographic-review-refresh"]').click();
  await expect(mode).toHaveValue("native");
  await expect(page.locator('[data-ui="photographic-material-label"]')).toHaveValue("stone");
  await expect(page.locator('[data-ui="photographic-preview-revision"]')).toBeDisabled();
  await expect(page.locator('[data-ui="photographic-native-materials-help"]')).toContainText("Native intent is retained");
  await page.locator('[data-ui="photographic-scene-next"]').click();
  await expect(page.locator('[data-ui="photographic-discard-navigation"]')).toBeVisible();
  await expect(mode).toHaveValue("native");
  await page.locator('[data-ui="photographic-discard-navigation"]').click();
  await expect(page.locator('[data-ui="photographic-scene"]')).toHaveValue("input-0001");
  await expect(mode).toBeHidden();
  expect(server.revisions).toHaveLength(1);
  expect(server.revisions[0].payload.recipe.schema).toBe("tp.photo.materials_recipe.v1");
  expect(server.mutations).toEqual([]);
  expect(server.unexpectedRequests).toEqual([]);
});

test("@portal-browser photographic paged catalogue traverses fifty scenes and preserves scoped keyboard and mobile review", async ({ page }, testInfo) => {
  test.setTimeout(90_000);
  const jobId = "job-photographic-paged-catalogue";
  const base = `/v1/jobs/${jobId}/photographic-review`;
  const catalogueIdentity = "c".repeat(64);
  const scenes = Array.from({ length: 50 }, (_, index) => {
    const sceneId = `input-${String(index).padStart(4, "0")}`;
    const final = { role: "final", artifact_path: `${sceneId}/delivery.tif`, sha256: (index + 1).toString(16).padStart(64, "0"),
      width: 8000, height: 5000, bit_depth: 16, color_profile: "sRGB", intended_use: "Photographic master" };
    const original = { ...final, role: "original", artifact_path: `original/${sceneId}.tif`, sha256: (index + 101).toString(16).padStart(64, "0") };
    return { scene_id: sceneId, label: `Room ${String(index + 1).padStart(2, "0")}`, variants: [final, original] };
  });
  const decisions = scenes.filter((_scene, index) => index % 3 !== 0).map((scene) => ({
    scene_id: scene.scene_id, label: scene.label, role: "final", artifact_path: scene.variants[0].artifact_path,
    sha256: scene.variants[0].sha256, source_identity_sha256: scene.variants[0].sha256,
    status: Number(scene.scene_id.slice(-4)) % 3 === 1 ? "approved" : "needs_revision", note: "",
    actor: { display_name: "Recorded reviewer" }, created_at: 1792886400,
  }));
  const publicState = { state_version: 4, groups: [], scope: "human_review_required",
    native_display: "8bit_srgb_derivative_one_source_pixel_per_css_pixel",
    revision_constraints: { exposure_stops: [-1, 1], white_balance: [0.8, 1.25], saturation: [0.8, 1.2] },
    presets: [{ schema: "tp.photo.export_preset.v1", name: "website", format: "jpeg", long_edge: 2560,
      jpeg_quality: 92, sharpen_amount: 0.2, intended_use: "Website delivery", render: "perceptual_srgb", shoulder: 0.8 }] };
  const summary = (scene) => ({ scene_id: scene.scene_id, label: scene.label,
    review_status: decisions.find((decision) => decision.scene_id === scene.scene_id)?.status || "unreviewed",
    recorded_decision: decisions.find((decision) => decision.scene_id === scene.scene_id) || null,
    source_validation: "not_checked", variant_count: scene.variants.length, variant_paths: scene.variants.map((variant) => variant.artifact_path), related_artifacts: [
      { role: "master", artifact_path: scene.variants[0].artifact_path, sha256: scene.variants[0].sha256, size_bytes: 4096 },
      { role: "depth", artifact_path: `${scene.scene_id}/depth.npy`, sha256: null, size_bytes: null },
      { role: "evidence", artifact_path: `${scene.scene_id}/quality.json`, sha256: null, size_bytes: null },
    ] });
  const artifacts = scenes.map((scene) => ({ path: scene.variants[0].artifact_path, relative_path: scene.variants[0].artifact_path,
    name: "delivery.tif", media_kind: "image", artifact_type: "image", previewable: false, browser_previewable: false,
    content_type: "image/tiff", size_bytes: 4096, sha256: scene.variants[0].sha256,
    url: `/v1/jobs/${jobId}/artifacts/${scene.variants[0].artifact_path}`,
    display_hint: { role: "primary_preview", priority: 1200, label: `${scene.label} master` } }));
  const job = { id: jobId, pipeline: "lux-depth", state: "succeeded", progress: 100,
    created_at: "2026-10-25T01:00:00Z", finished_at: "2026-10-25T01:01:00Z", artifacts: { items: artifacts } };
  const pageRequests = [], detailRequests = [], imageRequests = [], unexpectedRequests = [];
  const pngs = new Map();
  let failNextDetail = false;
  let nextDetailGate = null;
  await installHydratedPortalRoutes(page, { jobs: [job], photographicPagedCatalogue: true });
  await page.emulateMedia({ colorScheme: "light", reducedMotion: "reduce" });
  await page.route(`**${base}**`, async (route) => {
    const request = route.request();
    const url = new URL(request.url());
    const params = url.searchParams;
    if (request.method() === "GET" && url.pathname === `${base}/scenes`) {
      pageRequests.push(Object.fromEntries(params));
      const filter = params.get("status") || "all", sort = params.get("sort") || "scene_id";
      const limit = Number(params.get("limit") || 8), offset = Number(params.get("cursor") || 0);
      const filtered = scenes.map(summary).filter((scene) => filter === "all" || scene.review_status === filter)
        .sort((left, right) => left[sort].localeCompare(right[sort]));
      await fulfillJson(route, { success: true, data: { ...publicState, schema: "tp.photo.scene_page.v1",
        catalogue_identity_sha256: catalogueIdentity, decisions, scenes: filtered.slice(offset, offset + limit),
        total_scenes: scenes.length, total_filtered: filtered.length, limit, filter, sort,
        next_cursor: offset + limit < filtered.length ? String(offset + limit) : null } });
      return;
    }
    if (request.method() === "GET" && url.pathname === `${base}/scene`) {
      detailRequests.push(Object.fromEntries(params));
      if (nextDetailGate) { const gate = nextDetailGate; nextDetailGate = null; await gate; }
      if (failNextDetail) {
        failNextDetail = false;
        await fulfillJson(route, { success: false, error: { code: "SCENE_UNAVAILABLE", message: "Injected scene detail unavailable." } }, 503);
        return;
      }
      const scene = scenes.find((item) => item.scene_id === params.get("scene_id"));
      expect(params.get("catalogue_identity_sha256")).toBe(catalogueIdentity);
      expect(scene).toBeTruthy();
      await fulfillJson(route, { success: true, data: { ...publicState, schema: "tp.photo.scene_detail.v1",
        catalogue_identity_sha256: catalogueIdentity, scenes: [scene],
        decisions: decisions.filter((decision) => decision.scene_id === scene.scene_id) } });
      return;
    }
    if (request.method() === "GET" && ["/render", "/native-crop"].some((suffix) => url.pathname === `${base}${suffix}`)) {
      imageRequests.push({ endpoint: url.pathname, ...Object.fromEntries(params) });
      const native = url.pathname.endsWith("/native-crop");
      const width = native ? Number(params.get("width")) : 320, height = native ? Number(params.get("height")) : 200;
      const geometry = `${width}x${height}`;
      if (!pngs.has(geometry)) pngs.set(geometry, await photographicFixturePng(width, height));
      await route.fulfill({ status: 200, contentType: "image/png", body: pngs.get(geometry), headers: {
        "Cache-Control": "no-store", "X-TP-Source-SHA256": params.get("sha256"),
        "X-TP-Source-Identity-SHA256": params.get("source_identity_sha256"),
        "X-TP-Presentation-View": params.get("view") || "clip_srgb", "X-TP-Presentation-Policy-SHA256": "none",
        "X-TP-Native-Width": String(width), "X-TP-Native-Height": String(height),
      } });
      return;
    }
    unexpectedRequests.push({ method: request.method(), pathname: url.pathname });
    await fulfillJson(route, { success: false, error: { message: "Unbounded or unsupported photographic fixture request." } }, 404);
  });
  await gotoHydratedPortal(page, `/portal?view=review&job=${jobId}`);
  const workbench = page.locator('[data-ui="photographic-review"]');
  const sceneSelect = page.locator('[data-ui="photographic-scene"]');
  const primary = page.locator('[data-ui="photographic-primary"]');
  const rail = page.locator("#artifactThumbnailRail");
  const previous = page.locator('[data-ui="photographic-scene-previous"]');
  const selectedCard = page.locator('[data-ui="photographic-contact-item"][aria-pressed="true"]');
  await expect(workbench).toBeVisible();
  await expect(primary).toHaveValue(scenes[0].variants[0].artifact_path);
  expect(detailRequests.map((request) => request.scene_id)).toEqual([scenes[0].scene_id]);
  expect(pageRequests[0]).toMatchObject({ limit: "8", status: "all", sort: "scene_id" });
  await expect(page.locator('[data-ui="photographic-contact-item"]')).toHaveCount(8);
  await expect(page.locator('[data-ui="photographic-contact-sheet"] img')).toHaveCount(0);
  await selectedCard.focus();
  for (let index = 1; index < scenes.length; index += 1) {
    await page.keyboard.press("ArrowRight");
    await expect(sceneSelect).toHaveValue(scenes[index].scene_id);
    await expect(selectedCard).toBeFocused();
    await expect(primary).toHaveValue(scenes[index].variants[0].artifact_path);
    expect(detailRequests.length).toBe(index + 1);
    expect(detailRequests.at(-1).scene_id).toBe(scenes[index].scene_id);
    await expect(rail.locator(`[data-artifact-path="${scenes[index].variants[0].artifact_path}"]`)).toHaveAttribute("aria-pressed", "true");
    expect(await page.locator('[data-ui="photographic-contact-item"]').count()).toBeLessThanOrEqual(8);
  }
  expect(pageRequests.length).toBe(7);
  expect(new Set(detailRequests.map((request) => request.scene_id)).size).toBe(50);
  expect(imageRequests.some((request) => request.max_edge === "256")).toBe(false);
  await expect(page.locator('[data-ui="photographic-page-status"]')).toContainText("50 of 50 photographs · page 7");
  await expect(page.locator('[data-ui="photographic-related-artifacts"]').first()).toContainText("depth.npy");
  let releaseDetail;
  nextDetailGate = new Promise((resolve) => { releaseDetail = resolve; });
  await previous.focus();
  await previous.press("ArrowLeft");
  await expect(previous).toBeDisabled();
  releaseDetail();
  await expect(sceneSelect).toHaveValue("input-0048");
  await expect(previous).toBeFocused();
  nextDetailGate = new Promise((resolve) => { releaseDetail = resolve; });
  await previous.press("ArrowRight");
  await expect(previous).toBeDisabled();
  const themeButton = page.locator("#themeBtn");
  await themeButton.focus();
  releaseDetail();
  await expect(sceneSelect).toHaveValue("input-0049");
  await expect(themeButton).toBeFocused();
  await selectedCard.focus();
  for (const [key, sceneId] of [["ArrowLeft", "input-0048"], ["ArrowLeft", "input-0047"], ["ArrowRight", "input-0048"], ["ArrowRight", "input-0049"]]) {
    await page.keyboard.press(key);
    await expect(sceneSelect).toHaveValue(sceneId);
    await expect(selectedCard).toBeFocused();
  }
  const note = page.locator('[data-ui="photographic-decision-note"]');
  await note.fill("Unsaved browser review note");
  await previous.click();
  await expect(sceneSelect).toHaveValue("input-0049");
  await expect(page.locator('[data-ui="photographic-discard-navigation"]')).toBeVisible();
  failNextDetail = true;
  await page.locator('[data-ui="photographic-discard-navigation"]').click();
  await expect(page.locator('[data-ui="photographic-review-status"]')).toContainText("Injected scene detail unavailable");
  await expect(note).toHaveValue("Unsaved browser review note");
  await previous.click();
  await page.locator('[data-ui="photographic-discard-navigation"]').click();
  await expect(sceneSelect).toHaveValue("input-0048");
  await expect(note).toHaveValue("");
  await rail.locator('[data-artifact-path="input-0016/delivery.tif"]').click();
  await expect(primary).toHaveValue("input-0016/delivery.tif");
  await expect(rail.locator('[data-artifact-path="input-0016/delivery.tif"]')).toHaveAttribute("aria-pressed", "true");
  await expect(page).toHaveURL(/artifact=input-0016%2Fdelivery\.tif/);
  const original = scenes[16].variants.find((variant) => variant.role === "original");
  await primary.focus();
  await primary.selectOption(original.artifact_path);
  await expect(primary).toHaveValue(original.artifact_path);
  await expect(primary).toBeFocused();
  await expect(rail.locator('[data-artifact-path="input-0016/delivery.tif"]')).toHaveAttribute("aria-pressed", "true");
  await expect(page).toHaveURL(/artifact=original%2Finput-0016\.tif/);
  const refreshedMasterLabel = "Room 17 master refreshed";
  artifacts[16].display_hint.label = refreshedMasterLabel;
  const jobsPoll = page.waitForResponse((response) => new URL(response.url()).pathname === "/v1/jobs" && response.request().method() === "GET");
  await page.evaluate(() => document.dispatchEvent(new Event("visibilitychange")));
  await jobsPoll;
  await expect(rail.locator('[data-artifact-path="input-0016/delivery.tif"]')).toContainText(refreshedMasterLabel);
  await expect(rail.locator('[data-artifact-path="input-0016/delivery.tif"]')).toHaveAttribute("aria-pressed", "true");
  await expect(primary).toHaveValue(original.artifact_path);
  await expect(page).toHaveURL(/artifact=original%2Finput-0016\.tif/);
  await page.locator('[data-ui="photographic-scene-filter"]').selectOption("unreviewed");
  await expect(primary).toHaveValue(original.artifact_path);
  await expect(page.locator('[data-ui="photographic-page-status"]')).toContainText("17 of 50 photographs");
  await page.locator('[data-ui="photographic-scene-sort"]').selectOption("label");
  await expect.poll(() => pageRequests.at(-1)).toMatchObject({ status: "unreviewed", sort: "label" });
  await page.locator('[data-ui="photographic-scene-filter"]').selectOption("all");
  await page.locator('[data-ui="photographic-comparison"]').selectOption("input-0016/delivery.tif");
  await page.locator('[data-ui="photographic-comparison-mode"]').selectOption("wipe");
  await page.locator('[data-ui="photographic-inspection"]').selectOption("native");
  await page.locator('[data-ui="photographic-crop-size"]').selectOption("256");
  for (const [axis, value] of [["x", "70"], ["y", "30"]]) {
    await page.locator(`[data-ui="photographic-crop-${axis}"]`).evaluate((control, nextValue) => {
      control.value = nextValue; control.dispatchEvent(new Event("change", { bubbles: true }));
    }, value);
  }
  await expect.poll(() => imageRequests.some((request) => request.endpoint.endsWith("/native-crop")
    && request.artifact_path === original.artifact_path && request.x === String(Math.round(original.width * 0.7 - 128))
    && request.y === String(Math.round(original.height * 0.3 - 128)) && request.width === "256")).toBe(true);
  await expectNoHorizontalOverflow(page, "Paged photographic review desktop");
  await expectNoWcagViolations(page, "Paged photographic review desktop");
  await workbench.screenshot({ path: testInfo.outputPath("photographic-paged-desktop.png") });
  await page.setViewportSize({ width: 390, height: 844 });
  await page.emulateMedia({ colorScheme: "dark", reducedMotion: "reduce" });
  await page.reload();
  await expect(workbench).toBeVisible();
  await expect(primary).toHaveValue(original.artifact_path);
  await expect(page).toHaveURL(/artifact=original%2Finput-0016\.tif/);
  await expect(page.locator("html")).toHaveClass(/dark/);
  await expect(page.locator('[data-ui="photographic-comparison-stage"]')).toHaveAttribute("data-mode", "wipe");
  await expect(page.locator('[data-ui="photographic-inspection"]')).toHaveValue("native");
  await expect(page.locator('[data-ui="photographic-crop-size"]')).toHaveValue("256");
  await expect(page.locator('[data-ui="photographic-crop-x"]')).toHaveValue("70");
  await expect(page.locator('[data-ui="photographic-crop-y"]')).toHaveValue("30");
  await expect.poll(() => page.locator('[data-ui="photographic-primary-image"]').evaluate((image) => [image.naturalWidth, image.naturalHeight])).toEqual([256, 256]);
  await expect(rail.locator('[data-artifact-path="input-0016/delivery.tif"]')).toHaveAttribute("aria-pressed", "true");
  await expectNoHorizontalOverflow(page, "Paged photographic review dark mobile");
  await expectNoWcagViolations(page, "Paged photographic review dark mobile");
  await workbench.screenshot({ path: testInfo.outputPath("photographic-paged-mobile-dark.png") });
  expect(unexpectedRequests).toEqual([]);
  await testInfo.attach("paged photographic request evidence", { contentType: "application/json", body: Buffer.from(JSON.stringify({
    fixture: "synthetic_fifty_scenes", pageRequests, detailRequests, imageRequests, unexpectedRequests,
  }, null, 2)) });
});

for (const scenario of [
  { name: "flat filename", slug: "flat", pipeline: "lux-depth", sceneId: "room_b_enhanced", finalPath: "room_b_enhanced.tif",
    originalPath: "original/room-b-source.tif", workingPath: "working/opaque-native/master.tif",
    distractorPaths: ["room_a_enhanced.tif"] },
  { name: "V6 retained source-v5", slug: "v6", pipeline: "lux-depth-v6", sceneId: "input-0000", finalPath: "v6/input-0000/delivery.tif",
    originalPath: "original/input-0000.tif", workingPath: "v6/input-0000/linear.tif",
    distractorPaths: ["source-v5/input-0000/enhanced.tif", "source-v5/input-0000/working-linear.tif"] },
]) {
  test(`@portal-browser photographic published rail identity survives absent variants, refresh and reload: ${scenario.name}`, async ({ page }) => {
    const jobId = `job-photographic-rail-${scenario.slug}`;
    const base = `/v1/jobs/${jobId}/photographic-review`;
    const catalogueIdentity = "c".repeat(64);
    const revisionPath = `review/revisions/${"e".repeat(64)}/master.tif`;
    const variant = (role, artifactPath, sha) => ({ role, artifact_path: artifactPath, sha256: sha.repeat(64),
      width: 80, height: 60, bit_depth: 16, color_profile: "sRGB", intended_use: "Synthetic photographic fixture" });
    // Retained source-v5 evidence is present in the job inventory, but the real
    // backend deliberately excludes it from the selected photograph's variants.
    const scene = { scene_id: scenario.sceneId, label: "Room B", variants: [
      variant("final", scenario.finalPath, "a"), variant("previous_revision", revisionPath, "b"),
      variant("working_master", scenario.workingPath, "d"), variant("original", scenario.originalPath, "f"),
    ] };
    const scenes = scenario.slug === "flat"
      ? [{ scene_id: "room_a_enhanced", label: "Room A", variants: [variant("final", scenario.distractorPaths[0], "1")] }, scene]
      : [scene];
    const artifactUrl = (artifactPath) => `/v1/jobs/${jobId}/artifacts/${artifactPath}`;
    const artifact = (artifactPath, priority, label, sha) => ({ path: artifactPath, relative_path: artifactPath,
      name: path.posix.basename(artifactPath), media_kind: "image", artifact_type: "image", previewable: false,
      browser_previewable: false, content_type: "image/tiff", size_bytes: 4096, sha256: sha.repeat(64),
      url: artifactUrl(artifactPath), display_hint: { role: "primary_preview", priority, label } });
    // Both fixtures rank another artifact above the published photograph. This
    // prevents an empty scene-ID fallback from passing through the default hero.
    const artifacts = [
      ...scenario.distractorPaths.map((artifactPath, index) => artifact(artifactPath, 1600 - index * 100, "Other retained output", "1")),
      artifact(scenario.workingPath, 1300, "Native working master", "d"),
      artifact(scenario.finalPath, 1200, "Published Room B master", "a"),
    ];
    const publishedArtifact = artifacts.at(-1);
    const job = { id: jobId, pipeline: scenario.pipeline, state: "succeeded", progress: 100,
      created_at: "2026-10-25T01:00:00Z", finished_at: "2026-10-25T01:01:00Z", artifacts: { items: artifacts } };
    const publicState = { state_version: 1, decisions: [], groups: [], presets: [], scope: "human_review_required",
      native_display: "8bit_srgb_derivative_one_source_pixel_per_css_pixel",
      revision_constraints: { exposure_stops: [-1, 1], white_balance: [0.8, 1.25], saturation: [0.8, 1.2] } };
    const unexpectedRequests = [];
    const png = await photographicFixturePng(80, 60);
    await installHydratedPortalRoutes(page, { jobs: [job], photographicPagedCatalogue: true });
    await page.route(`**${base}**`, async (route) => {
      const request = route.request();
      const url = new URL(request.url());
      if (request.method() === "GET" && url.pathname === `${base}/scenes`) {
        await fulfillJson(route, { success: true, data: { ...publicState, schema: "tp.photo.scene_page.v1",
          catalogue_identity_sha256: catalogueIdentity, scenes: scenes.map((item) => ({
            scene_id: item.scene_id, label: item.label, review_status: "unreviewed", recorded_decision: null,
            source_validation: "not_checked", variant_count: item.variants.length,
            variant_paths: item.variants.map((entry) => entry.artifact_path),
            related_artifacts: [{ role: "master", artifact_path: item.variants[0].artifact_path, sha256: item.variants[0].sha256, size_bytes: 4096 }],
          })), total_scenes: scenes.length, total_filtered: scenes.length, limit: 8, filter: "all", sort: "scene_id", next_cursor: null } });
        return;
      }
      if (request.method() === "GET" && url.pathname === `${base}/scene`) {
        expect(url.searchParams.get("catalogue_identity_sha256")).toBe(catalogueIdentity);
        const selectedScene = scenes.find((item) => item.scene_id === url.searchParams.get("scene_id"));
        expect(selectedScene).toBeTruthy();
        await fulfillJson(route, { success: true, data: { ...publicState, schema: "tp.photo.scene_detail.v1",
          catalogue_identity_sha256: catalogueIdentity, scenes: [selectedScene] } });
        return;
      }
      if (request.method() === "GET" && url.pathname === `${base}/render`) {
        await route.fulfill({ status: 200, contentType: "image/png", body: png, headers: {
          "Cache-Control": "no-store", "X-TP-Source-SHA256": url.searchParams.get("sha256"),
          "X-TP-Source-Identity-SHA256": url.searchParams.get("source_identity_sha256"),
          "X-TP-Presentation-View": url.searchParams.get("view") || "clip_srgb", "X-TP-Presentation-Policy-SHA256": "none",
        } });
        return;
      }
      unexpectedRequests.push({ method: request.method(), pathname: url.pathname });
      await fulfillJson(route, { success: false, error: { message: "Unsupported photographic rail fixture request." } }, 404);
    });
    await gotoHydratedPortal(page, `/portal?view=review&job=${jobId}&artifact=${encodeURIComponent(scenario.finalPath)}`);
    const primary = page.locator('[data-ui="photographic-primary"]');
    const rail = page.locator("#artifactThumbnailRail");
    const assertPublishedRail = async (selectedPath) => {
      await expect(primary).toHaveValue(selectedPath);
      await expect.poll(() => new URL(page.url()).searchParams.get("artifact")).toBe(selectedPath);
      await expect(rail.locator('[aria-pressed="true"]')).toHaveCount(1);
      await expect(rail.locator(`[data-artifact-path="${scenario.finalPath}"]`)).toHaveAttribute("aria-pressed", "true");
      await expect(page.locator("#artifactSelectionTitle")).toHaveText(scenario.finalPath);
      await expect(page.locator("#artifactSelectionMeta")).toContainText(publishedArtifact.display_hint.label);
      await expect(page.locator("#artifactMetadataCard")).toContainText(scenario.finalPath);
      await expect(page.locator("#downloadArtifactBtn")).toBeEnabled();
      await expect(page.locator("#downloadArtifactBtn")).toHaveAttribute("data-url", artifactUrl(scenario.finalPath));
      await expect(page.locator("#openArtifactBtn")).toHaveAttribute("data-url", artifactUrl(scenario.finalPath));
      await expect(page.locator("#copyArtifactPathBtn")).toHaveAttribute("data-path", scenario.finalPath);
      await expect(page.locator("#copyArtifactFingerprintBtn")).toHaveAttribute("data-fingerprint", "a".repeat(64));
    };
    await expect(page.locator('[data-ui="photographic-review"]')).toBeVisible();
    await assertPublishedRail(scenario.finalPath);
    for (const [role, selectedPath] of [["original", scenario.originalPath], ["saved revision", revisionPath]]) {
      await primary.selectOption(selectedPath);
      await expect(rail.locator(`[data-artifact-path="${selectedPath}"]`)).toHaveCount(0);
      await assertPublishedRail(selectedPath);
      publishedArtifact.display_hint.label = `Published Room B master refreshed with ${role}`;
      const jobsPoll = page.waitForResponse((response) => new URL(response.url()).pathname === "/v1/jobs" && response.request().method() === "GET");
      await page.evaluate(() => document.dispatchEvent(new Event("visibilitychange")));
      await jobsPoll;
      await assertPublishedRail(selectedPath);
      await page.reload();
      await assertPublishedRail(selectedPath);
    }
    expect(unexpectedRequests).toEqual([]);
  });
}

test("@portal-browser photographic Next unreviewed follows Unicode label order and wraps", async ({ page }) => {
  const jobId = "job-photographic-unicode-order";
  const server = await installPagedPhotographicStateRoutes(page, jobId, { labels: ["１ Kitchen", "🏠 Exterior"] });
  await gotoHydratedPortal(page, `/portal?view=review&job=${jobId}`);
  const scene = page.locator('[data-ui="photographic-scene"]');
  const primary = page.locator('[data-ui="photographic-primary"]');
  const nextUnreviewed = page.locator('[data-ui="photographic-next-unreviewed"]');
  await expect(primary).toHaveValue("input-0000/delivery.tif");
  await page.locator('[data-ui="photographic-scene-sort"]').selectOption("label");
  await expect(nextUnreviewed).toBeEnabled();
  await expect(page.locator('[data-ui="photographic-contact-item"]')).toHaveText([/１ Kitchen/, /🏠 Exterior/]);
  await nextUnreviewed.click();
  await expect(scene).toHaveValue("input-0001");
  await expect(primary).toHaveValue("input-0001/delivery.tif");
  await nextUnreviewed.click();
  await expect(scene).toHaveValue("input-0000");
  await expect(primary).toHaveValue("input-0000/delivery.tif");
  expect(server.mutations).toEqual([]);
  expect(server.unexpectedRequests).toEqual([]);
});

for (const [name, sceneId] of [["percent", "room_100%_enhanced"], ["colon", "room:west_enhanced"]]) {
test(`@portal-browser photographic literal ${name} filename preserves raw scene selection through refresh and reload`, async ({ page }) => {
  const jobId = `job-photographic-${name}-filename`;
  const artifactPath = `${sceneId}.tif`;
  const server = await installPagedPhotographicStateRoutes(page, jobId, { sceneIds: [sceneId], flatFilenames: true });
  await gotoHydratedPortal(page, `/portal?view=review&job=${jobId}&artifact=${encodeURIComponent(artifactPath)}`);
  const scene = page.locator('[data-ui="photographic-scene"]');
  const primary = page.locator('[data-ui="photographic-primary"]');
  const assertRawSelection = async () => {
    await expect(scene).toHaveValue(sceneId);
    await expect(primary).toHaveValue(artifactPath);
    await expect.poll(() => new URL(page.url()).searchParams.get("artifact")).toBe(artifactPath);
    await expect.poll(() => page.locator('[data-ui="photographic-primary-image"]').evaluate((image) => image.naturalWidth)).toBe(80);
  };
  await assertRawSelection();
  await page.locator('[data-ui="photographic-review-refresh"]').click();
  await expect(page.locator('[data-ui="photographic-review-status"]')).toContainText("Review refreshed.");
  await assertRawSelection();
  await page.reload();
  await assertRawSelection();
  expect(server.detailRequests).toEqual([sceneId, sceneId, sceneId]);
  expect(server.unexpectedRequests).toEqual([]);
});
}

test("@portal-browser photographic refresh retains removed native version drafts until explicit discard", async ({ page }) => {
  const jobId = "job-photographic-refresh-native-version";
  const server = await installPagedPhotographicStateRoutes(page, jobId, { workingMaster: true });
  await gotoHydratedPortal(page, `/portal?view=review&job=${jobId}`);
  const scene = page.locator('[data-ui="photographic-scene"]');
  const primary = page.locator('[data-ui="photographic-primary"]');
  const note = page.locator('[data-ui="photographic-decision-note"]');
  const exposure = page.locator('[data-ui="photographic-revision-exposure"]');
  const discard = page.locator('[data-ui="photographic-discard-navigation"]');
  const nativePath = "input-0000/working-linear.tif";
  await expect(primary).toHaveValue("input-0000/delivery.tif");
  await primary.selectOption(nativePath);
  await note.fill("Keep this draft attached to the native working version.");
  await exposure.fill("-0.2");
  server.scenes[0] = { ...server.scenes[0], variants: server.scenes[0].variants.filter((variant) => variant.role !== "working_master") };
  server.readVersion = 2;
  await page.locator('[data-ui="photographic-review-refresh"]').click();
  await expect(discard).toBeVisible();
  await expect(scene).toHaveValue("input-0000");
  await expect(primary).toHaveValue(nativePath);
  await expect(note).toHaveValue("Keep this draft attached to the native working version.");
  await expect(exposure).toHaveValue("-0.2");
  await expect.poll(() => new URL(page.url()).searchParams.get("artifact")).toBe(nativePath);
  await discard.click();
  await expect(scene).toHaveValue("input-0000");
  await expect(primary).toHaveValue("input-0000/delivery.tif");
  await expect(primary.locator(`option[value="${nativePath}"]`)).toHaveCount(0);
  await expect(note).toHaveValue("");
  await expect(exposure).toHaveValue("0");
  await expect(discard).toBeHidden();
  expect(server.mutations).toEqual([]);
  expect(server.unexpectedRequests).toEqual([]);
});

test("@portal-browser photographic refresh preserves disappearing scene drafts until explicit discard", async ({ page }) => {
  const jobId = "job-photographic-refresh-draft";
  const server = await installPagedPhotographicStateRoutes(page, jobId);
  await gotoHydratedPortal(page, `/portal?view=review&job=${jobId}`);
  const scene = page.locator('[data-ui="photographic-scene"]');
  const primary = page.locator('[data-ui="photographic-primary"]');
  const note = page.locator('[data-ui="photographic-decision-note"]');
  const exposure = page.locator('[data-ui="photographic-revision-exposure"]');
  const discard = page.locator('[data-ui="photographic-discard-navigation"]');
  await expect(primary).toHaveValue("input-0000/delivery.tif");
  await note.fill("Keep this unsaved note attached to Room 1.");
  await exposure.fill("-0.2");
  server.scenes = server.scenes.slice(1); server.readVersion = 2;
  await page.locator('[data-ui="photographic-review-refresh"]').click();
  await expect(discard).toBeVisible();
  await expect(scene).toHaveValue("input-0000");
  await expect(primary).toHaveValue("input-0000/delivery.tif");
  await expect(note).toHaveValue("Keep this unsaved note attached to Room 1.");
  await expect(exposure).toHaveValue("-0.2");
  await expect(page.locator("#downloadArtifactBtn")).toHaveAttribute("data-url", `/v1/jobs/${jobId}/artifacts/input-0000/delivery.tif`);
  await discard.click();
  await expect(scene).toHaveValue("input-0001");
  await expect(primary).toHaveValue("input-0001/delivery.tif");
  await expect(note).toHaveValue("");
  await expect(exposure).toHaveValue("0");
  await expect(discard).toBeHidden();
  await expect(page.locator('[data-ui="photographic-page-status"]')).toContainText("1 of 1 photographs");
  expect(server.mutations).toEqual([]);
  expect(server.unexpectedRequests).toEqual([]);
});

test("@portal-browser photographic refresh waits for mutation reconciliation and rejects older metadata", async ({ page }) => {
  const jobId = "job-photographic-refresh-version";
  const server = await installPagedPhotographicStateRoutes(page, jobId);
  await gotoHydratedPortal(page, `/portal?view=review&job=${jobId}`);
  const refresh = page.locator('[data-ui="photographic-review-refresh"]');
  const approve = page.locator('[data-ui="photographic-decision-approved"]');
  const previewRevision = page.locator('[data-ui="photographic-preview-revision"]');
  const createRevision = page.locator('[data-ui="photographic-create-revision"]');
  const deliver = page.locator('[data-ui="photographic-deliver-approved"]');
  const decision = page.locator('[data-ui="photographic-decision-status"]');
  const status = page.locator('[data-ui="photographic-review-status"]');
  await expect(page.locator('[data-ui="photographic-primary"]')).toHaveValue("input-0000/delivery.tif");
  await page.locator('[data-ui="photographic-preset"][value="website"]').check();
  await page.locator('[data-ui="photographic-property-name"]').fill("Synthetic refresh fixture");
  await expect(previewRevision).toBeEnabled();
  let releaseDecision;
  server.decisionGate = new Promise((resolve) => { releaseDecision = resolve; });
  await approve.click();
  await expect(approve).toBeDisabled();
  await expect(refresh).toBeDisabled();
  expect(server.pageRequests).toEqual([1]);
  releaseDecision();
  await expect(status).toHaveText("Change saved. Refresh review before continuing.");
  await expect(status).not.toContainText("Decision saved");
  await expect(decision).toContainText("Unreviewed");
  await expect(approve).toBeDisabled();
  await expect(previewRevision).toBeDisabled();
  await expect(createRevision).toBeDisabled();
  await expect(deliver).toBeDisabled();
  await expect(refresh).toBeEnabled();
  expect(server.mutations).toHaveLength(1);
  expect(server.mutations[0].expected_version).toBe(1);
  server.readVersion = 2;
  await refresh.click();
  await expect(decision).toContainText("Approved");
  await expect(approve).toBeEnabled();
  await expect(previewRevision).toBeEnabled();
  await expect(deliver).toBeEnabled();
  server.readVersion = 3;
  await page.locator('[data-ui="photographic-decision-needs_revision"]').click();
  await expect(decision).toContainText("Needs revision");
  expect(server.mutations).toHaveLength(2);
  expect(server.mutations[1].expected_version).toBe(2);
  expect(server.unexpectedRequests).toEqual([]);
});

test("@portal-browser photographic revoked delivery choice requires explicit exclusion before exporting the remaining approval", async ({ page }) => {
  const jobId = "job-photographic-revoked-delivery";
  const server = await installPagedPhotographicStateRoutes(page, jobId);
  await gotoHydratedPortal(page, `/portal?view=review&job=${jobId}`);
  const scene = page.locator('[data-ui="photographic-scene"]');
  const decision = page.locator('[data-ui="photographic-decision-status"]');
  const status = page.locator('[data-ui="photographic-review-status"]');
  const deliveryChoice = page.locator('[data-ui="photographic-delivery-version"]');
  const summary = page.locator('[data-ui="photographic-delivery-selection-summary"]');
  const deliver = page.locator('[data-ui="photographic-deliver-approved"]');
  await expect(page.locator('[data-ui="photographic-primary"]')).toHaveValue("input-0000/delivery.tif");
  await page.locator('[data-ui="photographic-preset"][value="website"]').check();
  await page.locator('[data-ui="photographic-property-name"]').fill("Explicit exclusion fixture");
  server.readVersion = 2;
  await page.locator('[data-ui="photographic-decision-approved"]').click();
  await expect(decision).toContainText("Approved");
  await scene.selectOption("input-0001");
  await expect(page.locator('[data-ui="photographic-primary"]')).toHaveValue("input-0001/delivery.tif");
  server.readVersion = 3;
  await page.locator('[data-ui="photographic-decision-approved"]').click();
  await expect(decision).toContainText("Approved");
  await expect(summary).toContainText("2 approved sources of 2");
  await expect(summary).toContainText("2 selected for revalidation");
  server.decisions = server.decisions.map((row) => row.scene_id === "input-0000" ? { ...row, status: "needs_revision" } : row);
  server.committedVersion = 4; server.readVersion = 4;
  await page.locator('[data-ui="photographic-review-refresh"]').click();
  await expect(summary).toContainText("1 approved source of 2");
  await expect(summary).toContainText("2 selected for revalidation");
  await deliver.click();
  await expect(status).toContainText("A selected delivery source is no longer approved or available. Your selection is retained");
  expect(server.deliveries).toEqual([]);
  await expect(summary).toContainText("2 selected for revalidation");
  await scene.selectOption("input-0000");
  await expect(decision).toContainText("Needs revision");
  await expect(deliveryChoice).toHaveValue("input-0000/delivery.tif");
  await expect(deliveryChoice.locator('option[value=""]')).toHaveText("Exclude from delivery");
  await deliveryChoice.selectOption("");
  await expect(summary).toContainText("1 approved source of 2");
  await expect(summary).toContainText("1 selected for revalidation");
  await deliver.click();
  await expect(page.locator('[data-ui="photographic-delivery-download"]')).toHaveAttribute("href", `/v1/jobs/${jobId}/photographic-review/files/remaining/approved.zip`);
  expect(server.deliveries).toHaveLength(1);
  expect(server.deliveries[0].approved_sources).toEqual([{ artifact_path: "input-0001/delivery.tif", sha256: "2".repeat(64), source_identity_sha256: "2".repeat(64) }]);
  expect(server.deliveries[0].approved_sha256).toEqual(["2".repeat(64)]);
  expect(server.mutations).toHaveLength(2);
  expect(server.unexpectedRequests).toEqual([]);
});

test("@portal-browser photographic native inspection, saved approval, revision and approved delivery use exact identities", async ({ page }) => {
  const jobId = "job-photographic-workbench";
  const base = `/v1/jobs/${jobId}/photographic-review`;
  const sha = "a".repeat(64);
  const originalSha = "b".repeat(64);
  const revisionSha = "c".repeat(64);
  const policySha = "e".repeat(64);
  const deliveryPath = "input-0000/delivery.tif";
  const artifact = { path: deliveryPath, relative_path: deliveryPath, name: "delivery.tif", media_kind: "image", artifact_type: "image", previewable: true,
    browser_previewable: false, content_type: "image/tiff", size_bytes: 4096, sha256: sha,
    url: `/v1/jobs/${jobId}/artifacts/${deliveryPath}`, preview_url: `/v1/jobs/${jobId}/artifacts/input-0000/preview.png`,
    display_hint: { role: "primary_preview", priority: 1200, label: "Photographic master" } };
  const job = { id: jobId, pipeline: "lux-depth", state: "succeeded", progress: 100, created_at: "2026-10-25T01:00:00Z", finished_at: "2026-10-25T01:01:00Z", artifacts: { items: [artifact] } };
  const variants = [
    { role: "final", artifact_path: deliveryPath, sha256: sha, width: 8000, height: 6000, bit_depth: 16, color_profile: "sRGB", intended_use: "Photographic master",
      presentation_policy_sha256: policySha, presentation: { available_views: ["recorded", "clip_srgb"], policy: { stage: "display_referred" }, policy_sha256: policySha } },
    { role: "original", artifact_path: "original/input-0000.tif", sha256: originalSha, width: 8000, height: 6000, bit_depth: 16, color_profile: "sRGB", intended_use: "Retained source" },
  ];
  const saved = [];
  const posted = [];
  const nativeRequests = [];
  let version = 0;
  await installHydratedPortalRoutes(page, { jobs: [job], photographicRecordedPresentation: true });
  await page.route(`**${base}**`, async (route) => {
    const request = route.request();
    const url = new URL(request.url());
    if (request.method() === "GET" && url.pathname === base) {
      await fulfillJson(route, { success: true, data: { schema: "tp.photographic_review.v1", state_version: version,
        scenes: [{ scene_id: "input-0000", label: "Living room", variants }], decisions: saved, groups: [],
        presets: [{ name: "website", format: "jpeg", long_edge: 2560, jpeg_quality: 92, sharpen_amount: 0.2, intended_use: "Website delivery" }] } });
      return;
    }
    if (url.pathname.endsWith("/render") || url.pathname.endsWith("/native-crop")) {
      const native = url.pathname.endsWith("/native-crop");
      const width = native ? Number(url.searchParams.get("width")) : 800;
      const height = native ? Number(url.searchParams.get("height")) : 600;
      if (native) nativeRequests.push(Object.fromEntries(url.searchParams));
      await route.fulfill({ status: 200, contentType: "image/png", body: await photographicFixturePng(width, height), headers: {
        "Cache-Control": "no-store", "X-TP-Source-SHA256": url.searchParams.get("sha256"),
        "X-TP-Presentation-View": url.searchParams.get("view") || "clip_srgb", "X-TP-Presentation-Policy-SHA256": variants.find((item) => item.sha256 === url.searchParams.get("sha256"))?.presentation_policy_sha256 || "none",
        "X-TP-Native-Width": String(width), "X-TP-Native-Height": String(height),
      } });
      return;
    }
    if (request.method() === "POST") {
      const payload = request.postDataJSON();
      posted.push({ pathname: url.pathname, payload, csrf: request.headers()["x-csrf-token"] });
      expect(payload.expected_version).toBe(version);
      if (url.pathname.endsWith("/decisions")) {
        saved.splice(0, saved.length, ...saved.filter((item) => item.sha256 !== payload.sha256), payload);
        version += 1;
        await fulfillJson(route, { success: true, data: { state_version: version } });
      } else if (url.pathname.endsWith("/revisions")) {
        if (payload.preview_only) await fulfillJson(route, { success: true, data: { preview_data_url: `data:image/png;base64,${(await photographicFixturePng(80, 60)).toString("base64")}`,
          receipt: { schema: "tp.photo.revision.v2", source_master_sha256: payload.sha256, width: 8000, height: 6000, output_bit_depth: 32,
            input_presentation_policy_sha256: payload.presentation_policy_sha256, output_presentation: { schema: "tp.photo.revision_presentation.v1", stage: "display_referred" },
            review_status: "unreviewed", approval_transferred: false, reference_sha256: payload.reference_sha256, recipe: payload.recipe } } });
        else {
          variants[0].role = "previous_revision";
          variants.unshift({ ...variants[0], role: "final", artifact_path: "review/revision-1/master.tif", sha256: revisionSha, bit_depth: 32,
            presentation_policy_sha256: "f".repeat(64) });
          version += 1;
          await fulfillJson(route, { success: true, data: { state_version: version } });
        }
      } else if (url.pathname.endsWith("/delivery")) {
        await fulfillJson(route, { success: true, data: { download_url: `${base}/files/opaque/Living-room-v1.zip`, filename: "Living-room-v1.zip", sha256: "d".repeat(64), size_bytes: 4096, inventory: [] } });
      } else await fulfillJson(route, { success: true, data: {} });
      return;
    }
    await fulfillJson(route, { success: false, error: { message: "unsupported fixture request" } }, 404);
  });
  await gotoHydratedPortal(page, `/portal?view=review&job=${jobId}`);
  const workbench = page.locator('[data-ui="photographic-review"]');
  await expect(workbench).toBeVisible();
  await expect(page.locator('[data-ui="photographic-primary-properties"]')).toContainText("8000 × 6000 px · 16-bit · sRGB");
  await expect(page.locator('[data-ui="photographic-resolution-status"]')).toContainText("Fit previews are reduced");
  await expect(page.locator('[data-ui="photographic-presentation"]')).toBeEnabled();
  await expect(page.locator('[data-ui="photographic-resolution-status"]')).toContainText("authoritative recorded presentation");
  await page.locator('[data-ui="photographic-inspection"]').selectOption("native");
  const image = page.locator('[data-ui="photographic-primary-image"]');
  await expect(image).toBeVisible();
  await expect.poll(() => nativeRequests.some((request) => request.sha256 === sha && request.view === "recorded")).toBe(true);
  await expect.poll(() => image.evaluate((node) => [node.naturalWidth, node.naturalHeight, getComputedStyle(node).width, getComputedStyle(node).height])).toEqual([512, 512, "512px", "512px"]);
  await page.locator('[data-ui="photographic-pan-right"]').click();
  await expect.poll(() => nativeRequests.some((request) => request.sha256 === sha && Number(request.x) > 3744)).toBe(true);
  await page.locator('[data-ui="photographic-comparison-mode"]').selectOption("wipe");
  await expect(page.locator('[data-ui="photographic-comparison-stage"]')).toHaveAttribute("data-mode", "wipe");
  await page.locator('[data-ui="photographic-comparison-mode"]').selectOption("blink");
  await page.locator('[data-ui="photographic-blink"]').click();
  await expect(page.locator('[data-ui="photographic-blink"]')).toHaveAttribute("aria-pressed", "true");
  await page.locator('[data-ui="photographic-blink"]').click();
  await page.locator('[data-ui="photographic-decision-note"]').fill("Native window edges and ceiling cove checked.");
  await page.locator('[data-ui="photographic-decision-approved"]').click();
  await expect(page.locator('[data-ui="photographic-decision-status"]')).toHaveText(`Approved · Reviewer not recorded · Date not recorded · exact SHA-256 ${sha}`);
  expect(posted.find((item) => item.pathname.endsWith("/decisions"))).toMatchObject({ csrf: "hydrated-ux-csrf", payload: { sha256: sha, artifact_path: deliveryPath, status: "approved" } });
  await page.reload();
  await expect(page.locator('[data-ui="photographic-decision-status"]')).toHaveText(`Approved · Reviewer not recorded · Date not recorded · exact SHA-256 ${sha}`);
  await page.locator('[data-ui="photographic-revision-exposure"]').fill("-0.1");
  await expect(page.locator('[data-ui="photographic-create-revision"]')).toBeDisabled();
  await page.locator('[data-ui="photographic-preview-revision"]').click();
  await expect(page.locator('[data-ui="photographic-variant-preview"]')).toBeVisible();
  await page.locator('[data-ui="photographic-create-revision"]').click();
  await expect(page.locator('[data-ui="photographic-primary"]')).toHaveValue("review/revision-1/master.tif");
  await expect(page.locator('[data-ui="photographic-decision-status"]')).toContainText("Unreviewed");
  await page.locator('[data-ui="photographic-decision-approved"]').click();
  await expect(page.locator('[data-ui="photographic-delivery-version"]')).toHaveValue("review/revision-1/master.tif");
  await page.locator('[data-ui="photographic-preset"]').check();
  await page.locator('[data-ui="photographic-property-name"]').fill("Seaview");
  await page.locator('[data-ui="photographic-deliver-approved"]').click();
  await expect(page.locator('[data-ui="photographic-delivery-download"]')).toHaveAttribute("href", `${base}/files/opaque/Living-room-v1.zip`);
  const delivery = posted.find((item) => item.pathname.endsWith("/delivery"));
  expect(delivery.payload).toMatchObject({ property_name: "Seaview", presets: ["website"], approved_sha256: [revisionSha],
    approved_sources: [{ artifact_path: "review/revision-1/master.tif", sha256: revisionSha, source_identity_sha256: revisionSha }] });
  await expectNoHorizontalOverflow(page, "Photographic review at desktop width");
  await expect(page.locator("#toastContainer .toast-active").last()).toHaveCSS("opacity", "1");
  await expectNoWcagViolations(page, "Photographic review");
  await page.evaluate(() => window.scrollTo(0, 0));
  await page.screenshot({ path: test.info().outputPath("photographic-review-desktop.png"), fullPage: true });
  await page.emulateMedia({ colorScheme: "dark" });
  await page.reload();
  await expect(page.locator('[data-ui="photographic-review"]')).toBeVisible();
  await page.setViewportSize({ width: 390, height: 844 });
  await expectNoHorizontalOverflow(page, "Photographic review at mobile width");
  await expect(page.locator("html")).toHaveClass(/dark/);
  await expect(page.locator("#selectedJobStateBadge")).toHaveCSS("color", "rgb(241, 245, 249)");
  await expect(page.locator(".photo-review-title")).toHaveCSS("color", "rgb(244, 246, 250)");
  await page.locator('[data-ui="photographic-review"]').scrollIntoViewIfNeeded();
  await page.locator('[data-ui="photographic-comparison-mode"]').selectOption("wipe");
  await expect(page.locator('[data-ui="photographic-comparison-stage"]')).toHaveAttribute("data-mode", "wipe");
  await expect(page.locator('[data-ui="photographic-primary-image"]')).toBeVisible();
  await expectNoWcagViolations(page, "Photographic review in dark mobile mode");
  await page.locator('[data-ui="photographic-review"]').screenshot({ path: test.info().outputPath("photographic-review-mobile-dark.png") });
});

test("@portal-browser photographic lost export response survives reload and recovers history without another POST", async ({ page }, testInfo) => {
  const jobId = "job-photographic-history-recovery";
  const base = `/v1/jobs/${jobId}/photographic-review`;
  const sourceSha = "a".repeat(64);
  const policySha = "b".repeat(64);
  const archiveSha = "c".repeat(64);
  const artifactPath = "input-0000/delivery.tif";
  const downloadUrl = `${base}/files/committed/recovered.zip`;
  const variant = { role: "final", artifact_path: artifactPath, sha256: sourceSha, source_identity_sha256: sourceSha,
    width: 800, height: 600, bit_depth: 16, color_profile: "sRGB", intended_use: "Synthetic preservation reference",
    presentation_policy_sha256: policySha,
    presentation: { available_views: ["recorded", "clip_srgb"], policy: { stage: "display_referred" }, policy_sha256: policySha } };
  const preset = { name: "website", format: "jpeg", intended_use: "Website delivery", long_edge: 1600,
    jpeg_quality: 92, sharpen_amount: 0, render: "perceptual_srgb", shoulder: 0.8 };
  const artifact = { path: artifactPath, relative_path: artifactPath, name: "delivery.tif", sha256: sourceSha,
    media_kind: "image", artifact_type: "image", content_type: "image/tiff", size_bytes: 4096, browser_previewable: false };
  const job = { id: jobId, pipeline: "lux-depth", state: "succeeded", progress: 100,
    created_at: "2026-10-26T01:00:00Z", artifacts: { items: [artifact] } };
  const requests = [];
  let version = 0;
  let approval = null;
  let frozenBody = null;
  let committed = null;
  let allowRecovery = false;
  await installHydratedPortalRoutes(page, { jobs: [job], photographicRecordedPresentation: true, photographicDeliveryHistory: true });
  await page.route(`**${base}**`, async (route) => {
    const request = route.request();
    const url = new URL(request.url());
    requests.push({ method: request.method(), path: url.pathname, correlation: url.searchParams.get("request_correlation_id") });
    if (request.method() === "GET" && url.pathname === base) {
      await fulfillJson(route, { success: true, data: { state_version: version,
        scenes: [{ scene_id: "input-0000", label: "Living room", variants: [variant] }],
        decisions: approval ? [approval] : [], groups: [], presets: [preset] } });
      return;
    }
    if (url.pathname.endsWith("/render")) {
      expect(url.searchParams.get("view")).toBe("recorded");
      await route.fulfill({ status: 200, contentType: "image/png", body: await photographicFixturePng(800, 600),
        headers: { "Cache-Control": "no-store", "X-TP-Source-SHA256": sourceSha, "X-TP-Source-Identity-SHA256": sourceSha,
          "X-TP-Presentation-View": "recorded", "X-TP-Presentation-Policy-SHA256": policySha,
          "X-TP-Native-Width": "800", "X-TP-Native-Height": "600" } });
      return;
    }
    if (url.pathname.endsWith("/decisions") && request.method() === "POST") {
      approval = request.postDataJSON();
      expect(approval.expected_version).toBe(0);
      expect(approval.inspection_presentation).toEqual({ view: "recorded", policy_sha256: policySha });
      version += 1;
      await fulfillJson(route, { success: true, data: { state_version: version } });
      return;
    }
    if (url.pathname.endsWith("/delivery") && request.method() === "POST") {
      if (frozenBody) {
        const nextBody = request.postDataJSON();
        expect(nextBody.expected_version).toBe(2);
        expect(nextBody.request_correlation_id).not.toBe(frozenBody.request_correlation_id);
        version += 1;
        await fulfillJson(route, { success: true, data: { state_version: version, filename: "next-explicit.zip",
          download_url: `${base}/files/next/next-explicit.zip`, sha256: archiveSha, size_bytes: 4096 } });
        return;
      }
      expect(frozenBody).toBeNull();
      frozenBody = request.postDataJSON();
      expect(request.headers()["x-csrf-token"]).toBe("hydrated-ux-csrf");
      expect(frozenBody.expected_version).toBe(1);
      expect(frozenBody.request_correlation_id).toMatch(/^[A-Za-z0-9._:-]{1,64}$/);
      committed = { id: "committed", created_at: 1, approval_version: frozenBody.expected_version,
        request_correlation_id: frozenBody.request_correlation_id, request_fingerprint_schema: "tp.photo.delivery_intent.v1",
        request_fingerprint_sha256: archiveSha,
        intent: { property_name: frozenBody.property_name,
          sources: frozenBody.approved_sources.map((source) => ({ ...source, presentation_policy_sha256: policySha })),
          scene_labels: frozenBody.scene_labels, presets: [{ schema: "tp.photo.export_preset.v1", ...preset }] },
        approval_at_creation: "recorded", current_recorded_approval: "approved", source_validation: "not_checked", file_validation: "not_checked",
        files: [{ filename: "recovered.zip", url: downloadUrl, sha256: archiveSha, size_bytes: 4096, content_type: "application/zip" }] };
      version += 1;
      // The fixture has committed exactly once. Drop its response and keep
      // history temporarily unavailable so reload must retain the frozen attempt.
      await route.abort("connectionfailed");
      return;
    }
    if (url.pathname.endsWith("/deliveries") && request.method() === "GET") {
      if (committed && !allowRecovery) {
        await fulfillJson(route, { success: false, error: { message: "History temporarily unavailable after response loss" } }, 503);
        return;
      }
      if (committed && url.searchParams.has("request_correlation_id")) expect(url.searchParams.get("request_correlation_id")).toBe(frozenBody.request_correlation_id);
      await fulfillJson(route, { success: true, data: { state_version: version, snapshot_count: committed ? 1 : 0,
        items: committed ? [committed] : [], next_cursor: null } });
      return;
    }
    await fulfillJson(route, { success: false, error: { message: "Unsupported recovery fixture request" } }, 404);
  });
  await gotoHydratedPortal(page, `/portal?view=review&job=${jobId}`);
  await expect(page.locator('[data-ui="photographic-presentation"]')).toHaveValue("recorded");
  await expect(page.locator('[data-ui="photographic-primary-image"]')).toBeVisible();
  await page.locator('[data-ui="photographic-decision-note"]').fill("Synthetic browser source approval; no human photographic acceptance.");
  await page.locator('[data-ui="photographic-decision-approved"]').click();
  await expect(page.locator('[data-ui="photographic-decision-status"]')).toContainText("Approved");
  await page.locator('[data-ui="photographic-preset"][value="website"]').check();
  await page.locator('[data-ui="photographic-property-name"]').fill("Recovery fixture");
  await page.locator('[data-ui="photographic-deliver-approved"]').click();
  await expect(page.locator('[data-ui="photographic-delivery-history-status"]')).toContainText("Original export outcome remains unknown");
  await expect(page.locator('[data-ui="photographic-deliver-approved"]')).toBeDisabled();
  const retained = await page.evaluate(() => JSON.parse(sessionStorage.getItem("tp.photo.delivery_recovery.v1")));
  expect(retained).toHaveLength(1);
  expect(retained[0].attempt.body).toEqual(frozenBody);
  expect(requests.filter((request) => request.method === "POST" && request.path.endsWith("/delivery"))).toHaveLength(1);

  allowRecovery = true;
  const beforeReload = requests.length;
  await page.reload();
  await expect(page.locator('[data-ui="photographic-delivery-history-status"]')).toContainText("Recovered the committed delivery for the original request. No export was retried.");
  await expect(page.locator('[data-ui="photographic-delivery-history-download"]')).toHaveAttribute("href", downloadUrl);
  expect(requests.slice(beforeReload).every((request) => request.method === "GET")).toBe(true);
  expect(requests.slice(beforeReload).some((request) => request.path.endsWith("/deliveries") && request.correlation === frozenBody.request_correlation_id)).toBe(true);
  expect(requests.filter((request) => request.method === "POST" && request.path.endsWith("/delivery"))).toHaveLength(1);
  expect(frozenBody.expected_version).toBe(1);
  expect(await page.evaluate(() => JSON.parse(sessionStorage.getItem("tp.photo.delivery_recovery.v1")))).toEqual([]);
  await page.locator('[data-ui="photographic-preset"][value="website"]').check();
  await page.locator('[data-ui="photographic-property-name"]').fill("Next explicit export");
  await page.locator('[data-ui="photographic-deliver-approved"]').click();
  await expect(page.locator('[data-ui="photographic-delivery-download"]')).toHaveAttribute("href", `${base}/files/next/next-explicit.zip`);
  expect(requests.filter((request) => request.method === "POST" && request.path.endsWith("/delivery"))).toHaveLength(2);
  expect(frozenBody.expected_version).toBe(1);
  await page.screenshot({ path: testInfo.outputPath("photographic-recovered-after-reload.png"), fullPage: true });
});

test("@portal-browser photographic catalogue timeout is visible and Refresh review recovers the selected job", async ({ page }) => {
  const jobId = "job-photographic-catalogue-deadline";
  const base = `/v1/jobs/${jobId}/photographic-review`;
  const sha = "a".repeat(64);
  const artifactPath = "input-0000/delivery.tif";
  const artifact = { path: artifactPath, relative_path: artifactPath, name: "delivery.tif", sha256: sha,
    media_kind: "image", artifact_type: "image", content_type: "image/tiff", size_bytes: 4096, browser_previewable: false };
  const job = { id: jobId, pipeline: "lux-depth", state: "succeeded", progress: 100,
    created_at: "2026-10-25T01:00:00Z", artifacts: { items: [artifact] } };
  const data = { state_version: 0, scenes: [{ scene_id: "input-0000", label: "Living room", variants: [{
    role: "final", artifact_path: artifactPath, sha256: sha, width: 8000, height: 6000,
    bit_depth: 16, color_profile: "sRGB", intended_use: "Photographic master",
  }] }], decisions: [], groups: [], presets: [] };
  let catalogueRequests = 0;
  let mutations = 0;
  await page.clock.install();
  await installHydratedPortalRoutes(page, { jobs: [job] });
  await page.route(`**${base}**`, async (route) => {
    if (route.request().method() === "POST") { mutations += 1; await route.abort(); return; }
    if (new URL(route.request().url()).pathname === base) {
      catalogueRequests += 1;
      if (catalogueRequests === 1) return; // Intentionally retain an unresponsive request until its client deadline.
      await fulfillJson(route, { success: true, data });
      return;
    }
    await route.fulfill({ status: 200, contentType: "image/png", body: await photographicFixturePng(80, 60),
      headers: { "X-TP-Source-SHA256": sha, "Cache-Control": "no-store" } });
  });
  await gotoHydratedPortal(page, `/portal?view=review&job=${jobId}`);
  const status = page.locator('[data-ui="photographic-review-status"]');
  await expect(status).toHaveText("Loading photographic review…");
  await page.clock.fastForward(43510);
  await expect(status).toHaveText("Loading photographic review…");
  await page.clock.fastForward(47000);
  await expect(status).toContainText("timed out. Refresh review");
  await expect(status).toHaveAttribute("data-tone", "error");
  await page.locator('[data-ui="photographic-review-refresh"]').click();
  await expect(status).toContainText("Review refreshed");
  await expect(status).toHaveAttribute("data-tone", "info");
  await expect(page.locator('[data-ui="photographic-primary"]')).toHaveValue(artifactPath);
  await expect(page).toHaveURL(new RegExp(`job=${jobId}`));
  expect(catalogueRequests).toBe(2);
  expect(mutations).toBe(0);
});

test("@portal-browser real photographic API preserves native identity through saved review, revision and verified ZIP download", async ({ page }, testInfo) => {
  const jobId = process.env.TP_REVIEW_REAL_HTTP_JOB_ID || "";
  test.skip(!jobId, "Run against the isolated real photographic-review fixture backend with TP_REVIEW_REAL_HTTP_JOB_ID set.");
  test.setTimeout(90000);
  const base = `/v1/jobs/${encodeURIComponent(jobId)}/photographic-review`;
  // Deliberately no page.route() or installHydratedPortalRoutes(): every API,
  // image and ZIP request traverses the managed frontdoor and real service.
  await gotoHydratedPortal(page, `/portal?view=review&job=${encodeURIComponent(jobId)}`);
  await expect(page.locator('[data-ui="photographic-review"]')).toBeVisible();
  const getState = () => page.evaluate(async (url) => {
    const response = await fetch(url, { credentials: "same-origin", headers: { Accept: "application/json" } });
    if (!response.ok) throw new Error(`Review HTTP ${response.status}`);
    return (await response.json()).data;
  }, base);
  const initial = await getState();
  const final = initial.scenes[0].variants.find((variant) => variant.role === "final");
  expect(final.bit_depth).toBe(16);
  await page.locator('[data-ui="photographic-inspection"]').selectOption("native");
  const native = page.locator('[data-ui="photographic-primary-image"]');
  await expect(native).toBeVisible();
  await expect.poll(() => native.evaluate((image) => [image.naturalWidth, image.naturalHeight, Number.parseFloat(getComputedStyle(image).width), Number.parseFloat(getComputedStyle(image).height)]))
    .toEqual([Math.min(final.width, 512), Math.min(final.height, 512), Math.min(final.width, 512), Math.min(final.height, 512)]);
  await expect(page.locator('[data-ui="photographic-primary-properties"]')).toContainText(final.sha256);
  await page.locator('[data-ui="photographic-coherence-details"] summary').click();
  await page.locator('[data-ui="photographic-measure-quality"]').click();
  await expect(page.locator('[data-ui="photographic-quality-results"]')).toContainText("spatial_v2");
  expect((await getState()).decisions).toHaveLength(0);
  await page.locator('[data-ui="photographic-lighting-group"]').fill("Daylight");
  await page.locator('[data-ui="photographic-reference"]').selectOption(final.source_identity_sha256 || final.sha256);
  await page.locator('[data-ui="photographic-save-reference"]').click();
  await expect(page.locator('[data-ui="photographic-review-status"]')).toContainText("Lighting reference saved");
  await page.locator('[data-ui="photographic-decision-note"]').fill("Synthetic browser acceptance: native geometry and source identity inspected.");
  await page.locator('[data-ui="photographic-decision-approved"]').click();
  const decisionStatus = page.locator('[data-ui="photographic-decision-status"]');
  const approval = new RegExp(`^Approved · api_key_operator · .+ · exact SHA-256 ${final.sha256}$`);
  await expect(decisionStatus).toHaveText(approval);
  await page.reload();
  await expect(decisionStatus).toHaveText(approval);
  const beforeRevision = await getState();
  expect(beforeRevision.groups[0].reference_sha256).toBe(final.source_identity_sha256 || final.sha256);
  await page.locator('[data-ui="photographic-revision-exposure"]').fill("-0.1");
  await page.locator('[data-ui="photographic-preview-revision"]').click();
  await expect(page.locator('[data-ui="photographic-variant-preview"]')).toBeVisible();
  expect((await getState()).state_version).toBe(beforeRevision.state_version);
  await page.locator('[data-ui="photographic-create-revision"]').click();
  await expect(page.locator('[data-ui="photographic-decision-status"]')).toContainText("Unreviewed");
  const revised = await getState();
  const revision = revised.scenes[0].variants.find((variant) => variant.role === "final");
  expect(revision.sha256).not.toBe(final.sha256);
  expect(revision.bit_depth).toBe(32);
  expect(revised.scenes[0].variants.find((variant) => variant.sha256 === final.sha256).role).toBe("previous_revision");
  await expect(page.locator('[data-ui="photographic-reference"]')).toHaveValue(final.source_identity_sha256 || final.sha256);
  await page.locator('[data-ui="photographic-decision-approved"]').click();
  await expect(page.locator('[data-ui="photographic-delivery-version"]')).toHaveValue(revision.artifact_path);
  await page.locator('[data-ui="photographic-preset"][value="photographic_master"]').check();
  await page.locator('[data-ui="photographic-preset"][value="website"]').check();
  await page.locator('[data-ui="photographic-property-name"]').fill("Synthetic Acceptance House");
  await page.locator('[data-ui="photographic-scene-delivery-label"]').fill("Living room");
  await page.locator('[data-ui="photographic-deliver-approved"]').click();
  const zipLink = page.locator('[data-ui="photographic-delivery-download"]');
  await expect(zipLink).toBeVisible();
  const downloadEvent = page.waitForEvent("download");
  await zipLink.click();
  const downloaded = await downloadEvent;
  const archivePath = testInfo.outputPath("synthetic-approved-set.zip");
  await downloaded.saveAs(archivePath);
  const archiveBytes = await readFile(archivePath);
  const { createHash } = await import("node:crypto");
  const archiveSha = createHash("sha256").update(archiveBytes).digest("hex");
  await expect(page.locator('[data-ui="photographic-delivery-result"]')).toContainText(archiveSha);
  const { execFileSync } = await import("node:child_process");
  const repoRoot = path.resolve(SPEC_DIR, "../../../..");
  const verified = JSON.parse(execFileSync(path.join(repoRoot, ".venv/bin/python"), ["-c", [
    "import hashlib,json,sys,zipfile",
    "with zipfile.ZipFile(sys.argv[1]) as z:",
    " assert z.testzip() is None",
    " names=z.namelist()",
    " assert any(n.endswith('/contact-sheet.jpg') for n in names)",
    " assert any(n.endswith('/inventory.json') for n in names)",
    " assert any('living-room' in n for n in names)",
    " approval=json.loads(z.read(next(n for n in names if n.endswith('/approval-record.json'))))",
    " assert [m['sha256'] for m in approval['masters']]==[sys.argv[2]]",
    " sums=z.read(next(n for n in names if n.endswith('/_package/SHA256SUMS.txt'))).decode().splitlines()",
    " for line in sums:",
    "  digest,name=line.split('  ',1)",
    "  assert hashlib.sha256(z.read(name)).hexdigest()==digest",
    " print(json.dumps({'members':len(names),'verified_sha256_members':len(sums),'approved_sha256':sys.argv[2]}))",
  ].join("\n"), archivePath, revision.sha256], { encoding: "utf8" }));
  expect(verified.members).toBeGreaterThanOrEqual(8);
  expect(verified.verified_sha256_members).toBe(verified.members - 1);
  const verificationPath = testInfo.outputPath("photographic-real-api-verification.json");
  await writeFile(verificationPath, JSON.stringify({ archive_sha256: archiveSha, source_identity_sha256: revision.source_identity_sha256 || revision.sha256, ...verified }, null, 2));
  await testInfo.attach("real photographic API and independently verified delivery", { path: verificationPath, contentType: "application/json" });
  await page.evaluate(() => window.scrollTo(0, 0));
  await page.screenshot({ path: testInfo.outputPath("photographic-real-api.png"), fullPage: true });
});

test("@portal-browser rate-limited job hydration preserves the Review deep link until recovery", async ({ page }) => {
  const jobId = "job-review-rate-limit";
  const artifactPath = "input-0000/delivery.tif";
  const job = { id: jobId, pipeline: "lux-depth", state: "succeeded", progress: 100,
    created_at: "2026-10-25T01:00:00Z", finished_at: "2026-10-25T01:01:00Z", artifacts: { items: [{
      name: "delivery.tif", path: artifactPath, relative_path: artifactPath, sha256: "a".repeat(64), media_kind: "image",
      content_type: "image/tiff", size_bytes: 1024, browser_previewable: false,
      url: `/v1/jobs/${jobId}/artifacts/${artifactPath}`,
    }] } };
  await installHydratedPortalRoutes(page, { jobs: [job] });
  let limited = true;
  await page.route(/\/v1\/jobs(?:\/job-review-rate-limit)?$/, async (route) => {
    if (!limited) { await route.fallback(); return; }
    await route.fulfill({ status: 429, headers: { ...jsonHeaders(), "Retry-After": "60" },
      body: JSON.stringify({ success: false, error: { code: "RATE_LIMITED", message: "fixture request budget" } }) });
  });
  await gotoHydratedPortal(page, `/portal?view=review&job=${jobId}&artifact=${encodeURIComponent(artifactPath)}`);
  await expect(page.locator("#artifactSelectionTitle")).toContainText("No artifact selected");
  await expect.poll(() => new URL(page.url()).searchParams.get("job")).toBe(jobId);
  expect(new URL(page.url()).searchParams.get("artifact")).toBe(artifactPath);
  limited = false;
  await page.reload();
  await expect(page.locator("#artifactSelectionTitle")).toContainText("delivery.tif");
  expect(new URL(page.url()).searchParams.get("job")).toBe(jobId);
  expect(new URL(page.url()).searchParams.get("artifact")).toBe(artifactPath);
});

test("@portal-browser direct-debug photographic thumbnails and clicked downloads preserve authenticated streaming and cancel stale access", async ({ page }) => {
  const jobId = "job-photo-direct-auth";
  const otherId = "job-photo-direct-other";
  const base = `/v1/jobs/${jobId}/photographic-review`;
  const sourceSha = "a".repeat(64);
  const fileSha = "b".repeat(64);
  const key = "frontdoor-browser-smoke"; // Public synthetic fixture credential only.
  const variant = { role: "final", artifact_path: "input-0000/delivery.tif", sha256: sourceSha,
    width: 800, height: 600, bit_depth: 16, color_profile: "sRGB", intended_use: "Photographic master" };
  const job = { id: jobId, pipeline: "lux-depth", state: "succeeded", progress: 100,
    created_at: "2026-10-25T01:00:00Z", finished_at: "2026-10-25T01:01:00Z", artifacts: { items: [{
      path: variant.artifact_path, name: "delivery.tif", sha256: sourceSha, media_kind: "image", browser_previewable: false,
      content_type: "image/tiff", size_bytes: 4096, url: `/v1/jobs/${jobId}/artifacts/${variant.artifact_path}`,
    }] } };
  await installHydratedPortalRoutes(page, { authMode: "direct_debug", jobs: [job, { ...job, id: otherId }] });
  await page.addInitScript(() => {
    window.__savedPhotoFiles = [];
    window.__photoDownloadAborts = 0;
    window.showSaveFilePicker = async ({ suggestedName }) => {
      if (window.__cancelPhotoPicker) throw new DOMException("Canceled by operator", "AbortError");
      const record = { filename: suggestedName, gesture: navigator.userActivation.isActive, chunks: [], closed: false };
      window.__savedPhotoFiles.push(record);
      return { createWritable: async () => new WritableStream({ write(chunk) { record.chunks.push(...chunk); }, close() { record.closed = true; } }) };
    };
    const originalFetch = window.fetch.bind(window);
    window.fetch = (input, init) => {
      if (String(input).includes("/photographic-review/files/")) init?.signal?.addEventListener("abort", () => { window.__photoDownloadAborts += 1; });
      return originalFetch(input, init);
    };
  });
  const binaryRequests = [];
  let holdDownload = false;
  let releaseDownload;
  const downloadGate = new Promise((resolve) => { releaseDownload = resolve; });
  await page.route("**/photographic-review**", async (route) => {
    const request = route.request();
    const url = new URL(request.url());
    if (request.headers()["x-api-key"] !== key || request.headers().authorization !== `Bearer ${key}`) {
      await fulfillJson(route, { success: false, error: { message: "fixture requires page-local authorization" } }, 401); return;
    }
    if (url.pathname.endsWith("/render")) {
      binaryRequests.push({ url: request.url(), headers: request.headers() });
      await route.fulfill({ status: 200, contentType: "image/png", body: await photographicFixturePng(256, 192),
        headers: { "X-TP-Source-SHA256": sourceSha } }); return;
    }
    if (url.pathname.includes("/files/")) {
      binaryRequests.push({ url: request.url(), headers: request.headers() });
      if (holdDownload) await downloadGate;
      await route.fulfill({ status: 200, body: "synthetic-file", contentType: "application/octet-stream",
        headers: { "X-TP-Artifact-SHA256": fileSha, "Content-Length": "14" } }).catch(() => {}); return;
    }
    if (url.pathname.endsWith("/delivery")) {
      await fulfillJson(route, { success: true, data: { download_url: `${base}/files/export/photos.zip`, filename: "photos.zip", sha256: fileSha, size_bytes: 14,
        files: [{ filename: "inventory.json", url: `${base}/files/export/inventory.json` }] } }); return;
    }
    await fulfillJson(route, { success: true, data: { state_version: 1, scenes: [{ scene_id: "input-0000", label: "Living room", variants: [variant] }],
      decisions: [{ ...variant, status: "approved" }], groups: [], presets: ["website"] } });
  });
  try {
    await gotoHydratedPortal(page, "/portal?view=build");
    await page.locator("#connectionDetails > summary").click();
    await page.locator("#apiKeyInput").fill(key);
    await page.locator("#apiKeyInput").press("Tab");
    await page.locator('[data-view-link="review"]').click();
    await expect(page.locator('[data-ui="photographic-review"]')).toBeVisible();
    await expect(page.locator('[data-ui="photographic-decision-status"]')).toContainText("Approved");
    const thumbnail = page.locator('[data-ui="photographic-contact-sheet"] img');
    await thumbnail.scrollIntoViewIfNeeded();
    await expect(thumbnail).toHaveAttribute("src", /^blob:/);
    await expect.poll(() => binaryRequests.some(({ url }) => new URL(url).searchParams.get("max_edge") === "256")).toBe(true);
    await page.locator('[data-ui="photographic-preset"]').check();
    await page.locator('[data-ui="photographic-deliver-approved"]').click();
    await page.locator('[data-ui="photographic-delivery-download"]').click();
    await expect.poll(() => page.evaluate(() => window.__savedPhotoFiles.map((file) => [file.filename, file.gesture, file.closed, new TextDecoder().decode(new Uint8Array(file.chunks))])))
      .toEqual([["photos.zip", true, true, "synthetic-file"]]);
    await page.locator('[data-ui="photographic-delivery-companion"]').click();
    await expect(page.locator('[data-ui="photographic-review-status"]')).toContainText("Saved inventory.json");
    const beforeCancel = binaryRequests.filter(({ url }) => url.includes("/files/")).length;
    await page.evaluate(() => { window.__cancelPhotoPicker = true; });
    await page.locator('[data-ui="photographic-delivery-download"]').click();
    await expect(page.locator('[data-ui="photographic-review-status"]')).toContainText("Download canceled");
    expect(binaryRequests.filter(({ url }) => url.includes("/files/"))).toHaveLength(beforeCancel);
    await page.evaluate(() => { window.__cancelPhotoPicker = false; });
    holdDownload = true;
    await page.locator('[data-ui="photographic-delivery-download"]').click();
    await expect.poll(() => binaryRequests.filter(({ url }) => url.includes("/files/")).length).toBe(beforeCancel + 1);
    await page.locator('[data-view-link="operate"]').click();
    await page.locator(`[data-job-id="${otherId}"][data-action="inspect-job"]`).click();
    await expect.poll(() => page.evaluate(() => window.__photoDownloadAborts)).toBeGreaterThan(0);
    expect(binaryRequests.every(({ url, headers }) => headers["x-api-key"] === key && !url.includes(key))).toBe(true);
    expect(await page.evaluate(() => [localStorage.getItem("tp_api_key"), sessionStorage.getItem("tp_api_key")])).toEqual([null, null]);
  } finally { releaseDownload(); }
});


test('@portal-browser UX05 Build keeps workflow values and usable fields across the desktop split', async ({ page }) => {
  await installHydratedPortalRoutes(page);
  await gotoHydratedPortal(page, '/portal?view=overview');
  await expect(page.locator('#resumeDraftBtn')).toHaveAccessibleName('Resume Build draft');
  await page.locator('#resumeDraftBtn').click();
  await expect(page.locator('body')).toHaveAttribute('data-console-view', 'build');
  await expect(page.locator('#pipelineSelect optgroup')).toHaveCount(2);
  await expect(page.locator('#pipelineSelect')).toHaveValue('lux-depth-v3');
  await expect(page.locator('#pipelineSelect option[value="lux-depth-v3"]')).toHaveText('Photo enhancement · Production V3');
  await expect(page.locator('#profileSelect')).toHaveAttribute('aria-describedby', 'profileStorageHint');
  for (const width of [1099, 1100, 1199, 1200]) {
    await page.setViewportSize({ width, height: 900 });
    await page.locator('#buildStepTab1').click();
    const geometry = await page.evaluate(() => {
      const profile = document.querySelector('#profile-shell').getBoundingClientRect();
      const parameters = document.querySelector('#parameters-shell').getBoundingClientRect();
      return { profile: { x: profile.x, right: profile.right, bottom: profile.bottom },
        parameters: { x: parameters.x, y: parameters.y, width: parameters.width } };
    });
    expect(geometry.parameters.width).toBeGreaterThan(360);
    if (width < 1200) expect(geometry.parameters.y).toBeGreaterThanOrEqual(geometry.profile.bottom - 1);
    else expect(geometry.parameters.x).toBeGreaterThanOrEqual(geometry.profile.right - 1);
    await expectNoHorizontalOverflow(page, `Build ${width}px split`);
  }
});

test('@portal-browser UX05 Review editing text remains 16px throughout mobile widths', async ({ page }) => {
  const jobId = 'job-ux05-mobile-review';
  await installPagedPhotographicStateRoutes(page, jobId);
  await gotoHydratedPortal(page, `/portal?view=review&job=${jobId}`);
  const note = page.locator('[data-ui="photographic-decision-note"]');
  await expect(note).toBeVisible();
  for (const width of [641, 700, 767]) {
    await page.setViewportSize({ width, height: 850 });
    const fields = await page.locator('.photo-review-input').evaluateAll(elements => elements.filter(element => element.checkVisibility())
      .map(element => ({ name: element.dataset.ui || element.getAttribute('aria-label'), fontSize: Number.parseFloat(getComputedStyle(element).fontSize) })));
    expect(fields.length).toBeGreaterThan(0);
    expect(fields.filter(field => field.fontSize < 16)).toEqual([]);
    await note.fill(`Retained note at ${width}px`);
    await expect(note).toHaveValue(`Retained note at ${width}px`);
    await expectNoHorizontalOverflow(page, `Review editing ${width}px`);
  }
});

test('@portal-browser UX05 legacy recovery actions stay reachable on short screens and resized text', async ({ page }) => {
  const { createPortalConfigState } = await import('../../portal-src/internal/state.js');
  await installHydratedPortalRoutes(page, { initialTransientDraft: {
    schema: 'tp.portal.transient_draft.v1', ownerKey: `managed:${DEFAULT_MANAGED_ACTOR.accessEmail.toLowerCase()}`,
    pipeline: 'lux-depth-v3', config: createPortalConfigState(), buildStep: 1, savedAt: Date.now(),
  } });
  await page.goto('/portal?view=build');
  const panel = page.locator('#legacyDraftRecoveryPanel');
  await expect(panel).toBeVisible();
  for (const size of [{ width: 667, height: 375 }, { width: 844, height: 390 }, { width: 320, height: 568 }]) {
    await page.setViewportSize(size);
    await expect(panel).toHaveCSS('overflow-y', 'auto');
    for (const id of ['claimLegacyDraftBtn', 'discardLegacyDraftBtn']) {
      const control = page.locator(`#${id}`);
      await control.focus();
      await control.scrollIntoViewIfNeeded();
      const box = await control.boundingBox();
      expect(box.y).toBeGreaterThanOrEqual(0);
      expect(box.y + box.height).toBeLessThanOrEqual(size.height + 1);
      await expect(control).toBeFocused();
    }
    await expectNoHorizontalOverflow(page, `Recovery ${size.width}x${size.height}`);
  }
  await page.locator('#legacyDraftRecoveryPanel p, #legacyDraftRecoveryPanel h2, #legacyDraftRecoveryPanel button').evaluateAll(elements => {
    for (const element of elements) { element.style.fontSize = `${Number.parseFloat(getComputedStyle(element).fontSize) * 2}px`; element.style.lineHeight = '1.5'; }
  });
  await page.locator('#claimLegacyDraftBtn').focus();
  await page.locator('#claimLegacyDraftBtn').scrollIntoViewIfNeeded();
  const box = await page.locator('#claimLegacyDraftBtn').boundingBox();
  expect(box.y + box.height).toBeLessThanOrEqual(569);
  await expect(page.locator('#legacyDraftRecoveryModal')).toBeVisible();
});


function loadedOperateJobs() {
  return [
    { id: 'job-b', pipeline: 'lux-depth-v3', state: 'succeeded', progress: 100, created_at: '2026-11-15T01:00:00Z', finished_at: '2026-11-15T01:01:00Z', logs_tail: ['selected first', 'selected second'], artifacts: { items: [] } },
    { id: 'job-c', pipeline: 'archive-gate-a', state: 'failed', progress: 20, created_at: '2026-11-15T02:00:00Z', finished_at: '2026-11-15T02:01:00Z', logs_tail: ['failed detail'], artifacts: { items: [] } },
    { id: 'job-a', pipeline: 'lux-depth-v3', state: 'succeeded', progress: 100, created_at: '2026-11-15T01:00:00Z', finished_at: '2026-11-15T01:01:00Z', logs_tail: ['other detail'], artifacts: { items: [] } },
  ];
}

test('@portal-browser compact header keeps the backend state readable', async ({ page }) => {
  await installHydratedPortalRoutes(page);
  await gotoHydratedPortal(page, '/portal?view=overview');
  await expect(page.locator('#healthText')).toHaveText('Backend Online');
  await expect(page.locator('[data-ui="health-status-prefix"]')).toBeVisible();

  for (const width of [320, 390]) {
    await page.setViewportSize({ width, height: 844 });
    await expect(page.locator('[data-ui="health-status-prefix"]')).toBeHidden();
    const healthState = page.locator('#healthState');
    await expect(healthState).toHaveText('Online');
    await expect(healthState).toBeVisible();
    expect(await healthState.evaluate(element => (
      element.getBoundingClientRect().right <= element.closest('.portal-topbar__brand').getBoundingClientRect().right
    ))).toBe(true);
    await expectNoHorizontalOverflow(page, 'Compact health status');
  }
});

test('@portal-browser UX08 loaded-run discovery preserves an excluded selected inspector', async ({ page }) => {
  const runtime = await installHydratedPortalRoutes(page, { jobs: loadedOperateJobs() });
  await gotoHydratedPortal(page, '/portal?view=operate&job=job-b');
  await expect(page.locator('#selectedJobIdLabel')).toHaveText('job-b');
  await expect.poll(() => page.locator('[data-ui="queue-row"]').evaluateAll(rows => rows.map(row => row.dataset.jobId))).toEqual(['job-c', 'job-a', 'job-b']);
  const search = page.locator('#loadedRunSearch');
  const status = page.locator('#loadedRunState');
  const reset = page.locator('[data-ui="clear-loaded-run-filters"]');
  const filterStatus = page.locator('#loadedRunFilterStatus');
  const queueRows = page.locator('[data-ui="queue-row"]');
  await expect(reset).toBeDisabled();
  await expect(filterStatus).toBeEmpty();

  await page.setViewportSize({ width: 390, height: 844 });
  await expect(search).toHaveCSS('font-size', '16px');
  await search.fill('archive');
  await expect(queueRows).toHaveCount(1);
  await expect(filterStatus).toHaveText('Showing 1 of 3 loaded runs.');
  await expect(page.locator('#selectedJobIdLabel')).toHaveText('job-b');
  await status.selectOption('succeeded');
  await expect(page.locator('#emptyQueueTitle')).toHaveText('No loaded runs match');
  await expect(filterStatus).toHaveText('Showing 0 of 3 loaded runs.');
  await expect(reset).toBeEnabled();
  await reset.press('Enter');
  await expect(search).toBeFocused();
  await expect(search).toHaveValue('');
  await expect(status).toHaveValue('all');
  await expect(reset).toBeDisabled();
  await expect(filterStatus).toHaveText('Showing all 3 loaded runs.');
  await expect(queueRows).toHaveCount(3);
  await expect(page.locator('#selectedJobIdLabel')).toHaveText('job-b');

  await status.selectOption('failed');
  await expect(queueRows).toHaveCount(1);
  await expect(queueRows.first()).toHaveAttribute('data-job-id', 'job-c');
  await expect(page.locator('#selectedJobIdLabel')).toHaveText('job-b');
  await expectNoHorizontalOverflow(page, 'Loaded run discovery on phone');
  expect(runtime.jobSubmissions).toBe(0);
});

test('@portal-browser UX08 loaded log tools pause follow and export the complete bounded buffer', async ({ page, context }) => {
  const jobs = loadedOperateJobs();
  jobs[0].logs_tail = Array.from({ length: 1205 }, (_, index) => `loaded line ${index}`);
  await page.setViewportSize({ width: 1440, height: 900 });
  await installHydratedPortalRoutes(page, { jobs });
  await gotoHydratedPortal(page, '/portal?view=operate&job=job-b');
  await page.locator('#inspectorLogsTab').click();
  await expect(page.locator('[data-ui="logs-panel"]')).toHaveCSS('grid-column-end', '-1');
  const runUrl = page.url();
  await page.locator('[data-ui="jump-to-loaded-logs"]').press('Enter');
  await expect(page.locator('#loadedLogSearch')).toBeFocused();
  expect(page.url()).toBe(runUrl);
  const pane = page.locator('#logPane');
  await expect(pane).toContainText('loaded line 1204');
  expect((await pane.textContent()).split('\n')[0]).toBe('loaded line 5');
  await page.locator('#toggleLogFollowBtn').click();
  await expect(page.locator('#toggleLogFollowBtn')).toHaveAttribute('aria-pressed', 'false');
  await page.locator('#loadedLogSearch').fill('line 1204');
  await expect(pane).toHaveText('loaded line 1204\n');
  await expect(page.locator('#loadedLogSummary')).toContainText('1 matching / 1200 loaded lines');
  await context.grantPermissions(['clipboard-read', 'clipboard-write']);
  await page.locator('#copyLoadedLogsBtn').click();
  const expected = jobs[0].logs_tail.slice(-1200).join('\n') + '\n';
  await expect.poll(() => page.evaluate(() => navigator.clipboard.readText())).toBe(expected);
  const pending = page.waitForEvent('download');
  await page.locator('#downloadLoadedLogsBtn').click();
  const download = await pending;
  expect(download.suggestedFilename()).toBe('job-b-loaded-logs.txt');
  expect(await readFile(await download.path(), 'utf8')).toBe(expected);
  await page.locator('#clearLogsBtn').click();
  await expect(pane).toBeEmpty();
  await expect(page.locator('#downloadLoadedLogsBtn')).toBeDisabled();
});

test('@portal-browser live log search drops evicted matches from the full loaded buffer', async ({ page }) => {
  const jobs = loadedOperateJobs();
  Object.assign(jobs[0], { state: 'running', progress: 30, finished_at: undefined,
    logs_tail: ['warning evicted', ...Array.from({ length: 1199 }, (_, index) => `info loaded ${index}`)] });
  await installHydratedPortalRoutes(page, { jobs });

  let stream;
  const server = createServer((_request, response) => {
    response.writeHead(200, { 'Content-Type': 'text/event-stream', 'Access-Control-Allow-Origin': '*' });
    response.flushHeaders();
    stream = response;
  });
  await new Promise(resolve => server.listen(0, '127.0.0.1', resolve));
  try {
    await page.route('**/v1/jobs/job-b/events', route => route.continue({ url: `http://127.0.0.1:${server.address().port}/events` }));
    await gotoHydratedPortal(page, '/portal?view=operate&job=job-b');
    await page.locator('#inspectorLogsTab').click();
    await expect.poll(() => Boolean(stream)).toBe(true);
    await page.locator('#toggleLogFollowBtn').click();
    await page.locator('#loadedLogSearch').fill('warning');
    const pane = page.locator('#logPane');
    const summary = page.locator('#loadedLogSummary');
    await expect(pane).toHaveText('warning evicted');
    await expect(summary).toContainText('1 matching / 1200 loaded lines');

    stream.write('event: log\ndata: {"line":"info appended"}\n\n');
    await expect(summary).toContainText('0 matching / 1200 loaded lines');
    await expect(pane).toBeEmpty();
    stream.write('event: log\ndata: {"line":"warning retained"}\n\n');
    await expect(summary).toContainText('1 matching / 1200 loaded lines');
    await expect(pane).toHaveText('warning retained');
    await expect(page.locator('#toggleLogFollowBtn')).toHaveAttribute('aria-pressed', 'false');
  } finally {
    stream?.end();
    await new Promise(resolve => {
      server.close(resolve);
      server.closeAllConnections();
    });
  }
});

test('@portal-browser rejected configuration imports preserve the active draft and preview', async ({ page }) => {
  await installHydratedPortalRoutes(page);
  await gotoHydratedPortal(page, '/portal?view=build');
  const previousPipeline = await page.locator('#pipelineSelect').inputValue();
  const before = await page.evaluate(() => sessionStorage.getItem('tp_portal_transient_draft'));
  for (const payload of [{ pipeline: 'archive-gate-a', args: 'bad' }, { schema: 'tp.portal.export.v99', args: {} }]) {
    await page.locator('#fileInput').setInputFiles({ name: 'bad.json', mimeType: 'application/json', buffer: Buffer.from(JSON.stringify(payload)) });
    await expect(page.getByText('Invalid JSON file.', { exact: true }).first()).toBeVisible();
    await expect(page.locator('#pipelineSelect')).toHaveValue(previousPipeline);
    expect(await page.evaluate(() => sessionStorage.getItem('tp_portal_transient_draft'))).toEqual(before);
  }
});

for (const paged of [false, true]) {
  test(`@portal-browser ${paged ? 'paged' : 'legacy'} authoring drafts survive guarded navigation and a delayed save`, async ({ page }) => {
    const jobId = `job-draft-correctness-${paged}`, base = `/v1/jobs/${jobId}/photographic-review`;
    const scenes = [0, 1].map(index => ({ scene_id: `input-000${index}`, label: `Room ${index + 1}`,
      variants: [{ role: 'final', artifact_path: `input-000${index}/delivery.tif`, sha256: String(index + 1).repeat(64),
        width: 80, height: 60, bit_depth: 16, color_profile: 'sRGB' }] }));
    const artifacts = scenes.map(scene => ({ path: scene.variants[0].artifact_path, relative_path: scene.variants[0].artifact_path,
      name: 'delivery.tif', media_kind: 'image', artifact_type: 'image', content_type: 'image/tiff', size_bytes: 100,
      sha256: scene.variants[0].sha256, browser_previewable: false }));
    await installHydratedPortalRoutes(page, { jobs: [{ id: jobId, pipeline: 'lux-depth', state: 'succeeded', progress: 100,
      created_at: '2026-11-16T00:00:00Z', artifacts: { items: artifacts } }], photographicPagedCatalogue: paged });
    let version = 0, finish = null;
    const decisions = [], submissions = [], catalogue = 'c'.repeat(64), png = await photographicFixturePng(80, 60);
    await page.route(`**${base}**`, async route => {
      const request = route.request(), url = new URL(request.url());
      const common = { state_version: version, decisions, groups: [], presets: [] };
      if (request.method() === 'POST' && url.pathname.endsWith('/decisions')) {
        const body = request.postDataJSON(); submissions.push(body);
        await new Promise(resolve => { finish = resolve; }); finish = null;
        decisions.push({ ...body, scene_id: scenes.find(scene => scene.variants[0].artifact_path === body.artifact_path).scene_id });
        version += 1;
        await fulfillJson(route, { success: true, data: { state_version: version } }); return;
      }
      if (url.pathname.endsWith('/scenes')) {
        await fulfillJson(route, { success: true, data: { ...common, schema: 'tp.photo.scene_page.v1',
          catalogue_identity_sha256: catalogue, scenes: scenes.map(scene => ({ scene_id: scene.scene_id, label: scene.label,
            review_status: 'unreviewed', source_validation: 'not_checked', variant_count: 1,
            variant_paths: [scene.variants[0].artifact_path], related_artifacts: [] })),
          total_scenes: 2, total_filtered: 2, limit: 8, filter: 'all', sort: 'scene_id', next_cursor: null } }); return;
      }
      if (url.pathname.endsWith('/scene')) {
        await fulfillJson(route, { success: true, data: { ...common, schema: 'tp.photo.scene_detail.v1',
          catalogue_identity_sha256: catalogue, scenes: scenes.filter(scene => scene.scene_id === url.searchParams.get('scene_id')) } }); return;
      }
      if (url.pathname === base) { await fulfillJson(route, { success: true, data: { ...common, scenes } }); return; }
      const source = scenes.flatMap(scene => scene.variants).find(variant => variant.artifact_path === url.searchParams.get('artifact_path'));
      await route.fulfill({ status: 200, contentType: 'image/png', body: png,
        headers: { 'Cache-Control': 'no-store', 'X-TP-Source-SHA256': source?.sha256 || scenes[0].variants[0].sha256 } });
    });
    await gotoHydratedPortal(page, `/portal?view=review&job=${jobId}`);
    const scene = page.locator('[data-ui="photographic-scene"]'), note = page.locator('[data-ui="photographic-decision-note"]');
    await expect(scene).toHaveValue('input-0000');
    await note.fill('A source-bound note');
    await scene.selectOption('input-0001');
    await expect(page.locator('[data-ui="photographic-discard-navigation"]')).toBeVisible();
    await expect(scene).toHaveValue('input-0000');
    await expect(note).toHaveValue('A source-bound note');
    await page.locator('[data-ui="photographic-cancel-navigation"]').click();
    await page.locator('[data-ui="photographic-decision-approved"]').click();
    await expect.poll(() => submissions.length).toBe(1);
    await expect(note).toBeEnabled(); await note.fill('Newer note while saving');
    finish();
    await expect(page.locator('[data-ui="photographic-draft-status"]')).toContainText('Unsaved');
    await expect(note).toHaveValue('Newer note while saving');
    expect(submissions[0]).toMatchObject({ artifact_path: 'input-0000/delivery.tif', note: 'A source-bound note' });
    await scene.selectOption('input-0001');
    await page.locator('[data-ui="photographic-discard-navigation"]').click();
    await expect(scene).toHaveValue('input-0001'); await expect(note).toHaveValue('');
    await page.locator('[data-ui="photographic-coherence-details"] summary').click();
    await page.locator('[data-ui="photographic-lighting-group"]').fill('Unsaved room B lighting');
    await scene.selectOption('input-0000');
    await expect(scene).toHaveValue('input-0001');
    await expect(page.locator('[data-ui="photographic-lighting-group"]')).toHaveValue('Unsaved room B lighting');
    await page.locator('[data-ui="photographic-discard-navigation"]').click();
    await expect(scene).toHaveValue('input-0000');
    expect(submissions).toHaveLength(1);
    await page.locator('[data-view-link="build"]').first().click();
    await page.locator('[data-view-link="operate"]').first().click();
    await page.locator('[data-view-link="review"]').first().click();
    await note.fill('Private draft while going Back');
    await page.goBack();
    await expect(page).toHaveURL(/view=review/);
    await page.locator('[data-ui="photographic-cancel-navigation"]').click();
    await expect(note).toHaveValue('Private draft while going Back');
    await page.goBack();
    await page.locator('[data-ui="photographic-discard-navigation"]').click();
    await expect(page).toHaveURL(/view=operate/);
    await page.goForward();
    await expect(page).toHaveURL(/view=review/);

    const earlierReviewUrl = page.url();
    await page.locator('[data-view-link="build"]').first().click();
    await expect(page).toHaveURL(/view=build/);
    const buildUrl = page.url();
    await page.locator('[data-view-link="operate"]').first().click();
    await expect(page).toHaveURL(/view=operate/);
    const beforeFragment = await page.evaluate(() => history.length);
    await page.locator('a[href="#main-content"]').focus();
    await page.keyboard.press('Enter');
    await expect.poll(() => page.evaluate(() => history.length)).toBe(beforeFragment + 1);
    const fragmentUrl = page.url();
    await page.locator('[data-view-link="review"]').first().click();
    await expect(page).toHaveURL(/view=review/);
    await expect(note).toBeEnabled();
    const reviewUrl = page.url();
    const documentMarker = await page.evaluate(() => window.__tpFragmentHistoryDocument = crypto.randomUUID());
    await note.fill('Private draft across an earlier fragment');
    await page.evaluate(() => history.go(-3));
    await expect(page.locator('[data-ui="photographic-discard-navigation"]')).toBeVisible();
    await expect(page).toHaveURL(reviewUrl);
    await page.locator('[data-ui="photographic-cancel-navigation"]').click();
    await expect(note).toHaveValue('Private draft across an earlier fragment');
    await expect(page).toHaveURL(reviewUrl);
    await page.evaluate(() => history.go(-3));
    await expect(page.locator('[data-ui="photographic-discard-navigation"]')).toBeVisible();
    await page.locator('[data-ui="photographic-discard-navigation"]').click();
    await expect(page).toHaveURL(buildUrl);
    expect(await page.evaluate(() => window.__tpFragmentHistoryDocument)).toBe(documentMarker);
    await page.evaluate(() => history.go(3));
    await expect(page).toHaveURL(reviewUrl);
    await expect(note).not.toHaveValue('Private draft across an earlier fragment');
    await note.fill('Private draft before direct fragment Back');
    await page.evaluate(() => history.go(-1));
    await expect(page.locator('[data-ui="photographic-discard-navigation"]')).toBeVisible();
    await expect(page).toHaveURL(reviewUrl);
    await page.locator('[data-ui="photographic-cancel-navigation"]').click();
    await expect(note).toHaveValue('Private draft before direct fragment Back');
    await page.evaluate(() => history.go(-1));
    await page.locator('[data-ui="photographic-discard-navigation"]').click();
    await expect(page).toHaveURL(fragmentUrl);
    await page.evaluate(() => history.go(-3));
    await expect(page).toHaveURL(earlierReviewUrl);
    await expect(note).toBeEnabled();
    await note.fill('Private draft before direct fragment Forward');
    await page.evaluate(() => history.go(3));
    await expect(page.locator('[data-ui="photographic-discard-navigation"]')).toBeVisible();
    await expect(page).toHaveURL(earlierReviewUrl);
    await page.locator('[data-ui="photographic-cancel-navigation"]').click();
    await expect(note).toHaveValue('Private draft before direct fragment Forward');
    await page.evaluate(() => history.go(3));
    await page.locator('[data-ui="photographic-discard-navigation"]').click();
    await expect(page).toHaveURL(fragmentUrl);
    expect(await page.evaluate(() => window.__tpFragmentHistoryDocument)).toBe(documentMarker);
    expect(submissions).toHaveLength(1);
  });
}

test('@portal-browser a lost submission response reconciles one accepted run without another POST', async ({ page }) => {
  const scope = { schema: 'tp.portal.recovery_context.v1', tenantId: 'tenant-fixture', ownerId: 'a'.repeat(64) };
  await installHydratedPortalRoutes(page, { jobSubmissionReceipts: true, recoveryContext: scope, keepEventStreamOpen: true });
  let posts = 0, requestId = '', releaseReceipt;
  const receiptGate = new Promise(resolve => { releaseReceipt = resolve; });
  const job = { id: 'job-receipt-recovered', state: 'queued', events_url: '/v1/jobs/job-receipt-recovered/events',
    pipeline: 'lux-depth-v3', created_at: '2026-11-16T00:00:00Z', logs_tail: [], artifacts: { items: [] } };
  await page.route('**/v1/jobs', async route => {
    if (route.request().method() === 'POST') {
      posts += 1; requestId = route.request().headers()['idempotency-key'];
      expect(requestId).toMatch(/^[a-f0-9-]{36}$/);
      await route.abort('connectionfailed'); return;
    }
    await fulfillJson(route, { success: true, data: { jobs: posts ? [job] : [] } });
  });
  await page.route('**/v1/jobs/job-receipt-recovered', route => fulfillJson(route, { success: true, data: job }));
  await page.route('**/v1/job-submissions/*', async route => {
    expect(route.request().method()).toBe('GET'); await receiptGate;
    await fulfillJson(route, { schema: 'tp.orchestrator.job_submission.v1', success: true,
      data: { request_id: requestId, intent_sha256: 'b'.repeat(64), status: 'accepted', job } });
  });
  await gotoHydratedPortal(page, '/portal?view=build');
  await page.locator('#buildStepTab4').click();
  await page.locator('#runJobBtn').click();
  await expect(page.locator('#submissionRecoveryPanel')).toContainText('Submission outcome unknown');
  await expect(page.locator('#runJobBtn')).toBeDisabled();
  const refs = await page.evaluate(() => JSON.parse(sessionStorage.getItem('tp.portal.recovery_refs.v1')));
  expect(refs.attempts).toEqual([{ type: 'job', request_id: requestId, scope: scope.ownerId, created_at: expect.any(Number) }]);
  expect(posts).toBe(1);
  releaseReceipt();
  await expect(page.locator('#runJobBtn')).toHaveText('Open Live Job');
  await expect(page.locator('[data-ui="queue-row"][data-job-id="job-receipt-recovered"]')).toHaveCount(1);
  expect(posts).toBe(1);
});

test('@portal-browser canceling transfer reconciles staging and requires explicit path acceptance', async ({ page }) => {
  const scope = { schema: 'tp.portal.recovery_context.v1', tenantId: 'tenant-fixture', ownerId: 'a'.repeat(64) };
  const runtime = await installHydratedPortalRoutes(page, { stagedUploads: true, uploadReceipts: true, recoveryContext: scope });
  let posts = 0, requestId = '', releasePost;
  const postGate = new Promise(resolve => { releasePost = resolve; });
  const receipt = { batch_id: 'upload-canceled-fixture', input_dir: '/tenant/uploads/canceled-fixture/input',
    metadata_dir: '/tenant/uploads/canceled-fixture/_portal', artifacts: {},
    summary: { file_count: 1, total_bytes: 4, warnings: [] } };
  await page.route('**/v1/uploads/staging', async route => {
    posts += 1; requestId = route.request().headers()['x-tp-upload-request-id'];
    expect(requestId).toMatch(/^[a-f0-9-]{36}$/);
    await postGate;
    try { await fulfillJson(route, { schema: 'tp.orchestrator.upload_staging.v1', success: true, data: receipt }); } catch { /* Canceled client no longer owns the response. */ }
  });
  await page.route('**/v1/uploads/staging/receipts/*', route => {
    expect(route.request().method()).toBe('GET');
    return fulfillJson(route, { schema: 'tp.orchestrator.upload_receipt.v1', success: true,
      data: { request_id: requestId, status: 'ready', receipt } });
  });
  await gotoHydratedPortal(page, '/portal?view=build');
  await page.locator('#buildStepTab2').click();
  const beforeInput = await page.locator('#inputDir').inputValue(), beforeOutput = await page.locator('#outputDir').inputValue();
  await page.locator('#stagedUploadFilesInput').setInputFiles({ name: 'fixture.jpg', mimeType: 'image/jpeg', buffer: Buffer.from('test') });
  await page.locator('[data-ui="upload-recovery-cancel"]').click();
  await expect(page.locator('[data-ui="upload-recovery-accept"]')).toBeVisible();
  await expect(page.locator('#inputDir')).toHaveValue(beforeInput);
  await expect(page.locator('#outputDir')).toHaveValue(beforeOutput);
  expect(runtime.outputDirectoryRequests).toEqual([]);
  await page.locator('[data-ui="upload-recovery-accept"]').click();
  await expect(page.locator('#inputDir')).toHaveValue(receipt.input_dir);
  await expect.poll(() => runtime.outputDirectoryRequests).toMatchObject([
    { pipeline: 'lux-depth-v3', input_dir: receipt.input_dir, request_id: expect.any(String) },
  ]);
  await expect(page.locator('#outputDir')).toHaveValue(allocatedOutputDirectory(runtime.outputDirectoryRequests[0]));
  expect(posts).toBe(1); releasePost();
});
