import { existsSync, mkdirSync, readFileSync, statSync, writeFileSync } from "node:fs";
import { createHash } from "node:crypto";
import path from "node:path";
import { fileURLToPath } from "node:url";

import { build, transform } from "esbuild";

import { ensureSupportedRuntime } from "../lib/runtime-guard.js";

const __filename = fileURLToPath(import.meta.url);
const __dirname = path.dirname(__filename);
const FRONTDOOR_ROOT = path.resolve(__dirname, "..");
const REPO_ROOT = path.resolve(FRONTDOOR_ROOT, "..", "..");
const PORTAL_TEMPLATE_PATH = path.resolve(FRONTDOOR_ROOT, "portal-src", "portal.template.js");
const PORTAL_INTERNAL_ENTRY = path.resolve(FRONTDOOR_ROOT, "portal-src", "internal", "runtime-entry.js");
const PORTAL_REVIEW_SURFACE_ENTRY = path.resolve(FRONTDOOR_ROOT, "portal-src", "review-surface-deferred.js");
const PORTAL_PHOTOGRAPHIC_ENTRY = path.resolve(FRONTDOOR_ROOT, "portal-src", "photographic-review.js");
const PORTAL_PHOTOGRAPHIC_SUPPORT_ENTRY = path.resolve(FRONTDOOR_ROOT, "portal-src", "photographic-review-support.js");
const PORTAL_PHOTOGRAPHIC_EDITOR_ENTRY = path.resolve(FRONTDOOR_ROOT, "portal-src", "photographic-revision-editor.js");
const PORTAL_OPERATE_SURFACE_ENTRY = path.resolve(FRONTDOOR_ROOT, "portal-src", "operate-surface-deferred.js");
const PORTAL_BUILD_SURFACE_ENTRY = path.resolve(FRONTDOOR_ROOT, "portal-src", "build-surface-deferred.js");
const PORTAL_PROFILE_SURFACE_ENTRY = path.resolve(FRONTDOOR_ROOT, "portal-src", "profile-surface-deferred.js");
const PORTAL_OVERVIEW_SURFACE_ENTRY = path.resolve(FRONTDOOR_ROOT, "portal-src", "overview-surface-deferred.js");
const PORTAL_ASSET_PATH = path.resolve(REPO_ROOT, "public", "portal-assets", "portal.js");
const PORTAL_REVIEW_SURFACE_ASSET_PATH = path.resolve(REPO_ROOT, "public", "portal-assets", "portal-review.js");
const PORTAL_PHOTOGRAPHIC_ASSET_PATH = path.resolve(REPO_ROOT, "public", "portal-assets", "portal-photographic.js");
const PORTAL_PHOTOGRAPHIC_SUPPORT_ASSET_PATH = path.resolve(REPO_ROOT, "public", "portal-assets", "portal-photographic-support.js");
const PORTAL_PHOTOGRAPHIC_EDITOR_ASSET_PATH = path.resolve(REPO_ROOT, "public", "portal-assets", "portal-photographic-editor.js");
const PORTAL_PHOTOGRAPHIC_CSS_SOURCE = path.resolve(FRONTDOOR_ROOT, "portal-src", "styles", "photographic-review.css");
const PORTAL_PHOTOGRAPHIC_CSS_ASSET_PATH = path.resolve(REPO_ROOT, "public", "portal-assets", "portal-photographic.css");
const PORTAL_OPERATE_SURFACE_ASSET_PATH = path.resolve(REPO_ROOT, "public", "portal-assets", "portal-operate.js");
const PORTAL_BUILD_SURFACE_ASSET_PATH = path.resolve(REPO_ROOT, "public", "portal-assets", "portal-build.js");
const PORTAL_PROFILE_SURFACE_ASSET_PATH = path.resolve(REPO_ROOT, "public", "portal-assets", "portal-profile.js");
const PORTAL_OVERVIEW_SURFACE_ASSET_PATH = path.resolve(REPO_ROOT, "public", "portal-assets", "portal-overview.js");
const PORTAL_CSS_ASSET_PATH = path.resolve(REPO_ROOT, "public", "portal-assets", "portal.css");
const PORTAL_CSS_SOURCE_DIR = path.resolve(FRONTDOOR_ROOT, "portal-src", "styles");
const PORTAL_CSS_INDEX_PATH = path.resolve(PORTAL_CSS_SOURCE_DIR, "index.css");
const PORTAL_CSS_FONT_TEMPLATE_PATH = path.resolve(PORTAL_CSS_SOURCE_DIR, "fonts.template.css");
const SHARED_TOKEN_SOURCE_PATH = path.resolve(REPO_ROOT, "web", "shared", "shared-ui-tokens.css");
const PORTAL_SHARED_TOKEN_TARGET = path.resolve(REPO_ROOT, "public", "portal-assets", "shared-ui-tokens.css");
const FRONTDOOR_SHARED_TOKEN_TARGET = path.resolve(FRONTDOOR_ROOT, "public", "shared-ui-tokens.css");
const PORTAL_INTERNALS_PLACEHOLDER = "/* __PORTAL_INTERNALS__ */";
const PORTAL_FONT_PLACEHOLDERS = ["__PORTAL_FONT_SANS_URL__", "__PORTAL_FONT_MONO_URL__"];
const PORTAL_COMPAT_OVERRIDE_DISABLE_FLAG = "PORTAL_CSS_DISABLE_COMPAT_OVERRIDES";
const PORTAL_COMPAT_OVERRIDE_PATH = path.resolve(PORTAL_CSS_SOURCE_DIR, "overrides.compat.css");

function compatOverridesDisabled() {
  return process.env[PORTAL_COMPAT_OVERRIDE_DISABLE_FLAG] === "1";
}

function sourceImportsCompatOverrides() {
  return readFileSync(PORTAL_CSS_INDEX_PATH, "utf-8").includes(
    '@import "./overrides.compat.css" layer(overrides);'
  );
}

function emptyCompatOverridePlugin() {
  return {
    name: "portal-compat-overrides-empty",
    setup(buildApi) {
      buildApi.onLoad({ filter: /overrides\.compat\.css$/ }, (args) => {
        if (path.resolve(args.path) !== PORTAL_COMPAT_OVERRIDE_PATH) {
          return null;
        }
        return {
          contents: "/* PORTAL_CSS_DISABLE_COMPAT_OVERRIDES=1: overrides.compat.css emitted as empty for parity probe */\n",
          loader: "css"
        };
      });
    }
  };
}

function writeIfChanged(targetPath, content) {
  const nextContent = typeof content === "string" ? content : String(content);
  const currentContent = existsSync(targetPath) ? readFileSync(targetPath, "utf-8") : null;
  if (currentContent === nextContent) {
    return false;
  }
  mkdirSync(path.dirname(targetPath), { recursive: true });
  writeFileSync(targetPath, nextContent, "utf-8");
  return true;
}

async function minifyCssText(content) {
  return (await transform(content, {
    loader: "css",
    legalComments: "none",
    minify: true
  })).code.trim() + "\n";
}

async function writeMinifiedCssCopy(sourcePath, targetPath) {
  const sourceContent = readFileSync(sourcePath, "utf-8");
  return writeIfChanged(targetPath, await minifyCssText(sourceContent));
}

async function bundleCssEntry(entryPoint) {
  const plugins = [];
  if (compatOverridesDisabled()) {
    plugins.push(emptyCompatOverridePlugin());
  }
  const bundleResult = await build({
    absWorkingDir: REPO_ROOT,
    bundle: true,
    entryPoints: [entryPoint],
    legalComments: "none",
    minify: true,
    outfile: "portal.css",
    plugins,
    write: false
  });
  const outputText = bundleResult.outputFiles?.[0]?.text;
  if (!outputText) {
    throw new Error(`esbuild did not emit CSS for ${path.relative(REPO_ROOT, entryPoint)}`);
  }
  return outputText.trim() + "\n";
}

async function renderPortalCssAsset() {
  const fontTemplate = readFileSync(PORTAL_CSS_FONT_TEMPLATE_PATH, "utf-8");
  const bundledPortalCss = await bundleCssEntry(PORTAL_CSS_INDEX_PATH);
  const renderedCss = `${await minifyCssText(fontTemplate)}${bundledPortalCss}`;

  if (renderedCss.includes("@import")) {
    throw new Error("Generated portal.css must not contain runtime @import rules");
  }
  if (renderedCss.includes("__PORTAL_SHARED_TOKENS_URL__")) {
    throw new Error("Generated portal.css must not contain the shared token URL placeholder");
  }
  for (const placeholder of PORTAL_FONT_PLACEHOLDERS) {
    if (!renderedCss.includes(placeholder)) {
      throw new Error(`Generated portal.css missing required font placeholder: ${placeholder}`);
    }
  }

  return renderedCss;
}

async function renderPhotographicWorkspaceCssAsset() {
  return minifyCssText(`@layer components {${readFileSync(path.resolve(PORTAL_CSS_SOURCE_DIR, "photographic-workspace.css"), "utf-8")}}`);
}

async function renderPhotographicCssAsset() {
  // Join the components layer already established by index.css. Source
  // fragments do not introduce an independent global layer order.
  return minifyCssText(`@layer components {${readFileSync(PORTAL_PHOTOGRAPHIC_CSS_SOURCE, "utf-8")}}`);
}

async function buildPortalCssAsset() {
  if (compatOverridesDisabled()) {
    console.log(
      `portal css probe mode: ${PORTAL_COMPAT_OVERRIDE_DISABLE_FLAG}=1 – overrides.compat.css emitted as empty; do not commit the resulting portal.css.`
    );
  }
  return writeIfChanged(PORTAL_CSS_ASSET_PATH, await renderPortalCssAsset());
}

function stripStandaloneLineComments(content) {
  return content.replace(/^\s*\/\/.*$/gm, "").replace(/\n\s*\n+/g, "\n").trimEnd() + "\n";
}

async function bundleText(entryPoint, options = {}) {
  const buildOptions = {
    absWorkingDir: REPO_ROOT,
    bundle: true,
    entryPoints: [entryPoint],
    format: options.format || "iife",
    globalName: options.globalName,
    legalComments: "none",
    metafile: Boolean(options.metafile),
    minify: Boolean(options.minify),
    platform: "browser",
    plugins: options.plugins || [],
    target: ["es2022"],
    write: false
  };
  if (Object.prototype.hasOwnProperty.call(options, "minifyIdentifiers")) {
    buildOptions.minifyIdentifiers = Boolean(options.minifyIdentifiers);
  }
  if (Object.prototype.hasOwnProperty.call(options, "keepNames")) {
    buildOptions.keepNames = Boolean(options.keepNames);
  }
  if (Object.prototype.hasOwnProperty.call(options, "minifySyntax")) {
    buildOptions.minifySyntax = Boolean(options.minifySyntax);
  }
  if (Object.prototype.hasOwnProperty.call(options, "minifyWhitespace")) {
    buildOptions.minifyWhitespace = Boolean(options.minifyWhitespace);
  }
  const bundleResult = await build(buildOptions);
  const outputText = bundleResult.outputFiles?.[0]?.text;
  if (!outputText) {
    throw new Error(`esbuild did not emit a bundle for ${path.relative(REPO_ROOT, entryPoint)}`);
  }
  return { text: outputText, metafile: bundleResult.metafile || null };
}

await ensureSupportedRuntime();

const cssOnly = process.argv.includes("--css-only");
const emitMetafile = process.argv.includes("--emit-metafile");
const METAFILE_DIR = path.resolve(FRONTDOOR_ROOT, ".metafiles");
const PORTAL_METAFILE_PATH = path.resolve(METAFILE_DIR, "portal-bundle.json");
const PHOTOGRAPHIC_METAFILE_PATH = path.resolve(METAFILE_DIR, "photographic-review-bundle.json");
const PHOTOGRAPHIC_SUPPORT_METAFILE_PATH = path.resolve(METAFILE_DIR, "photographic-support-bundle.json");
const PHOTOGRAPHIC_EDITOR_METAFILE_PATH = path.resolve(METAFILE_DIR, "photographic-editor-bundle.json");
const REVIEW_SURFACE_METAFILE_PATH = path.resolve(METAFILE_DIR, "review-surface-bundle.json");
const OPERATE_SURFACE_METAFILE_PATH = path.resolve(METAFILE_DIR, "operate-surface-bundle.json");
const BUILD_SURFACE_METAFILE_PATH = path.resolve(METAFILE_DIR, "build-surface-bundle.json");
const PROFILE_SURFACE_METAFILE_PATH = path.resolve(METAFILE_DIR, "profile-surface-bundle.json");
const OVERVIEW_SURFACE_METAFILE_PATH = path.resolve(METAFILE_DIR, "overview-surface-bundle.json");

if (process.argv.includes("--check-css")) {
  if (compatOverridesDisabled() && sourceImportsCompatOverrides()) {
    throw new Error(
      `${PORTAL_COMPAT_OVERRIDE_DISABLE_FLAG}=1 is a parity-probe build flag and must not be combined with --check-css.`
    );
  }
  if (cssOnly) {
    throw new Error("--css-only cannot be combined with --check-css; --check-css already runs only the CSS render path.");
  }
  const expectedCss = await renderPortalCssAsset();
  const currentCss = existsSync(PORTAL_CSS_ASSET_PATH) ? readFileSync(PORTAL_CSS_ASSET_PATH, "utf-8") : "";
  if (currentCss !== expectedCss) {
    throw new Error(
      `${path.relative(REPO_ROOT, PORTAL_CSS_ASSET_PATH)} is stale. Run npm run build:portal from ${path.relative(REPO_ROOT, FRONTDOOR_ROOT)}.`
    );
  }
  const photographicCss = existsSync(PORTAL_PHOTOGRAPHIC_CSS_ASSET_PATH) ? readFileSync(PORTAL_PHOTOGRAPHIC_CSS_ASSET_PATH, "utf-8") : "";
  if (photographicCss !== await renderPhotographicCssAsset()) {
    throw new Error(`${path.relative(REPO_ROOT, PORTAL_PHOTOGRAPHIC_CSS_ASSET_PATH)} is stale. Run npm run build:portal.`);
  }
  const workspaceCssPath = path.resolve(REPO_ROOT, "public/portal-assets/portal-photographic-workspace.css");
  if (!existsSync(workspaceCssPath) || readFileSync(workspaceCssPath, "utf-8") !== await renderPhotographicWorkspaceCssAsset()) {
    throw new Error("Photographic workspace CSS is stale. Run npm run build:portal.");
  }
  console.log(`portal css generated artifact is fresh: ${path.relative(REPO_ROOT, PORTAL_CSS_ASSET_PATH)}`);
  console.log(`photographic css generated artifact is fresh: ${path.relative(REPO_ROOT, PORTAL_PHOTOGRAPHIC_CSS_ASSET_PATH)}`);
  process.exit(0);
}

if (cssOnly) {
  const portalCssChanged = await buildPortalCssAsset();
  writeIfChanged(PORTAL_PHOTOGRAPHIC_CSS_ASSET_PATH, await renderPhotographicCssAsset());
  writeIfChanged(path.resolve(REPO_ROOT, "public/portal-assets/portal-photographic-workspace.css"), await renderPhotographicWorkspaceCssAsset());
  const portalCssStats = statSync(PORTAL_CSS_ASSET_PATH);
  console.log(
    `portal css ${portalCssChanged ? "updated" : "unchanged"} (--css-only): ${path.relative(REPO_ROOT, PORTAL_CSS_ASSET_PATH)} (${portalCssStats.size} bytes)`
  );
  process.exit(0);
}

const portalTemplate = readFileSync(PORTAL_TEMPLATE_PATH, "utf-8");
if (!portalTemplate.includes(PORTAL_INTERNALS_PLACEHOLDER)) {
  throw new Error(`Portal template missing internal bundle placeholder: ${PORTAL_TEMPLATE_PATH}`);
}

const internalBuild = await bundleText(PORTAL_INTERNAL_ENTRY, {
  format: "iife",
  globalName: "__PortalInternal",
  metafile: emitMetafile,
  minify: true
});
const photographicLoaderBuild = await bundleText(path.resolve(FRONTDOOR_ROOT, "portal-src/photographic-review-loader.js"), {
  format: "esm", keepNames: true, minifyIdentifiers: true, minifySyntax: true, minifyWhitespace: true
});
const photographicLoaderText = `${photographicLoaderBuild.text.trim()}\n`;
const photographicLoaderHash = createHash("sha256").update(photographicLoaderText).digest("hex").slice(0, 12);
writeIfChanged(path.resolve(REPO_ROOT, "public/portal-assets/portal-photographic-loader.js"), photographicLoaderText);
const photographicLoaderPlugin = {
  name: "photographic-loader-asset",
  setup(buildApi) {
    buildApi.onResolve({ filter: /^\.\/photographic-review-loader\.js$/ }, () => ({
      path: `./portal-photographic-loader.js?v=${photographicLoaderHash}`, external: true
    }));
  }
};
const deferredReviewSurfaceBuild = await bundleText(PORTAL_REVIEW_SURFACE_ENTRY, {
  plugins: [photographicLoaderPlugin],
  format: "esm",
  keepNames: true,
  metafile: emitMetafile,
  minifyIdentifiers: true,
  minifySyntax: true,
  minifyWhitespace: true
});
const photographicThumbnailsBuild = await bundleText(path.resolve(FRONTDOOR_ROOT, "portal-src/photographic-thumbnails.js"), {
  format: "esm", keepNames: true, minifyIdentifiers: true, minifySyntax: true, minifyWhitespace: true
});
const photographicThumbnailsText = `${photographicThumbnailsBuild.text.trim()}\n`;
const photographicThumbnailsHash = createHash("sha256").update(photographicThumbnailsText).digest("hex").slice(0, 12);
writeIfChanged(path.resolve(REPO_ROOT, "public/portal-assets/portal-photographic-thumbnails.js"), photographicThumbnailsText);
const photographicThumbnailsPlugin = {
  name: "photographic-thumbnails-asset",
  setup(buildApi) {
    buildApi.onResolve({ filter: /^\.\/photographic-thumbnails\.js$/ }, () => ({
      path: `./portal-photographic-thumbnails.js?v=${photographicThumbnailsHash}`, external: true
    }));
  }
};
const photographicWorkspaceBuild = await bundleText(path.resolve(FRONTDOOR_ROOT, "portal-src/photographic-workspace.js"), {
  format: "esm", keepNames: true, minifyIdentifiers: true, minifySyntax: true, minifyWhitespace: true
});
const photographicWorkspaceText = `${photographicWorkspaceBuild.text.trim()}\n`;
const photographicWorkspaceHash = createHash("sha256").update(photographicWorkspaceText).digest("hex").slice(0, 12);
writeIfChanged(path.resolve(REPO_ROOT, "public/portal-assets/portal-photographic-workspace.js"), photographicWorkspaceText);
const photographicWorkspacePlugin = {
  name: "photographic-workspace-asset",
  setup(buildApi) {
    buildApi.onResolve({ filter: /^\.\/photographic-workspace\.js$/ }, () => ({
      path: `./portal-photographic-workspace.js?v=${photographicWorkspaceHash}`, external: true
    }));
  }
};
const photographicDraftBuild = await bundleText(path.resolve(FRONTDOOR_ROOT, "portal-src/photographic-draft-state.js"), {
  format: "esm", keepNames: true, minifyIdentifiers: true, minifySyntax: true, minifyWhitespace: true
});
const photographicDraftText = `${photographicDraftBuild.text.trim()}\n`;
const photographicDraftHash = createHash("sha256").update(photographicDraftText).digest("hex").slice(0, 12);
writeIfChanged(path.resolve(REPO_ROOT, "public/portal-assets/portal-photographic-drafts.js"), photographicDraftText);
const photographicDraftPlugin = {
  name: "photographic-draft-asset",
  setup(buildApi) {
    buildApi.onResolve({ filter: /^\.\/photographic-draft-state\.js$/ }, () => ({
      path: `./portal-photographic-drafts.js?v=${photographicDraftHash}`, external: true
    }));
  }
};
const photographicSupportBuild = await bundleText(PORTAL_PHOTOGRAPHIC_SUPPORT_ENTRY, {
  format: "esm", keepNames: true, metafile: emitMetafile,
  minifyIdentifiers: true, minifySyntax: true, minifyWhitespace: true,
  plugins: [photographicDraftPlugin]
});
// Bind the dependent module to its exact bytes, including across deployments.
// It is requested only when the photographic viewer itself is opened.
const photographicSupportText = `${photographicSupportBuild.text.trim()}\n`;
const photographicSupportHash = createHash("sha256").update(photographicSupportText).digest("hex").slice(0, 12);
const photographicSupportPlugin = {
  name: "photographic-support-asset",
  setup(buildApi) {
    buildApi.onResolve({ filter: /^\.\/photographic-review-support\.js$/ }, () => ({
      path: `./portal-photographic-support.js?v=${photographicSupportHash}`, external: true
    }));
  }
};
const photographicEditorBuild = await bundleText(PORTAL_PHOTOGRAPHIC_EDITOR_ENTRY, {
  format: "esm", keepNames: true, metafile: emitMetafile,
  minifyIdentifiers: true, minifySyntax: true, minifyWhitespace: true,
  plugins: [photographicSupportPlugin, photographicWorkspacePlugin]
});
const photographicEditorText = `${photographicEditorBuild.text.trim()}\n`;
const photographicEditorHash = createHash("sha256").update(photographicEditorText).digest("hex").slice(0, 12);
const photographicReviewBuild = await bundleText(PORTAL_PHOTOGRAPHIC_ENTRY, {
  format: "esm", keepNames: true, metafile: emitMetafile,
  minifyIdentifiers: true, minifySyntax: true, minifyWhitespace: true,
  plugins: [photographicSupportPlugin, photographicDraftPlugin, photographicWorkspacePlugin, photographicThumbnailsPlugin, {
    name: "photographic-editor-asset",
    setup(buildApi) {
      buildApi.onResolve({ filter: /^\.\/photographic-revision-editor\.js$/ }, () => ({
        path: `./portal-photographic-editor.js?v=${photographicEditorHash}`, external: true
      }));
    }
  }]
});
const operateToolsBuild = await bundleText(path.resolve(FRONTDOOR_ROOT, "portal-src/operate-tools.js"), {
  format: "esm", keepNames: true, minifyIdentifiers: true, minifySyntax: true, minifyWhitespace: true
});
const operateToolsText = `${operateToolsBuild.text.trim()}\n`;
const operateToolsHash = createHash("sha256").update(operateToolsText).digest("hex").slice(0, 12);
writeIfChanged(path.resolve(REPO_ROOT, "public/portal-assets/portal-operate-tools.js"), operateToolsText);
const operateToolsPlugin = {
  name: "operate-tools-asset",
  setup(buildApi) {
    buildApi.onResolve({ filter: /^\.\/operate-tools\.js$/ }, () => ({
      path: `./portal-operate-tools.js?v=${operateToolsHash}`, external: true
    }));
  }
};
const deferredOperateSurfaceBuild = await bundleText(PORTAL_OPERATE_SURFACE_ENTRY, {
  format: "esm",
  keepNames: true,
  metafile: emitMetafile,
  minifyIdentifiers: true,
  minifySyntax: true,
  minifyWhitespace: true,
  plugins: [operateToolsPlugin]
});
const deferredBuildSurfaceBuild = await bundleText(PORTAL_BUILD_SURFACE_ENTRY, {
  format: "esm",
  metafile: emitMetafile,
  minifySyntax: true,
  minifyWhitespace: true
});
const clientRecoveryBuild = await bundleText(path.resolve(FRONTDOOR_ROOT, "portal-src/client-recovery-deferred.js"), {
  format: "esm", keepNames: true, minifyIdentifiers: true, minifySyntax: true, minifyWhitespace: true
});
writeIfChanged(path.resolve(REPO_ROOT, "public/portal-assets/portal-client-recovery.js"), `${clientRecoveryBuild.text.trim()}\n`);
const outputDirectoryBuild = await bundleText(path.resolve(FRONTDOOR_ROOT, "portal-src/output-directory-deferred.js"), {
  format: "esm", minifyIdentifiers: true, minifySyntax: true, minifyWhitespace: true
});
writeIfChanged(path.resolve(REPO_ROOT, "public/portal-assets/portal-output-directory.js"), `${outputDirectoryBuild.text.trim()}\n`);
const configTransferBuild = await bundleText(path.resolve(FRONTDOOR_ROOT, "portal-src/config-transfer-deferred.js"), {
  format: "esm", keepNames: true, minifyIdentifiers: true, minifySyntax: true, minifyWhitespace: true
});
writeIfChanged(path.resolve(REPO_ROOT, "public/portal-assets/portal-config-transfer.js"), `${configTransferBuild.text.trim()}\n`);
const deferredProfileSurfaceBuild = await bundleText(PORTAL_PROFILE_SURFACE_ENTRY, {
  format: "esm",
  metafile: emitMetafile,
  minifySyntax: true,
  minifyWhitespace: true
});
const deferredOverviewSurfaceBuild = await bundleText(PORTAL_OVERVIEW_SURFACE_ENTRY, {
  format: "esm",
  metafile: emitMetafile,
  minifySyntax: true,
  minifyWhitespace: true
});

if (emitMetafile) {
  mkdirSync(METAFILE_DIR, { recursive: true });
  if (internalBuild.metafile) {
    writeFileSync(PORTAL_METAFILE_PATH, JSON.stringify(internalBuild.metafile, null, 2), "utf-8");
  }
  if (deferredReviewSurfaceBuild.metafile) {
    writeFileSync(PHOTOGRAPHIC_SUPPORT_METAFILE_PATH, JSON.stringify(photographicSupportBuild.metafile, null, 2), "utf-8");
    writeFileSync(PHOTOGRAPHIC_EDITOR_METAFILE_PATH, JSON.stringify(photographicEditorBuild.metafile, null, 2), "utf-8");
    writeFileSync(PHOTOGRAPHIC_METAFILE_PATH, JSON.stringify(photographicReviewBuild.metafile, null, 2), "utf-8");
    writeFileSync(REVIEW_SURFACE_METAFILE_PATH, JSON.stringify(deferredReviewSurfaceBuild.metafile, null, 2), "utf-8");
  }
  if (deferredOperateSurfaceBuild.metafile) {
    writeFileSync(OPERATE_SURFACE_METAFILE_PATH, JSON.stringify(deferredOperateSurfaceBuild.metafile, null, 2), "utf-8");
  }
  if (deferredBuildSurfaceBuild.metafile) {
    writeFileSync(BUILD_SURFACE_METAFILE_PATH, JSON.stringify(deferredBuildSurfaceBuild.metafile, null, 2), "utf-8");
  }
  if (deferredProfileSurfaceBuild.metafile) {
    writeFileSync(PROFILE_SURFACE_METAFILE_PATH, JSON.stringify(deferredProfileSurfaceBuild.metafile, null, 2), "utf-8");
  }
  if (deferredOverviewSurfaceBuild.metafile) {
    writeFileSync(OVERVIEW_SURFACE_METAFILE_PATH, JSON.stringify(deferredOverviewSurfaceBuild.metafile, null, 2), "utf-8");
  }
  console.log(`portal metafile: ${path.relative(REPO_ROOT, PORTAL_METAFILE_PATH)}`);
  console.log(`review surface metafile: ${path.relative(REPO_ROOT, REVIEW_SURFACE_METAFILE_PATH)}`);
  console.log(`operate surface metafile: ${path.relative(REPO_ROOT, OPERATE_SURFACE_METAFILE_PATH)}`);
  console.log(`build surface metafile: ${path.relative(REPO_ROOT, BUILD_SURFACE_METAFILE_PATH)}`);
  console.log(`profile surface metafile: ${path.relative(REPO_ROOT, PROFILE_SURFACE_METAFILE_PATH)}`);
  console.log(`overview surface metafile: ${path.relative(REPO_ROOT, OVERVIEW_SURFACE_METAFILE_PATH)}`);
}

const nextPortalBundle = stripStandaloneLineComments(
  portalTemplate.replace(PORTAL_INTERNALS_PLACEHOLDER, internalBuild.text.trim())
);
// Mangle lexical identifiers only. keepNames preserves function/class names
// used in diagnostics, and esbuild leaves object keys and explicit exports intact.
const compactPortalBundle = (await transform(nextPortalBundle, {
  loader: "js",
  keepNames: true,
  legalComments: "none",
  minifyIdentifiers: true,
  minifySyntax: true,
  minifyWhitespace: true,
  target: ["es2022"]
})).code.trim();
const portalChanged = writeIfChanged(PORTAL_ASSET_PATH, `${compactPortalBundle}\n`);
const reviewSurfaceChanged = writeIfChanged(PORTAL_REVIEW_SURFACE_ASSET_PATH, `${deferredReviewSurfaceBuild.text.trim()}\n`);
const photographicChanged = writeIfChanged(PORTAL_PHOTOGRAPHIC_ASSET_PATH, `${photographicReviewBuild.text.trim()}\n`);
const photographicSupportChanged = writeIfChanged(PORTAL_PHOTOGRAPHIC_SUPPORT_ASSET_PATH, photographicSupportText);
const photographicEditorChanged = writeIfChanged(PORTAL_PHOTOGRAPHIC_EDITOR_ASSET_PATH, photographicEditorText);
writeIfChanged(path.resolve(REPO_ROOT, "public/portal-assets/portal-photographic-workspace.css"), await renderPhotographicWorkspaceCssAsset());
const photographicCssChanged = writeIfChanged(PORTAL_PHOTOGRAPHIC_CSS_ASSET_PATH, await renderPhotographicCssAsset());
const operateSurfaceChanged = writeIfChanged(PORTAL_OPERATE_SURFACE_ASSET_PATH, `${deferredOperateSurfaceBuild.text.trim()}\n`);
const buildSurfaceChanged = writeIfChanged(PORTAL_BUILD_SURFACE_ASSET_PATH, `${deferredBuildSurfaceBuild.text.trim()}\n`);
const profileSurfaceChanged = writeIfChanged(PORTAL_PROFILE_SURFACE_ASSET_PATH, `${deferredProfileSurfaceBuild.text.trim()}\n`);
const overviewSurfaceChanged = writeIfChanged(PORTAL_OVERVIEW_SURFACE_ASSET_PATH, `${deferredOverviewSurfaceBuild.text.trim()}\n`);
const portalCssChanged = await buildPortalCssAsset();
const portalTokenChanged = await writeMinifiedCssCopy(SHARED_TOKEN_SOURCE_PATH, PORTAL_SHARED_TOKEN_TARGET);
const frontdoorTokenChanged = await writeMinifiedCssCopy(SHARED_TOKEN_SOURCE_PATH, FRONTDOOR_SHARED_TOKEN_TARGET);

const portalStats = statSync(PORTAL_ASSET_PATH);
const reviewSurfaceStats = statSync(PORTAL_REVIEW_SURFACE_ASSET_PATH);
const photographicStats = statSync(PORTAL_PHOTOGRAPHIC_ASSET_PATH);
const photographicSupportStats = statSync(PORTAL_PHOTOGRAPHIC_SUPPORT_ASSET_PATH);
const photographicEditorStats = statSync(PORTAL_PHOTOGRAPHIC_EDITOR_ASSET_PATH);
const operateSurfaceStats = statSync(PORTAL_OPERATE_SURFACE_ASSET_PATH);
const buildSurfaceStats = statSync(PORTAL_BUILD_SURFACE_ASSET_PATH);
const profileSurfaceStats = statSync(PORTAL_PROFILE_SURFACE_ASSET_PATH);
const overviewSurfaceStats = statSync(PORTAL_OVERVIEW_SURFACE_ASSET_PATH);
const portalCssStats = statSync(PORTAL_CSS_ASSET_PATH);
console.log(
  `portal bundle ${portalChanged ? "updated" : "unchanged"}: ${path.relative(REPO_ROOT, PORTAL_ASSET_PATH)} (${portalStats.size} bytes)`
);
console.log(
  `review surface bundle ${reviewSurfaceChanged ? "updated" : "unchanged"}: ${path.relative(REPO_ROOT, PORTAL_REVIEW_SURFACE_ASSET_PATH)} (${reviewSurfaceStats.size} bytes)`
);
console.log(`photographic review CSS ${photographicCssChanged ? "updated" : "unchanged"}: ${path.relative(REPO_ROOT, PORTAL_PHOTOGRAPHIC_CSS_ASSET_PATH)}`);
console.log(`photographic review bundle ${photographicChanged ? "updated" : "unchanged"}: ${path.relative(REPO_ROOT, PORTAL_PHOTOGRAPHIC_ASSET_PATH)} (${photographicStats.size} bytes)`);
console.log(`photographic support bundle ${photographicSupportChanged ? "updated" : "unchanged"}: ${path.relative(REPO_ROOT, PORTAL_PHOTOGRAPHIC_SUPPORT_ASSET_PATH)} (${photographicSupportStats.size} bytes)`);
console.log(`photographic editor bundle ${photographicEditorChanged ? "updated" : "unchanged"}: ${path.relative(REPO_ROOT, PORTAL_PHOTOGRAPHIC_EDITOR_ASSET_PATH)} (${photographicEditorStats.size} bytes)`);
console.log(
  `operate surface bundle ${operateSurfaceChanged ? "updated" : "unchanged"}: ${path.relative(REPO_ROOT, PORTAL_OPERATE_SURFACE_ASSET_PATH)} (${operateSurfaceStats.size} bytes)`
);
console.log(
  `build surface bundle ${buildSurfaceChanged ? "updated" : "unchanged"}: ${path.relative(REPO_ROOT, PORTAL_BUILD_SURFACE_ASSET_PATH)} (${buildSurfaceStats.size} bytes)`
);
console.log(
  `profile surface bundle ${profileSurfaceChanged ? "updated" : "unchanged"}: ${path.relative(REPO_ROOT, PORTAL_PROFILE_SURFACE_ASSET_PATH)} (${profileSurfaceStats.size} bytes)`
);
console.log(
  `overview surface bundle ${overviewSurfaceChanged ? "updated" : "unchanged"}: ${path.relative(REPO_ROOT, PORTAL_OVERVIEW_SURFACE_ASSET_PATH)} (${overviewSurfaceStats.size} bytes)`
);
console.log(
  `portal css ${portalCssChanged ? "updated" : "unchanged"}: ${path.relative(REPO_ROOT, PORTAL_CSS_ASSET_PATH)} (${portalCssStats.size} bytes)`
);
console.log(
  `shared tokens ${portalTokenChanged ? "updated" : "unchanged"}: ${path.relative(REPO_ROOT, PORTAL_SHARED_TOKEN_TARGET)}`
);
console.log(
  `frontdoor tokens ${frontdoorTokenChanged ? "updated" : "unchanged"}: ${path.relative(REPO_ROOT, FRONTDOOR_SHARED_TOKEN_TARGET)}`
);
