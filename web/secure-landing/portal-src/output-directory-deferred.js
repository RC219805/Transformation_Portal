function _stagedUploadToneClasses(tone = 'info') {
    if (tone === 'blocked') {
        return 'border-red-200 bg-red-50/90 text-red-800 dark:border-red-900/60 dark:bg-red-950/30 dark:text-red-200';
    }
    if (tone === 'warning') {
        return 'border-amber-200 bg-amber-50/90 text-amber-800 dark:border-amber-900/60 dark:bg-amber-950/30 dark:text-amber-200';
    }
    if (tone === 'success') {
        return 'border-emerald-200 bg-emerald-50/90 text-emerald-800 dark:border-emerald-900/60 dark:bg-emerald-950/30 dark:text-emerald-200';
    }
    return 'border-slate-200 bg-white/90 text-slate-800 dark:border-slate-700 dark:bg-slate-900/70 dark:text-slate-200';
}

function _appendStagedUploadFact(container, label, value, tone = 'neutral') {
    if (!container || !String(value || '').trim()) return;
    const card = document.createElement('div');
    card.className = `rounded-lg border px-3 py-3 ${_stagedUploadToneClasses(
        tone === 'blocked' ? 'blocked' : tone === 'warning' ? 'warning' : tone === 'success' ? 'success' : 'info'
    )}`;

    const heading = document.createElement('p');
    heading.className = 'text-[10px] font-bold uppercase tracking-[0.18em]';
    heading.textContent = label;
    card.appendChild(heading);

    const detail = document.createElement('p');
    detail.className = 'mt-2 text-[12px] font-semibold leading-6';
    detail.textContent = value;
    card.appendChild(detail);

    container.appendChild(card);
}

function renderUploadReceipt(container, uploadState, formatBytes, formatRelativeTime) {
    if (!container) return;
    container.replaceChildren();

    const summaryText = String(uploadState?.summary || '').trim();
    if (!summaryText) return;

    const receipt = uploadState?.receipt && typeof uploadState.receipt === 'object' ? uploadState.receipt : null;
    const receiptSummary = receipt?.summary && typeof receipt.summary === 'object' ? receipt.summary : {};
    const topLevelRoots = Array.isArray(receiptSummary.top_level_roots)
        ? receiptSummary.top_level_roots.map((item) => String(item || '').trim()).filter(Boolean)
        : [];
    const warnings = Array.isArray(receiptSummary.warnings)
        ? receiptSummary.warnings.map((item) => String(item || '').trim()).filter(Boolean)
        : [];
    const receivedAtMs = Number.isFinite(Number(receipt?.received_at_epoch_seconds))
        ? Number(receipt.received_at_epoch_seconds) * 1000
        : 0;

    const shell = document.createElement('section');
    shell.className = 'rounded-xl border border-slate-200 bg-slate-50/90 p-4 dark:border-slate-800 dark:bg-slate-950/40';

    const header = document.createElement('div');
    header.className = 'flex flex-col gap-3 sm:flex-row sm:items-start sm:justify-between';

    const headerCopy = document.createElement('div');
    const title = document.createElement('p');
    title.className = 'text-[10px] font-bold uppercase tracking-[0.18em] text-slate-500 dark:text-slate-400';
    title.textContent = 'Upload receipt';
    headerCopy.appendChild(title);

    const summary = document.createElement('p');
    summary.className = 'mt-2 text-[12px] font-semibold leading-6 text-slate-900 dark:text-white';
    summary.textContent = summaryText;
    headerCopy.appendChild(summary);
    header.appendChild(headerCopy);

    if (receipt?.batch_id) {
        const badge = document.createElement('span');
        badge.className = 'inline-flex items-center rounded-full border border-slate-300 bg-white px-3 py-1 text-[10px] font-mono uppercase tracking-[0.16em] text-slate-600 dark:border-slate-700 dark:bg-slate-900 dark:text-slate-300';
        badge.textContent = receipt.batch_id;
        header.appendChild(badge);
    }

    shell.appendChild(header);

    const grid = document.createElement('div');
    grid.className = 'mt-4 grid grid-cols-1 gap-3 md:grid-cols-2 xl:grid-cols-4';
    _appendStagedUploadFact(
        grid,
        'Files received',
        `${Math.max(0, Number(receiptSummary.file_count) || 0)} file${Number(receiptSummary.file_count) === 1 ? '' : 's'}`,
        'success'
    );
    _appendStagedUploadFact(grid, 'Payload size', formatBytes(Math.max(0, Number(receiptSummary.total_bytes) || 0)), 'info');
    _appendStagedUploadFact(
        grid,
        'Preserved roots',
        topLevelRoots.length > 0 ? topLevelRoots.join(', ') : 'Flat file set',
        topLevelRoots.length > 0 ? 'success' : 'info'
    );
    _appendStagedUploadFact(
        grid,
        'Completed',
        receivedAtMs > 0 ? formatRelativeTime(receivedAtMs) : 'just now',
        'success'
    );
    shell.appendChild(grid);

    const artifacts = receipt?.artifacts && typeof receipt.artifacts === 'object' ? receipt.artifacts : {};
    const artifactEntries = [
        ['Baseline manifest', artifacts.baseline_manifest_path],
        ['Capture metadata', artifacts.capture_metadata_path],
        ['Upload receipt', artifacts.upload_receipt_path],
    ].filter(([, value]) => String(value || '').trim());
    if (artifactEntries.length > 0) {
        const artifactList = document.createElement('div');
        artifactList.className = 'mt-4 rounded-lg border border-slate-200 bg-white/90 p-3 dark:border-slate-800 dark:bg-slate-900/70';

        const artifactTitle = document.createElement('p');
        artifactTitle.className = 'text-[10px] font-bold uppercase tracking-[0.18em] text-slate-500 dark:text-slate-400';
        artifactTitle.textContent = 'Artifacts';
        artifactList.appendChild(artifactTitle);

        artifactEntries.forEach(([label, value]) => {
            const row = document.createElement('div');
            row.className = 'mt-3';

            const rowLabel = document.createElement('p');
            rowLabel.className = 'text-[10px] font-semibold uppercase tracking-[0.16em] text-slate-500 dark:text-slate-400';
            rowLabel.textContent = label;
            row.appendChild(rowLabel);

            const rowValue = document.createElement('p');
            rowValue.className = 'mt-1 break-all rounded-md border border-slate-200 bg-slate-50 px-3 py-2 text-[11px] font-mono leading-5 text-slate-700 dark:border-slate-700 dark:bg-slate-950/60 dark:text-slate-200';
            rowValue.textContent = String(value || '');
            row.appendChild(rowValue);

            artifactList.appendChild(row);
        });

        shell.appendChild(artifactList);
    }

    if (warnings.length > 0) {
        const warningList = document.createElement('div');
        warningList.className = 'mt-4 rounded-lg border border-amber-200 bg-amber-50/90 p-3 dark:border-amber-900/60 dark:bg-amber-950/30';

        const warningTitle = document.createElement('p');
        warningTitle.className = 'text-[10px] font-bold uppercase tracking-[0.18em] text-amber-700 dark:text-amber-300';
        warningTitle.textContent = 'Inline failures';
        warningList.appendChild(warningTitle);

        warnings.forEach((warning) => {
            const item = document.createElement('p');
            item.className = 'mt-2 text-[12px] leading-6 text-amber-800 dark:text-amber-100';
            item.textContent = warning;
            warningList.appendChild(item);
        });

        shell.appendChild(warningList);
    }

    container.appendChild(shell);
}

function collectStagedUploadSelection(files) {
    const entries = [];
    let totalBytes = 0;
    for (const file of files) {
        if (!file || typeof file !== 'object') continue;
        const name = String(file.name || '');
        const rawPath = typeof file.webkitRelativePath === 'string' && file.webkitRelativePath.trim() ? file.webkitRelativePath : name;
        const relativePath = rawPath.replace(/\\/g, '/').replace(/^\/+/, '').trim();
        if (!relativePath) continue;
        const sizeBytes = Number(file.size) || 0;
        totalBytes += Math.max(0, sizeBytes);
        entries.push({ file, relativePath, sizeBytes, name });
    }
    return { entries, totalBytes };
}

export function createDeferredOutputDirectoryApi({ state, els, owner, fetchBodyWithTimeout, _buildAuthHeaders, setOutput, refresh,
    loadRecovery, stamp, uploadState, syncUpload, notify }) {
    function currentRequest() {
        const request = state.portalUi.outputDirectory;
        if (!request || !request.owner || request.owner !== owner() || state.auth.logoutPending
            || request.recoveryOwner !== state.auth.recoveryContext?.ownerId
            || request.config !== state.config || request.pipeline !== state.pipeline
            || request.inputDir !== (els.inputDir?.value ?? state.config.inputDir).trim()
            || (els.outputDir?.value ?? state.config.outputDir).trim()) return null;
        return request;
    }

    function issue() {
        const request = currentRequest();
        if (els.retryOutputDir) els.retryOutputDir.hidden = !(request?.status === 'failed' && request.id);
        if (request?.status === 'pending') {
            return { tone: 'info', detail: 'Creating a fresh output directory for this input.' };
        }
        if (request?.status === 'failed') {
            return { tone: 'blocked', detail: 'Could not create an output directory. Enter an approved output path to continue.' };
        }
        return null;
    }

    async function allocate(request) {
        if (!request || request !== currentRequest() || request.status === 'pending') return;
        request.status = 'pending';
        refresh(false);
        try {
            request.id ||= crypto.randomUUID();
            const { response, body } = await fetchBodyWithTimeout('/v1/portal/output-directories', {
                method: 'POST', credentials: 'same-origin',
                headers: _buildAuthHeaders({ 'Content-Type': 'application/json', Accept: 'application/json' }, 'POST'),
                body: JSON.stringify({ pipeline: request.pipeline, input_dir: request.inputDir, request_id: request.id }),
            });
            if (!response.ok) return;
            const envelope = JSON.parse(body);
            const outputDir = envelope?.data?.output_dir;
            if (envelope?.schema !== 'tp.orchestrator.output_directory.v1' || envelope.success !== true
                || typeof outputDir !== 'string' || outputDir.length > 4096 || !/^\/(?:[^/\0]+\/)*[^/\0]+$/.test(outputDir)
                || outputDir.split('/').some((part) => part === '.' || part === '..')) return;
            if (request !== currentRequest()) return;
            setOutput(outputDir);
            state.portalUi.outputDirectory = null;
            refresh();
        } catch {
            // A retry uses the same request identity when the response is uncertain.
        } finally {
            request.status = 'failed';
            if (request === currentRequest()) refresh(false);
        }
    }

    async function submitUpload(files, operationStamp) {
        const selection = collectStagedUploadSelection(files);
        if (selection.entries.length === 0) {
            const message = 'Select at least one file before staging uploads.';
            uploadState({ busy: false, progressPercent: 0, status: 'idle', summary: '', error: message, receipt: null });
            syncUpload();
            notify(message, 'info');
            return;
        }
        try {
            if (!operationStamp) throw new Error('Confirm access before staging. No upload was sent.');
            if (operationStamp !== stamp()) throw new Error('Workspace changed. Select files again. No upload was sent.');
            const count = selection.entries.length;
            uploadState({ busy: true, progressPercent: 0, status: `Uploading ${count} file${count === 1 ? '' : 's'} to staged storage...`,
                summary: '', error: '', fileCount: count, totalBytes: selection.totalBytes, receipt: null });
            syncUpload();
            const recovery = await loadRecovery();
            if (!recovery) throw new Error('Recovery controls unavailable. No upload was sent.');
            if (operationStamp !== stamp()) throw new Error('Workspace changed. Select files again. No upload was sent.');
            recovery.upload(selection);
        } catch (error) {
            uploadState({ busy: false, status: 'idle', error: error.message, receipt: null });
            syncUpload();
        }
    }

    els.retryOutputDir?.addEventListener('click', () => void allocate(currentRequest()));
    return { allocate, issue, submitUpload, renderUploadReceipt };
}
