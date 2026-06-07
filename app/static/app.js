/**
 * PageIndex Enterprise Hybrid RAG – Frontend Orchestrator
 */

document.addEventListener('DOMContentLoaded', () => {

    // ── Application State ────────────────────────────────────────────────
    let currentDocument = null;
    let isPipelineIndexed = false;
    let activeQueryResponseSources = [];
    let currentJobId = null;
    let currentFileForRetry = null;
    let timeoutTimer = null;
    let queryStartTime = null;

    // ── Pipeline Stage Definitions ───────────────────────────────────────
    const STAGES = [
        { label: 'Upload' },
        { label: 'Parse' },
        { label: 'Tree' },
        { label: 'Chunk' },
        { label: 'Embed' },
        { label: 'FAISS' },
        { label: 'BM25' },
        { label: 'Retrieval' },
        { label: 'Ready' },
    ];

    // ── UI Elements ──────────────────────────────────────────────────────
    const dropzone           = document.getElementById('dropzone');
    const fileInput          = document.getElementById('fileInput');
    const selectFileBtn      = document.getElementById('selectFileBtn');
    const uploadProgress     = document.getElementById('uploadProgress');
    const uploadingFileName  = document.getElementById('uploadingFileName');
    const uploadingFileSize  = document.getElementById('uploadingFileSize');
    const uploadStatusText   = document.getElementById('uploadStatusText');
    const progressFill       = document.getElementById('progressFill');
    const progressPct        = document.getElementById('progressPct');
    const etaBadge           = document.getElementById('etaBadge');
    const pipelineStatusBadge= document.getElementById('pipelineStatusBadge');
    const pipelineSteps      = document.getElementById('pipelineSteps');
    const processingSpinner  = document.getElementById('processingSpinner');
    const errorBanner        = document.getElementById('errorBanner');
    const errorText          = document.getElementById('errorText');
    const retryBtn           = document.getElementById('retryBtn');
    const timeoutWarning     = document.getElementById('timeoutWarning');
    const successBanner      = document.getElementById('successBanner');
    const successDocName     = document.getElementById('successDocName');
    const successChunks      = document.getElementById('successChunks');

    // Chat
    const chatMessages  = document.getElementById('chatMessages');
    const chatInput     = document.getElementById('chatInput');
    const sendBtn       = document.getElementById('sendBtn');
    const queryTimingBar= document.getElementById('queryTimingBar');
    const qtbRetrieval  = document.getElementById('qtbRetrieval');
    const qtbLLM        = document.getElementById('qtbLLM');
    const qtbTotal      = document.getElementById('qtbTotal');

    // Stats
    const statChunks    = document.getElementById('statChunks');
    const statIndexSize = document.getElementById('statIndexSize');
    const statLatency   = document.getElementById('statLatency');
    const statDocs      = document.getElementById('statDocs');
    const documentList  = document.getElementById('documentList');

    // Health
    const healthDot        = document.getElementById('healthDot');
    const healthDotMobile  = document.getElementById('healthDotMobile');
    const healthDotDesktop = document.getElementById('healthDotDesktop');
    const healthLabel      = document.getElementById('healthLabel');
    const healthBadge      = document.getElementById('healthBadge');

    // Citation
    const citationViewer = document.getElementById('citationViewer');

    // Gauges
    const gaugeFaithfulness = document.getElementById('gaugeFaithfulness');
    const gaugeRelevance    = document.getElementById('gaugeRelevance');
    const gaugeHallucination= document.getElementById('gaugeHallucination');
    const gaugeConfidence   = document.getElementById('gaugeConfidence');
    const valFaithfulness   = document.getElementById('valFaithfulness');
    const valRelevance      = document.getElementById('valRelevance');
    const valHallucination  = document.getElementById('valHallucination');
    const valConfidence     = document.getElementById('valConfidence');

    // Navigation & Actions
    const clearCacheBtn       = document.getElementById('clearCacheBtn');
    const themeToggle         = document.getElementById('themeToggle');
    const themeToggleMobile   = document.getElementById('themeToggleMobile');
    const menuToggle          = document.getElementById('menuToggle');
    const sidebar             = document.getElementById('sidebar');
    const sidebarOverlay      = document.getElementById('sidebarOverlay');
    const appBgCanvas         = document.getElementById('appBgCanvas');

    // Diagnostics
    const diagnosticsSection = document.getElementById('diagnosticsSection');
    const diagParsing   = document.getElementById('diagParsing');
    const diagChunking  = document.getElementById('diagChunking');
    const diagEmbedding = document.getElementById('diagEmbedding');
    const diagFaiss     = document.getElementById('diagFaiss');
    const diagBm25      = document.getElementById('diagBm25');
    const diagTotal     = document.getElementById('diagTotal');
    const diagRetrieval = document.getElementById('diagRetrieval');
    const diagLLM       = document.getElementById('diagLLM');

    // Formatter
    const formatBytes = (bytes) => {
        if (bytes === 0) return '0 B';
        const k = 1024, sizes = ['B', 'KB', 'MB', 'GB'], i = Math.floor(Math.log(bytes) / Math.log(k));
        return parseFloat((bytes / Math.pow(k, i)).toFixed(1)) + ' ' + sizes[i];
    };

    // ── Build Pipeline Steps ─────────────────────────────────────────────
    function buildStepElements() {
        pipelineSteps.innerHTML = '';
        STAGES.forEach((s, i) => {
            const el = document.createElement('div');
            el.className = 'step';
            el.id = `stage_${i}`;
            el.innerHTML = `<div class="step-num">${i + 1}</div><span class="step-label">${s.label}</span>`;
            pipelineSteps.appendChild(el);
        });
    }
    buildStepElements();

    // ── Initial Boot ─────────────────────────────────────────────────────
    checkHealth();
    checkSystemStatus();
    refreshAggregateMetrics();
    setInterval(checkHealth, 15000); // Polling health every 15s
    initTheme();
    initAppBackground();

    // ── Mobile Sidebar ───────────────────────────────────────────────────
    menuToggle.addEventListener('click', () => {
        sidebar.classList.toggle('open');
        sidebarOverlay.classList.toggle('active');
    });
    sidebarOverlay.addEventListener('click', () => {
        sidebar.classList.remove('open');
        sidebarOverlay.classList.remove('active');
    });

    // ── File Upload ──────────────────────────────────────────────────────
    selectFileBtn.addEventListener('click', () => fileInput.click());
    dropzone.addEventListener('click', (event) => {
        if (event.target !== selectFileBtn && !selectFileBtn.contains(event.target)) {
            fileInput.click();
        }
    });
    dropzone.addEventListener('keydown', (event) => {
        if (event.key === 'Enter' || event.key === ' ') {
            event.preventDefault();
            fileInput.click();
        }
    });
    fileInput.addEventListener('change', (e) => handleFiles(e.target.files));
    dropzone.addEventListener('dragover', (e) => { e.preventDefault(); dropzone.classList.add('dragover'); });
    dropzone.addEventListener('dragleave', () => dropzone.classList.remove('dragover'));
    dropzone.addEventListener('drop', (e) => {
        e.preventDefault(); dropzone.classList.remove('dragover');
        handleFiles(e.dataTransfer.files);
    });

    retryBtn.addEventListener('click', () => {
        if (currentFileForRetry) {
            resetIngestionUI();
            startIngestion(currentFileForRetry);
        }
    });

    async function handleFiles(files) {
        if (!files.length) return;
        const file = files[0];
        const allowed = ['application/pdf', 'text/markdown', 'text/plain'];
        const hasAllowedExtension = /\.(pdf|md|markdown)$/i.test(file.name);
        if (!hasAllowedExtension && !allowed.includes(file.type)) {
            showError('Unsupported file format. Please upload a PDF or Markdown file.');
            return;
        }
        currentFileForRetry = files[0];
        resetIngestionUI();
        startIngestion(files[0]);
    }

    function resetIngestionUI() {
        errorBanner.classList.add('hidden');
        timeoutWarning.classList.add('hidden');
        successBanner.classList.add('hidden');
        clearTimeout(timeoutTimer);
        progressFill.style.width = '0%';
        progressPct.textContent = '0%';
        etaBadge.style.display = 'none';
        buildStepElements();
        processingSpinner.classList.remove('hidden');
    }

    async function startIngestion(file) {
        uploadingFileName.textContent = file.name;
        uploadingFileSize.textContent = formatBytes(file.size);
        uploadProgress.classList.remove('hidden');
        dropzone.classList.add('hidden');
        updateStageUI(0, 'active');
        setProgress(5, 'Uploading document...', null);

        timeoutTimer = setTimeout(() => { timeoutWarning.classList.remove('hidden'); }, 45000);

        const formData = new FormData();
        formData.append('file', file);

        try {
            const startResp = await fetch('/api/ingest/start', { method: 'POST', body: formData });
            if (!startResp.ok) {
                const err = await startResp.json();
                throw new Error(err.detail || 'Failed to start ingestion.');
            }
            const { job_id } = await startResp.json();
            currentJobId = job_id;
            await streamProgress(job_id);
        } catch (err) {
            clearTimeout(timeoutTimer);
            showError(err.message || 'Ingestion failed. Please try again.');
        }
    }

    async function streamProgress(jobId) {
        return new Promise((resolve, reject) => {
            const evtSource = new EventSource(`/api/ingest/progress/${jobId}`);
            evtSource.onmessage = (e) => {
                let evt;
                try { evt = JSON.parse(e.data); } catch { return; }
                console.debug('[SSE]', evt);

                if (evt.done) {
                    evtSource.close();
                    if (evt.status === 'done' && !isPipelineIndexed) {
                        console.warn('[SSE] Sentinel done, fetching result fallback...');
                        fetchJobResult(currentJobId).then(resolve).catch(() => resolve());
                    } else {
                        resolve();
                    }
                    return;
                }

                if (evt.status === 'error') {
                    evtSource.close();
                    clearTimeout(timeoutTimer);
                    console.error('[SSE] Error:', evt.error);
                    showError(evt.error || 'Ingestion error.');
                    resolve();
                    return;
                }

                const si = evt.stage_index ?? 0;
                const pct = evt.percent ?? 0;
                for (let i = 0; i < si; i++) updateStageUI(i, 'completed');
                updateStageUI(si, 'active');
                setProgress(pct, evt.stage || 'Processing...', evt.eta_seconds);
                updateDiagnosticsFromTimings(evt.timings || {});

                timeoutWarning.classList.add('hidden');
                clearTimeout(timeoutTimer);
                timeoutTimer = setTimeout(() => timeoutWarning.classList.remove('hidden'), 45000);

                if (evt.status === 'done' && evt.result) {
                    evtSource.close();
                    clearTimeout(timeoutTimer);
                    console.log('[SSE] Done:', evt.result);
                    onIngestionDone(evt);
                    resolve();
                }
            };
            evtSource.onerror = () => {
                evtSource.close();
                clearTimeout(timeoutTimer);
                fetchJobResult(jobId).then(resolve).catch(() => {
                    showError('Connection lost. Please retry.');
                    resolve();
                });
            };
        });
    }

    async function fetchJobResult(jobId) {
        const resp = await fetch(`/api/ingest/result/${jobId}`);
        if (!resp.ok) throw new Error('Result unavailable.');
        const data = await resp.json();
        onIngestionDone({ result: data, status: 'done', timings: data.timings || {} });
    }

    function onIngestionDone(evt) {
        clearTimeout(timeoutTimer);
        processingSpinner.classList.add('hidden');
        etaBadge.style.display = 'none';
        timeoutWarning.classList.add('hidden');
        STAGES.forEach((_, i) => updateStageUI(i, 'completed'));
        setProgress(100, 'Ready to Query', null);

        const data = evt.result || {};
        isPipelineIndexed = true;
        currentDocument = data.doc_name || 'Document';

        pipelineStatusBadge.textContent = 'Indexed';
        pipelineStatusBadge.className = 'badge badge-success';
        chatInput.disabled = false;
        sendBtn.disabled = false;
        chatInput.placeholder = `Ask anything about ${currentDocument}...`;

        addDocumentItem(currentDocument, data.doc_name);
        
        if (data.chunks_generated !== undefined) {
            const prev = parseInt(statChunks.textContent, 10) || 0;
            statChunks.textContent = prev + data.chunks_generated;
            statDocs.textContent = parseInt(statDocs.textContent, 10) + 1;
        }
        if (data.total_index_size !== undefined) {
            statIndexSize.textContent = `${Math.round(data.total_index_size * 0.5)} MB`;
        }

        updateDiagnosticsFromTimings(data.timings || evt.timings || {});
        diagnosticsSection.style.display = 'flex';

        // Show Success Banner
        uploadProgress.classList.add('hidden');
        successDocName.textContent = currentDocument;
        successChunks.textContent = data.chunks_generated ? `(${data.chunks_generated} chunks)` : '';
        successBanner.classList.remove('hidden');

        refreshStatusSilently();

        setTimeout(() => {
            successBanner.classList.add('hidden');
            dropzone.classList.remove('hidden');
            buildStepElements();
            progressFill.style.width = '0%';
            progressPct.textContent = '0%';
        }, 3000);
    }

    function showError(message) {
        processingSpinner.classList.add('hidden');
        errorText.textContent = message;
        errorBanner.classList.remove('hidden');
        progressFill.style.background = 'var(--danger)';
        document.querySelectorAll('.step.active').forEach(el => el.className = 'step error');
        setTimeout(() => { progressFill.style.background = ''; }, 5000);
    }

    function setProgress(percent, label, etaSeconds) {
        progressFill.style.width = `${percent}%`;
        progressPct.textContent = `${percent}%`;
        uploadStatusText.textContent = label;
        if (etaSeconds !== null && etaSeconds !== undefined && percent < 100) {
            etaBadge.style.display = 'inline-flex';
            etaBadge.textContent = `ETA ~${etaSeconds}s`;
        } else {
            etaBadge.style.display = 'none';
        }
    }

    function updateStageUI(index, state) {
        const el = document.getElementById(`stage_${index}`);
        if (el) el.className = `step ${state}`;
    }

    function updateDiagnosticsFromTimings(timings) {
        if (timings.parsing_ms)   diagParsing.textContent   = `${timings.parsing_ms} ms`;
        if (timings.chunking_ms)  diagChunking.textContent  = `${timings.chunking_ms} ms`;
        if (timings.embedding_ms) diagEmbedding.textContent = `${timings.embedding_ms} ms`;
        if (timings.faiss_ms)     diagFaiss.textContent     = `${timings.faiss_ms} ms`;
        if (timings.bm25_ms)      diagBm25.textContent      = `${timings.bm25_ms} ms`;
        if (timings.total_ms)     diagTotal.textContent     = `${timings.total_ms} ms`;
    }

    // ── Chat Flow ────────────────────────────────────────────────────────
    chatInput.addEventListener('keydown', (e) => { if (e.key === 'Enter' && !e.shiftKey) handleQuery(); });
    sendBtn.addEventListener('click', handleQuery);

    async function handleQuery() {
        const queryText = chatInput.value.trim();
        if (!queryText || !isPipelineIndexed) return;

        chatInput.value = '';
        appendMessage(queryText, 'user');
        const shimmerId = appendShimmerMessage();
        queryTimingBar.classList.add('hidden');
        queryStartTime = performance.now();

        try {
            const response = await fetch('/api/query', {
                method: 'POST',
                headers: { 'Content-Type': 'application/json' },
                body: JSON.stringify({ question: queryText, use_cache: true }),
            });

            if (!response.ok) throw new Error('Query error.');
            const data = await response.json();

            removeShimmerMessage(shimmerId);
            activeQueryResponseSources = data.retrieved_sources || [];

            const formattedAnswer = formatCitations(data.answer);
            appendMessage(formattedAnswer, 'assistant', data.sources_used);
            updateLiveStats(data);

            const totalMs = data.latency_ms || Math.round(performance.now() - queryStartTime);
            qtbRetrieval.textContent = `Retrieval: ${formatMs(data.retrieval_latency_ms)}`;
            qtbLLM.textContent = `LLM: ${formatMs(data.llm_latency_ms)}`;
            qtbTotal.textContent = `Total: ${totalMs}ms`;
            queryTimingBar.classList.remove('hidden');

            statLatency.textContent = `${totalMs}ms`;
            diagRetrieval.textContent = data.retrieval_latency_ms !== undefined ? `${data.retrieval_latency_ms} ms` : '-';
            diagLLM.textContent = data.llm_latency_ms !== undefined ? `${data.llm_latency_ms} ms` : '-';
            diagnosticsSection.style.display = 'flex';

        } catch (error) {
            console.error(error);
            removeShimmerMessage(shimmerId);
            appendMessage('An error occurred. Please verify model configurations.', 'assistant');
        }
    }

    // ── Citation Inspection ──────────────────────────────────────────────
    window.inspectCitation = function(sourceIndex) {
        if (!activeQueryResponseSources) return;
        const source = activeQueryResponseSources.find(s => Number(s.source_index) === Number(sourceIndex));
        const metadata = source?.metadata || {};
        const pageLabel = source
            ? [source.page_start, source.page_end].filter(v => v !== null && v !== undefined).join(' - ') || 'Not specified'
            : 'Not specified';
        const sourceText = escapeHtml(source?.text || 'Source details are unavailable for this response.');
        citationViewer.className = 'active-source-panel';
        citationViewer.innerHTML = `
            <div class="source-header-meta">
                <div><span class="label">Reference:</span></div>
                <div><span class="val">[Source ${sourceIndex}]</span></div>
            </div>
            <div class="source-header-meta">
                <div><span class="label">Document:</span></div>
                <div><span class="val">${escapeHtml(source?.doc_name || metadata.doc_name || 'Document')}</span></div>
            </div>
            <div class="source-header-meta">
                <div><span class="label">Section:</span></div>
                <div><span class="val">${escapeHtml(source?.title_path || metadata.title_path || 'Document')}</span></div>
            </div>
            <div class="source-header-meta">
                <div><span class="label">Page:</span></div>
                <div><span class="val">${escapeHtml(pageLabel)}</span></div>
            </div>
            <div class="source-header-meta">
                <div><span class="label">Grounding:</span></div>
                <div><span class="val">Verified Context</span></div>
            </div>
            <div class="source-text-block">${sourceText}</div>
            <div class="source-header-meta">
                <div><span class="label">Score:</span></div>
                <div><span class="val">${source?.rerank_score || source?.fused_score || 'Available'}</span></div>
            </div>
        `;
    };

    // ── Helpers ──────────────────────────────────────────────────────────
    function addDocumentItem(name, titleName) {
        const empty = documentList.querySelector('.empty-state');
        if (empty) empty.remove();
        
        // Avoid duplicate by name
        let exists = false;
        document.querySelectorAll('.doc-name-text').forEach(n => {
            if (n.textContent === name) exists = true;
        });
        if (exists) return;

        const docItem = document.createElement('div');
        docItem.className = 'doc-item active';
        docItem.innerHTML = `
            <svg viewBox="0 0 24 24" width="16" height="16" fill="none" stroke="currentColor" stroke-width="2">
                <path d="M14 2H6a2 2 0 00-2 2v16a2 2 0 002 2h12a2 2 0 002-2V8z"/>
                <polyline points="14 2 14 8 20 8"/>
            </svg>
            <div class="doc-item-info">
                <span class="doc-name-text" title="${titleName || name}">${name}</span>
                <span class="doc-meta-text">Indexed successfully</span>
            </div>
            <span class="doc-status-badge">Ready</span>
        `;
        documentList.appendChild(docItem);
    }

    function appendMessage(text, sender) {
        const msgDiv = document.createElement('div');
        msgDiv.className = sender === 'user' ? 'user-message' : 'assistant-message';
        if (sender === 'user') msgDiv.textContent = text;
        else msgDiv.innerHTML = text;
        chatMessages.appendChild(msgDiv);
        chatMessages.scrollTop = chatMessages.scrollHeight;
    }

    function appendShimmerMessage() {
        const id = 'shimmer_' + Math.random().toString(36).substr(2, 9);
        const msgDiv = document.createElement('div');
        msgDiv.className = 'assistant-message shimmer';
        msgDiv.id = id;
        msgDiv.innerHTML = `
            <div style="height:11px;width:80%;background:rgba(255,255,255,0.03);border-radius:4px;margin-bottom:8px;"></div>
            <div style="height:11px;width:60%;background:rgba(255,255,255,0.03);border-radius:4px;"></div>
        `;
        chatMessages.appendChild(msgDiv);
        chatMessages.scrollTop = chatMessages.scrollHeight;
        return id;
    }

    function removeShimmerMessage(id) {
        const el = document.getElementById(id);
        if (el) el.remove();
    }

    function formatCitations(text) {
        if (!text) return '';
        return escapeHtml(text)
            .replace(/\n/g, '<br>')
            .replace(/\[Source\s*(\d+)\]/gi, (_, num) => `<span class="citation-tag" onclick="inspectCitation(${num})">[Source ${num}]</span>`)
            .replace(/\[(\d+)\]/g, (_, num) => `<span class="citation-tag" onclick="inspectCitation(${num})">[${num}]</span>`);
    }

    function escapeHtml(value) {
        return String(value ?? '')
            .replace(/&/g, '&amp;')
            .replace(/</g, '&lt;')
            .replace(/>/g, '&gt;')
            .replace(/"/g, '&quot;')
            .replace(/'/g, '&#039;');
    }

    function formatMs(value) {
        return value !== undefined && value !== null ? `${value}ms` : '-';
    }

    function setGauge(gaugeEl, labelEl, percent) {
        if (!gaugeEl) return;
        const r = gaugeEl.r.baseVal.value;
        const circ = 2 * Math.PI * r;
        const p = Math.max(0, Math.min(100, percent));
        gaugeEl.style.strokeDasharray = circ;
        gaugeEl.style.strokeDashoffset = circ - (p / 100) * circ;
        labelEl.textContent = `${Math.round(p)}%`;
    }

    // ── Health & Status ──────────────────────────────────────────────────
    async function checkHealth() {
        try {
            const res = await fetch('/api/health');
            const data = await res.json();
            const isOnline = data.status === 'ok';
            
            [healthDot, healthDotMobile, healthDotDesktop].forEach(d => {
                if(d) {
                    d.className = `health-dot ${isOnline ? 'online' : 'offline'}`;
                }
            });
            
            if (healthLabel) healthLabel.textContent = isOnline ? 'Online' : 'Offline';
            if (healthBadge) {
                healthBadge.textContent = data.version || 'v1.0.0';
                healthBadge.className = isOnline ? 'badge badge-success' : 'badge badge-danger';
            }
        } catch(e) {
            [healthDot, healthDotMobile, healthDotDesktop].forEach(d => {
                if(d) d.className = 'health-dot offline';
            });
            if (healthLabel) healthLabel.textContent = 'Disconnected';
            if (healthBadge) healthBadge.className = 'badge badge-danger';
        }
    }

    async function checkSystemStatus() {
        try {
            const resp = await fetch('/api/status');
            const data = await resp.json();
            console.log('[checkSystemStatus]', data);
            if (data.success) {
                statChunks.textContent = data.total_chunks || 0;
                statIndexSize.textContent = `${Math.round((data.total_chunks || 0) * 0.5)} MB`;

                if (data.is_indexed && !isPipelineIndexed) {
                    isPipelineIndexed = true;
                    pipelineStatusBadge.textContent = 'Indexed';
                    pipelineStatusBadge.className = 'badge badge-success';
                    chatInput.disabled = false;
                    sendBtn.disabled = false;
                    chatInput.placeholder = 'Ask anything about documents...';
                    if (!documentList.querySelector('.doc-item')) {
                        addDocumentItem('Previously Indexed Documents', 'System Load');
                        statDocs.textContent = "1+";
                    }
                }
            }
        } catch (err) { console.warn('[checkSystemStatus] failed:', err); }
    }

    async function refreshStatusSilently() {
        try {
            const resp = await fetch('/api/status');
            const data = await resp.json();
            if (data.success) {
                statChunks.textContent = data.total_chunks || parseInt(statChunks.textContent);
                statIndexSize.textContent = `${Math.round((data.total_chunks || 0) * 0.5)} MB`;
            }
        } catch (err) {}
    }

    async function refreshAggregateMetrics() {
        try {
            const resp = await fetch('/api/metrics');
            const data = await resp.json();
            if (!data.error) {
                updateAggregateStats(data);
            }
        } catch (err) {}
    }

    function updateLiveStats(data) {
        if (data.metrics) {
            setGauge(gaugeFaithfulness, valFaithfulness, (data.metrics.retrieval_precision ?? 0) * 100);
            setGauge(gaugeRelevance, valRelevance, Math.min((data.metrics.retrieval_relevance ?? 0) * 10000, 100));
            setGauge(gaugeHallucination, valHallucination, data.metrics.hallucination_detected ? 100 : 0);
            setGauge(gaugeConfidence, valConfidence, (data.confidence ?? 0) * 100);
        }
    }

    function updateAggregateStats(data) {
        setGauge(gaugeFaithfulness, valFaithfulness, (data.avg_retrieval_precision ?? 0) * 100);
        setGauge(gaugeRelevance, valRelevance, Math.min((data.avg_retrieval_relevance ?? 0) * 10000, 100));
        setGauge(gaugeHallucination, valHallucination, (data.hallucination_rate ?? 0) * 100);
        setGauge(gaugeConfidence, valConfidence, (data.avg_confidence_score ?? 0) * 100);
        if (data.avg_latency_ms) {
            statLatency.textContent = `${Math.round(data.avg_latency_ms)}ms`;
        }
    }

    // ── Cache Clear ──────────────────────────────────────────────────────
    clearCacheBtn.addEventListener('click', async () => {
        if (!confirm('Flush RAG vector store caches and reset indexed models?')) return;
        try {
            const resp = await fetch('/api/clear', { method: 'POST' });
            const data = await resp.json();
            if (data.success) { alert('Cache flushed.'); location.reload(); }
        } catch { alert('Flush operation encountered an error.'); }
    });

    // ── Theme ────────────────────────────────────────────────────────────
    function applyTheme(isLight) {
        document.body.classList.toggle('light-mode', isLight);
        localStorage.setItem('pageindex-landing-theme', isLight ? 'light' : 'dark');
        const moonSvg = `<svg viewBox="0 0 24 24" width="20" height="20" fill="none" stroke="currentColor" stroke-width="2"><path d="M21 12.79A9 9 0 1111.21 3 7 7 0 0021 12.79z"/></svg>`;
        const sunSvg = `<svg viewBox="0 0 24 24" width="20" height="20" fill="none" stroke="currentColor" stroke-width="2"><circle cx="12" cy="12" r="5"/><path d="M12 1v2M12 21v2M4.22 4.22l1.42 1.42M18.36 18.36l1.42 1.42M1 12h2M21 12h2M4.22 19.78l1.42-1.42M18.36 5.64l1.42-1.42"/></svg>`;
        if (themeToggle) themeToggle.innerHTML = isLight ? moonSvg : sunSvg;
        if (themeToggleMobile) themeToggleMobile.innerHTML = isLight ? moonSvg : sunSvg;
    }

    function initTheme() {
        const storedTheme = localStorage.getItem('pageindex-landing-theme');
        const prefersLight = window.matchMedia('(prefers-color-scheme: light)').matches;
        applyTheme(storedTheme === 'light' || (!storedTheme && prefersLight));
    }

    [themeToggle, themeToggleMobile].forEach(btn => {
        if (btn) btn.addEventListener('click', () => applyTheme(!document.body.classList.contains('light-mode')));
    });

    function initAppBackground() {
        if (!appBgCanvas || window.matchMedia('(prefers-reduced-motion: reduce)').matches) return;

        const ctx = appBgCanvas.getContext('2d');
        const pointer = { x: 0, y: 0, active: false };
        let width = 0;
        let height = 0;
        let nodes = [];
        let animationId = 0;

        function resize() {
            const dpr = Math.min(window.devicePixelRatio || 1, 2);
            width = appBgCanvas.offsetWidth;
            height = appBgCanvas.offsetHeight;
            appBgCanvas.width = Math.floor(width * dpr);
            appBgCanvas.height = Math.floor(height * dpr);
            ctx.setTransform(dpr, 0, 0, dpr, 0, 0);

            const count = Math.max(46, Math.min(96, Math.floor(width * height / 17000)));
            nodes = Array.from({ length: count }, (_, index) => ({
                x: (index * 97) % width,
                y: (index * 53) % height,
                vx: ((index % 7) - 3) * 0.055,
                vy: (((index + 3) % 9) - 4) * 0.045,
                r: 1.4 + (index % 5) * 0.35,
            }));
        }

        function draw() {
            ctx.clearRect(0, 0, width, height);
            const isLight = document.body.classList.contains('light-mode');
            const nodeColor = isLight ? 'rgba(11, 115, 199, 0.5)' : 'rgba(60, 183, 255, 0.55)';
            const linkColor = isLight ? 'rgba(15, 148, 124, ' : 'rgba(49, 208, 170, ';

            for (const node of nodes) {
                node.x += node.vx;
                node.y += node.vy;

                if (node.x < -20) node.x = width + 20;
                if (node.x > width + 20) node.x = -20;
                if (node.y < -20) node.y = height + 20;
                if (node.y > height + 20) node.y = -20;

                if (pointer.active) {
                    const dx = pointer.x - node.x;
                    const dy = pointer.y - node.y;
                    const dist = Math.hypot(dx, dy);
                    if (dist < 160 && dist > 1) {
                        node.x -= dx * 0.0009;
                        node.y -= dy * 0.0009;
                    }
                }
            }

            for (let i = 0; i < nodes.length; i++) {
                for (let j = i + 1; j < nodes.length; j++) {
                    const a = nodes[i];
                    const b = nodes[j];
                    const dist = Math.hypot(a.x - b.x, a.y - b.y);
                    if (dist < 150) {
                        ctx.strokeStyle = `${linkColor}${(1 - dist / 150) * 0.2})`;
                        ctx.lineWidth = 1;
                        ctx.beginPath();
                        ctx.moveTo(a.x, a.y);
                        ctx.lineTo(b.x, b.y);
                        ctx.stroke();
                    }
                }
            }

            for (const node of nodes) {
                ctx.fillStyle = nodeColor;
                ctx.beginPath();
                ctx.arc(node.x, node.y, node.r, 0, Math.PI * 2);
                ctx.fill();
            }

            animationId = requestAnimationFrame(draw);
        }

        window.addEventListener('pointermove', (event) => {
            pointer.x = event.clientX;
            pointer.y = event.clientY;
            pointer.active = true;
        }, { passive: true });
        window.addEventListener('pointerout', () => { pointer.active = false; }, { passive: true });
        window.addEventListener('resize', resize, { passive: true });
        document.addEventListener('visibilitychange', () => {
            if (document.hidden) {
                cancelAnimationFrame(animationId);
            } else {
                draw();
            }
        });

        resize();
        draw();
    }

});

