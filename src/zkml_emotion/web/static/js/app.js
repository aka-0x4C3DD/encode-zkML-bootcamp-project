/**
 * Safe, XSS-free frontend controller using Fetch API, CSRF tokens, and async job polling.
 */
/* global Chart */
const {
    AbortController: BrowserAbort,
    clearTimeout: clearTimer,
    document: doc,
    fetch: apiFetch,
    setTimeout: setTimer,
} = globalThis;

let emotionChart = null;
let emotionRadarChart = null;
let emotionBreakdownChart = null;

const EMOTION_COLOR_MAP = new Map([
    ["joy", "#FFD700"], ["surprise", "#FF8C00"], ["neutral", "#A9A9A9"],
    ["sadness", "#1E90FF"], ["fear", "#800080"], ["anger", "#FF0000"], ["disgust", "#006400"],
]);

const HEX_COLOR_RE = /^#[0-9a-fA-F]{6}$/;

function getCsrfToken() {
    const meta = doc.querySelector('meta[name="csrf-token"]');
    return meta ? meta.getAttribute("content") || "" : "";
}

function isSyncUiMode() {
    const meta = doc.querySelector('meta[name="zkml-sync-ui"]');
    return meta !== null && meta.getAttribute("content") === "true";
}

function getEmotionColor(emotion) {
    return EMOTION_COLOR_MAP.get(emotion) || "#A9A9A9";
}

function sanitizeHexColor(candidate, fallbackEmotion) {
    if (typeof candidate === "string" && HEX_COLOR_RE.test(candidate)) {
        return candidate;
    }
    return getEmotionColor(fallbackEmotion);
}

const JOB_POLL_DEADLINE_MS = 900000;
const JOB_POLL_BASE_INTERVAL_MS = 1000;
const JOB_POLL_SLOW_INTERVAL_MS = 2000;
const JOB_POLL_MAX_TRANSIENT_ERRORS = 5;
const JOB_POLL_MAX_RATE_LIMIT_RETRIES = 12;
const JOB_POLL_RATE_LIMIT_BASE_MS = 5000;
const JOB_POLL_RATE_LIMIT_MAX_MS = 15000;
const JOB_ID_RE = /^[A-Za-z0-9_-]{8,64}$/;
const JOB_POLL_PATH_RE = /^\/api\/v1\/jobs\/([A-Za-z0-9_-]{8,64})$/;

function makeEl(tag, className, text) {
    const el = doc.createElement(tag);
    if (className) { el.className = className; }
    if (text !== undefined) { el.textContent = text; }
    return el;
}

function showAlert(message, kind, resumeHandler) {
    const alertBox = doc.getElementById("formAlert");
    alertBox.className = `alert alert-${kind}`;
    alertBox.replaceChildren();
    alertBox.appendChild(makeEl("span", "", message));
    if (typeof resumeHandler === "function") {
        const resumeBtn = makeEl("button", "btn btn-sm btn-outline-secondary ms-2", "Resume polling");
        resumeBtn.type = "button";
        resumeBtn.addEventListener("click", resumeHandler);
        alertBox.appendChild(resumeBtn);
    }
}

function clearAlert() {
    const alertBox = doc.getElementById("formAlert");
    alertBox.className = "alert d-none";
    alertBox.replaceChildren();
}

function setProgress(pct, text) {
    const bar = doc.getElementById("jobProgressBar");
    const status = doc.getElementById("jobStatusText");
    const clamped = Math.max(0, Math.min(100, Number(pct) || 0));
    bar.style.width = `${clamped}%`;
    bar.setAttribute("aria-valuenow", String(clamped));
    bar.textContent = `${clamped}%`;
    status.textContent = text || "Working...";
}

async function readJsonResponse(response) {
    const data = await response.json().catch(() => ({}));
    return { ok: response.ok, status: response.status, data };
}

function buildPostInit(payload) {
    return {
        method: "POST",
        headers: { "Content-Type": "application/json", "X-CSRFToken": getCsrfToken() },
        body: JSON.stringify(payload),
    };
}

async function postAnalyze(payload) {
    return readJsonResponse(await apiFetch("/api/v1/analyze", buildPostInit(payload)));
}

async function postAuthTest(payload) {
    return readJsonResponse(await apiFetch("/api/v1/auth/test", buildPostInit(payload)));
}

function isAborted(signal) {
    return Boolean(signal && signal.aborted);
}

function sleepMs(ms, signal) {
    if (isAborted(signal)) {
        return Promise.resolve();
    }
    return new Promise((resolve) => {
        const timer = setTimer(onDone, ms);
        function onDone() {
            if (signal) {
                signal.removeEventListener("abort", onAbort);
            }
            resolve();
        }
        function onAbort() {
            clearTimer(timer);
            resolve();
        }
        if (signal) {
            signal.addEventListener("abort", onAbort, { once: true });
        }
    });
}

function extractSafeJobId(rawJobId, rawPollUrl) {
    const direct = JOB_ID_RE.exec(String(rawJobId || ""));
    if (direct) {
        return direct[0];
    }
    const pathMatch = JOB_POLL_PATH_RE.exec(String(rawPollUrl || ""));
    if (pathMatch) {
        return pathMatch[1];
    }
    throw new Error("Invalid analysis job identifier.");
}

function makeResumableError(message) {
    const err = new Error(message);
    err.canResume = true;
    return err;
}

function parseRetryAfterMs(headerVal, rateLimitErrors) {
    const sec = Number(headerVal);
    if (Number.isFinite(sec) && sec > 0) {
        return Math.min(Math.ceil(sec * 1000), JOB_POLL_RATE_LIMIT_MAX_MS);
    }
    const backoff = JOB_POLL_RATE_LIMIT_BASE_MS * Math.min(rateLimitErrors, 3);
    return Math.min(backoff, JOB_POLL_RATE_LIMIT_MAX_MS);
}

async function fetchJobSnapshot(jobId, signal) {
    const resp = await apiFetch("/api/v1/jobs/status", {
        method: "POST",
        headers: { Accept: "application/json", "Content-Type": "application/json", "X-CSRFToken": getCsrfToken() },
        body: JSON.stringify({ job_id: extractSafeJobId(jobId, "") }),
        signal,
    });
    const retryAfter = resp.headers ? resp.headers.get("Retry-After") : null;
    const data = await resp.json().catch(() => ({}));
    return { resp, retryAfter, data };
}

function pollRetry(state, retryDelayMs) {
    return { cancelled: false, done: false, result: null, state, retryDelayMs };
}

function handleRateLimitedResponse(snapshot, state) {
    const nextRateErrors = state.rateLimitErrors + 1;
    if (nextRateErrors > JOB_POLL_MAX_RATE_LIMIT_RETRIES) {
        throw makeResumableError("Rate limit reached while polling; click 'Resume polling' to continue waiting.");
    }
    const nextState = { transientErrors: state.transientErrors, rateLimitErrors: nextRateErrors };
    return pollRetry(nextState, parseRetryAfterMs(snapshot.retryAfter, nextRateErrors));
}

function handlePollHttpError(snapshot, state) {
    const status = snapshot.resp.status;
    if (status === 429) { return handleRateLimitedResponse(snapshot, state); }
    if (status >= 500 && state.transientErrors < JOB_POLL_MAX_TRANSIENT_ERRORS) {
        return pollRetry({ transientErrors: state.transientErrors + 1, rateLimitErrors: state.rateLimitErrors }, JOB_POLL_SLOW_INTERVAL_MS);
    }
    if (status >= 500) {
        throw makeResumableError("Temporary server error while polling; click 'Resume polling' to continue waiting.");
    }
    throw new Error(snapshot.data.error || "Failed to fetch job status.");
}

function applyPollSnapshot(snapshot) {
    const { data } = snapshot;
    setProgress(typeof data.progress === "number" ? data.progress : 25, data.message ? data.message : "Processing...");
    if (data.status === "completed") { return { done: true, result: data.result }; }
    if (data.status === "failed") { throw new Error(data.error ? data.error : "Analysis failed."); }
    return { done: false, result: null };
}

async function pollOnce(jobId, state, signal) {
    let snapshot;
    try {
        snapshot = await fetchJobSnapshot(extractSafeJobId(jobId, ""), signal);
    } catch {
        if (isAborted(signal)) { return { cancelled: true, done: false, result: null, state, retryDelayMs: 0 }; }
        const nextErrors = state.transientErrors + 1;
        if (nextErrors > JOB_POLL_MAX_TRANSIENT_ERRORS) {
            throw makeResumableError("Temporary network error while polling; click 'Resume polling' to continue waiting.");
        }
        return pollRetry({ transientErrors: nextErrors, rateLimitErrors: state.rateLimitErrors }, JOB_POLL_SLOW_INTERVAL_MS);
    }
    if (!snapshot.resp.ok) { return handlePollHttpError(snapshot, state); }
    const outcome = applyPollSnapshot(snapshot);
    return { cancelled: false, done: outcome.done, result: outcome.result, state: { transientErrors: 0, rateLimitErrors: 0 }, retryDelayMs: 0 };
}

function computePollDelayMs(step, elapsed) {
    return step.retryDelayMs > 0 ? step.retryDelayMs : (elapsed > 15000 ? JOB_POLL_SLOW_INTERVAL_MS : JOB_POLL_BASE_INTERVAL_MS);
}

const CANCELLED_POLL_OUTCOME = { ok: false, cancelled: true, canResume: false, message: "" };

async function runPollLoop(jobId, signal) {
    const startedAt = Date.now();
    let pollState = { transientErrors: 0, rateLimitErrors: 0 };
    while ((Date.now() - startedAt) < JOB_POLL_DEADLINE_MS) {
        if (isAborted(signal)) { return CANCELLED_POLL_OUTCOME; }
        const step = await pollOnce(jobId, pollState, signal);
        if (step.cancelled) { return CANCELLED_POLL_OUTCOME; }
        if (step.done) { return { ok: true, cancelled: false, result: step.result }; }
        pollState = step.state;
        await sleepMs(computePollDelayMs(step, Date.now() - startedAt), signal);
    }
    return { ok: false, cancelled: false, canResume: true, message: "Analysis is still running on the server; click 'Resume polling' to continue waiting." };
}

async function pollJob(jobId, signal) {
    try {
        return await runPollLoop(jobId, signal);
    } catch (err) {
        return { ok: false, cancelled: false, canResume: Boolean(err && err.canResume), message: err instanceof Error ? err.message : "Analysis failed." };
    }
}

function getPrivacyPresentation(mode, verified, isMock) {
    if (isMock) {
        return { badgeClass: "badge bg-warning text-dark", badgeText: "MOCK ZK (NOT VERIFIED)", infoClass: "alert alert-warning small" };
    }
    if (verified) {
        return { badgeClass: "badge bg-light text-success", badgeText: `${mode.toUpperCase()} VERIFIED`, infoClass: "alert alert-info small" };
    }
    return { badgeClass: "badge bg-secondary text-white", badgeText: `${mode.toUpperCase()} (UNVERIFIED)`, infoClass: "alert alert-secondary small" };
}

function buildPrivacySummaryLines(privacy, data, mode, verified, isMock) {
    const boundary = String(privacy.privacy_boundary || "unknown");
    const execMs = privacy.execution_ms != null ? `${privacy.execution_ms} ms` : "n/a";
    const fetched = data.fetched_count ?? data.post_count;
    return [
        `Backend: ${mode} | Verified: ${verified} | Mock: ${isMock}`,
        `Privacy Boundary: ${boundary} | Backend Time: ${execMs}`,
        `Posts Fetched: ${fetched} -> Reranked & Analyzed: ${data.post_count}`,
    ];
}

function renderPrivacyBanner(data) {
    const privacy = data.privacy || {};
    const badge = doc.getElementById("privacyBadge");
    const info = doc.getElementById("privacyInfo");
    const profileBadge = doc.getElementById("modelProfileBadge");
    const mode = String(privacy.mode || "plaintext");
    const verified = Boolean(privacy.verified);
    const isMock = Boolean(privacy.is_mock);

    const profile = data.classifier_profile || "potion_8m";
    const arch = data.head_architecture || "poly_mlp_2layer";
    profileBadge.textContent = `${profile} (${arch})`;

    const style = getPrivacyPresentation(mode, verified, isMock);
    badge.className = style.badgeClass;
    badge.textContent = style.badgeText;
    info.className = style.infoClass;

    info.replaceChildren();
    for (const line of buildPrivacySummaryLines(privacy, data, mode, verified, isMock)) {
        info.appendChild(makeEl("div", "", line));
    }
}

function renderSamplePosts(data) {
    const container = doc.getElementById("sample-posts");
    container.replaceChildren();
    const posts = Array.isArray(data.sample_posts) ? data.sample_posts : [];
    const emotionsData = Array.isArray(data.emotions_data) ? data.emotions_data : [];
    const total = posts.length;
    const shown = posts.slice(0, 6);

    shown.forEach((rawPost, idx) => {
        const item = makeEl("div", "list-group-item");
        const header = makeEl("div", "d-flex justify-content-between align-items-center mb-1");
        const info = emotionsData.at(idx) || { dominant_emotion: "neutral", similarity_score: 0 };
        const simPct = Math.round((Number(info.similarity_score) || 0) * 100);
        const meta = makeEl("small", "text-muted", `Post ${idx + 1} of ${total} (sim ${simPct}%)`);
        const domEmotion = String(info.dominant_emotion || "neutral");
        const pill = makeEl("span", "badge", domEmotion);
        pill.style.backgroundColor = sanitizeHexColor(null, domEmotion);
        const textStr = String(rawPost || "");
        const body = makeEl("p", "mb-0", textStr.length > 180 ? `${textStr.slice(0, 180)}...` : textStr);

        header.appendChild(meta);
        header.appendChild(pill);
        item.appendChild(header);
        item.appendChild(body);
        container.appendChild(item);
    });

    if (total > shown.length) {
        const more = makeEl("div", "list-group-item text-center bg-light");
        more.appendChild(makeEl("small", "text-muted", `+ ${total - shown.length} additional posts analyzed`));
        container.appendChild(more);
    }
}

function renderResults(data) {
    doc.getElementById("result-question").textContent = String(data.question || "");
    doc.getElementById("result-post-count").textContent = String(data.post_count || 0);
    const overallEl = doc.getElementById("result-overall-emotion");
    const overallEmotion = String(data.overall_emotion || "neutral");
    overallEl.textContent = overallEmotion;
    overallEl.style.color = sanitizeHexColor(null, overallEmotion);

    renderPrivacyBanner(data);
    renderSamplePosts(data);
    createEmotionDonutChart("emotionChart", data);
    createEmotionRadarChart("emotionRadarChart", data);
    createEmotionBreakdownChart("emotionBreakdownChart", data);

    const resultsEl = doc.getElementById("results");
    resultsEl.style.display = "block";
    resultsEl.scrollIntoView({ behavior: "smooth", block: "start" });
}

function buildChartColors(labels, rawColors) {
    const colorList = Array.isArray(rawColors) ? rawColors : [];
    return labels.map((lbl, idx) => sanitizeHexColor(colorList.at(idx), lbl));
}

function getEntryEmotionScore(entry, emotion) {
    if (!entry || !entry.emotions || typeof entry.emotions !== "object") {
        return 0;
    }
    return new Map(Object.entries(entry.emotions)).get(emotion) || 0;
}

function createEmotionDonutChart(canvasId, data) {
    const ctx = doc.getElementById(canvasId).getContext("2d");
    if (emotionChart) { emotionChart.destroy(); }
    const countsObj = data.emotion_counts || {};
    const labels = Object.keys(countsObj);
    const colors = buildChartColors(labels, data.colors);
    emotionChart = new Chart(ctx, {
        type: "doughnut",
        data: { labels, datasets: [{ data: Object.values(countsObj), backgroundColor: colors, hoverOffset: 8 }] },
        options: {
            responsive: true,
            plugins: {
                legend: { position: "right" },
                tooltip: {
                    callbacks: {
                        label(context) {
                            const value = Number(context.raw) || 0;
                            const total = context.dataset.data.reduce((a, b) => a + b, 0);
                            const pct = total > 0 ? Math.round((value / total) * 100) : 0;
                            return `${context.label || ""}: ${value} posts (${pct}%)`;
                        },
                    },
                },
            },
        },
    });
}

function createEmotionRadarChart(canvasId, data) {
    const ctx = doc.getElementById(canvasId).getContext("2d");
    if (emotionRadarChart) { emotionRadarChart.destroy(); }
    const scoresObj = data.emotion_scores || {};
    const labels = Object.keys(scoresObj);
    const dataset = {
        label: "Mean Emotion Probability",
        data: Object.values(scoresObj),
        backgroundColor: "rgba(54, 162, 235, 0.2)",
        borderColor: "rgb(54, 162, 235)",
        pointBackgroundColor: buildChartColors(labels, data.colors),
        pointBorderColor: "#fff",
    };
    emotionRadarChart = new Chart(ctx, {
        type: "radar",
        data: { labels, datasets: [dataset] },
        options: { responsive: true, scales: { r: { beginAtZero: true, max: 1, ticks: { stepSize: 0.2 } } } },
    });
}

function createEmotionBreakdownChart(canvasId, data) {
    const ctx = doc.getElementById(canvasId).getContext("2d");
    if (emotionBreakdownChart) { emotionBreakdownChart.destroy(); }
    const items = (data.emotions_data || []).slice(0, 10);
    const datasets = Object.keys(data.emotion_scores || {}).map((emotion) => ({
        label: emotion,
        data: items.map((entry) => getEntryEmotionScore(entry, emotion)),
        backgroundColor: getEmotionColor(emotion),
    }));
    emotionBreakdownChart = new Chart(ctx, {
        type: "bar",
        data: { labels: items.map((_, idx) => `Post ${idx + 1}`), datasets },
        options: { responsive: true, scales: { x: { stacked: true }, y: { stacked: true, beginAtZero: true, max: 1 } } },
    });
}

doc.addEventListener("DOMContentLoaded", () => {
    const form = doc.getElementById("sentimentForm");
    const loader = doc.getElementById("loader");
    const submitBtn = doc.getElementById("submitBtn");
    const testAuthBtn = doc.getElementById("testAuth");

    let pollGeneration = 0;
    let activePollController = null;

    function abortActivePoll() {
        pollGeneration += 1;
        if (activePollController) {
            activePollController.abort();
            activePollController = null;
        }
    }

    function renderPollFailure(outcome, jobId) {
        if (outcome.cancelled) { return; }
        const msg = outcome.message || "Analysis failed.";
        if (outcome.canResume && jobId) {
            showAlert(msg, "warning", () => { void runPollLifecycle(jobId); });
            return;
        }
        showAlert(msg, "danger");
    }

    function handlePollOutcome(outcome, jobId) {
        if (!outcome.ok) { renderPollFailure(outcome, jobId); return; }
        if (!outcome.result || !outcome.result.post_count) {
            showAlert("No matching Bluesky posts were found for this query.", "warning");
            return;
        }
        renderResults(outcome.result);
    }

    async function runPollLifecycle(jobId) {
        abortActivePoll();
        const myGen = pollGeneration;
        const controller = new BrowserAbort();
        activePollController = controller;

        clearAlert();
        submitBtn.disabled = true;
        loader.style.display = "block";
        try {
            const outcome = await pollJob(jobId, controller.signal);
            if (myGen !== pollGeneration) {
                return;
            }
            handlePollOutcome(outcome, jobId);
        } catch (err) {
            if (myGen === pollGeneration) {
                showAlert(err instanceof Error ? err.message : "Analysis failed.", "danger");
            }
        } finally {
            if (myGen === pollGeneration) {
                activePollController = null;
                submitBtn.disabled = false;
                loader.style.display = "none";
            }
        }
    }

    function readAnalyzePayload(question) {
        return {
            question,
            limit: Number(doc.getElementById("postLimit").value) || 20,
            privacy_backend: doc.getElementById("privacyBackend").value,
            username: doc.getElementById("username").value.trim() || null,
            password: doc.getElementById("password").value || null,
        };
    }

    async function submitAndPollAnalysis(payload, submitGen) {
        try {
            if (isSyncUiMode()) {
                setProgress(35, "Running cryptographic analysis...");
            }
            const { ok, data } = await postAnalyze(payload);
            if (submitGen !== pollGeneration) { return; }
            if (!ok) { throw new Error(data.error || "Failed to execute analysis."); }
            if (typeof data.post_count === "number" && !data.job_id) {
                setProgress(100, "Analysis complete");
                handlePollOutcome({ ok: true, result: data }, "");
                submitBtn.disabled = false;
                loader.style.display = "none";
                return;
            }
            await runPollLifecycle(extractSafeJobId(data.job_id, data.poll_url));
        } catch (err) {
            if (submitGen !== pollGeneration) { return; }
            showAlert(err instanceof Error ? err.message : "Analysis failed.", "danger");
            submitBtn.disabled = false;
            loader.style.display = "none";
        }
    }

    form.addEventListener("submit", async (event) => {
        event.preventDefault();
        clearAlert();
        const question = doc.getElementById("question").value.trim();
        if (!question) {
            showAlert("Please enter a question or topic to analyze.", "warning");
            return;
        }
        abortActivePoll();
        const submitGen = pollGeneration;
        submitBtn.disabled = true;
        loader.style.display = "block";
        doc.getElementById("results").style.display = "none";
        setProgress(10, "Submitting job...");
        await submitAndPollAnalysis(readAnalyzePayload(question), submitGen);
    });

    testAuthBtn.addEventListener("click", async () => {
        clearAlert();
        const username = doc.getElementById("username").value.trim();
        const password = doc.getElementById("password").value;
        if (!username || !password) {
            showAlert("Provide both Bluesky handle and app password to test.", "warning");
            return;
        }
        testAuthBtn.disabled = true;
        try {
            const { ok, data } = await postAuthTest({ username, password });
            showAlert(
                ok ? "Authentication successful." : data.error || "Authentication failed.",
                ok ? "success" : "danger"
            );
        } finally {
            testAuthBtn.disabled = false;
        }
    });
});
