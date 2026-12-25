/**
 * Safe, XSS-free frontend controller using Fetch API, CSRF tokens, and async job polling.
 */

let emotionChart = null;
let emotionRadarChart = null;
let emotionBreakdownChart = null;

const EMOTION_COLOR_MAP = {
    joy: "#FFD700",
    surprise: "#FF8C00",
    neutral: "#A9A9A9",
    sadness: "#1E90FF",
    fear: "#800080",
    anger: "#FF0000",
    disgust: "#006400",
};

const HEX_COLOR_RE = /^#[0-9a-fA-F]{6}$/;

function getCsrfToken() {
    const meta = document.querySelector('meta[name="csrf-token"]');
    return meta ? meta.getAttribute("content") || "" : "";
}

function getEmotionColor(emotion) {
    return EMOTION_COLOR_MAP[emotion] || "#A9A9A9";
}

function sanitizeHexColor(candidate, fallbackEmotion) {
    if (typeof candidate === "string" && HEX_COLOR_RE.test(candidate)) {
        return candidate;
    }
    return getEmotionColor(fallbackEmotion);
}

function showAlert(message, kind) {
    const alertBox = document.getElementById("formAlert");
    alertBox.className = `alert alert-${kind}`;
    alertBox.textContent = message;
}

function clearAlert() {
    const alertBox = document.getElementById("formAlert");
    alertBox.className = "alert d-none";
    alertBox.textContent = "";
}

function setProgress(pct, text) {
    const bar = document.getElementById("jobProgressBar");
    const status = document.getElementById("jobStatusText");
    const clamped = Math.max(0, Math.min(100, Number(pct) || 0));
    bar.style.width = `${clamped}%`;
    bar.setAttribute("aria-valuenow", String(clamped));
    bar.textContent = `${clamped}%`;
    status.textContent = text || "Working...";
}

async function postJson(url, payload) {
    const response = await fetch(url, {
        method: "POST",
        headers: {
            "Content-Type": "application/json",
            "X-CSRFToken": getCsrfToken(),
        },
        body: JSON.stringify(payload),
    });
    const data = await response.json().catch(() => ({}));
    return { ok: response.ok, status: response.status, data };
}

async function pollJob(pollUrl) {
    for (let attempt = 0; attempt < 180; attempt += 1) {
        const resp = await fetch(pollUrl, { headers: { Accept: "application/json" } });
        const data = await resp.json().catch(() => ({}));
        if (!resp.ok) {
            throw new Error(data.error || "Failed to fetch job status.");
        }
        setProgress(data.progress || 25, data.message || "Processing...");
        if (data.status === "completed") {
            return data.result;
        }
        if (data.status === "failed") {
            throw new Error(data.error || "Analysis failed.");
        }
        await new Promise((resolve) => setTimeout(resolve, 600));
    }
    throw new Error("Analysis timed out waiting for background worker.");
}

function renderPrivacyBanner(data) {
    const privacy = data.privacy || {};
    const badge = document.getElementById("privacyBadge");
    const info = document.getElementById("privacyInfo");
    const profileBadge = document.getElementById("modelProfileBadge");

    const mode = String(privacy.mode || "plaintext");
    const verified = Boolean(privacy.verified);
    const isMock = Boolean(privacy.is_mock);
    const boundary = String(privacy.privacy_boundary || "unknown");
    const execMs = privacy.execution_ms != null ? `${privacy.execution_ms} ms` : "n/a";

    profileBadge.textContent = `${data.classifier_profile || "potion_8m"} (${data.head_architecture || "poly_mlp_2layer"})`;

    if (isMock) {
        badge.className = "badge bg-warning text-dark";
        badge.textContent = "MOCK ZK (NOT VERIFIED)";
        info.className = "alert alert-warning small";
    } else if (verified) {
        badge.className = "badge bg-light text-success";
        badge.textContent = `${mode.toUpperCase()} VERIFIED`;
        info.className = "alert alert-info small";
    } else {
        badge.className = "badge bg-secondary text-white";
        badge.textContent = `${mode.toUpperCase()} (UNVERIFIED)`;
        info.className = "alert alert-secondary small";
    }

    info.replaceChildren();
    const lines = [
        `Backend: ${mode} | Verified: ${verified} | Mock: ${isMock}`,
        `Privacy Boundary: ${boundary} | Backend Time: ${execMs}`,
        `Posts Fetched: ${data.fetched_count ?? data.post_count} -> Reranked & Analyzed: ${data.post_count}`,
    ];
    for (const line of lines) {
        const div = document.createElement("div");
        div.textContent = line;
        info.appendChild(div);
    }
}

function renderSamplePosts(data) {
    const container = document.getElementById("sample-posts");
    container.replaceChildren();

    const posts = Array.isArray(data.sample_posts) ? data.sample_posts : [];
    const emotionsData = Array.isArray(data.emotions_data) ? data.emotions_data : [];
    const total = posts.length;
    const shown = posts.slice(0, 6);

    shown.forEach((rawPost, idx) => {
        const item = document.createElement("div");
        item.className = "list-group-item";

        const header = document.createElement("div");
        header.className = "d-flex justify-content-between align-items-center mb-1";

        const meta = document.createElement("small");
        meta.className = "text-muted";
        const info = emotionsData[idx] || { dominant_emotion: "neutral", similarity_score: 0 };
        const simPct = Math.round((Number(info.similarity_score) || 0) * 100);
        meta.textContent = `Post ${idx + 1} of ${total} (sim ${simPct}%)`;

        const pill = document.createElement("span");
        pill.className = "badge";
        const domEmotion = String(info.dominant_emotion || "neutral");
        pill.style.backgroundColor = sanitizeHexColor(null, domEmotion);
        pill.textContent = domEmotion;

        const body = document.createElement("p");
        body.className = "mb-0";
        const textStr = String(rawPost || "");
        body.textContent = textStr.length > 180 ? `${textStr.slice(0, 180)}...` : textStr;

        header.appendChild(meta);
        header.appendChild(pill);
        item.appendChild(header);
        item.appendChild(body);
        container.appendChild(item);
    });

    if (total > shown.length) {
        const more = document.createElement("div");
        more.className = "list-group-item text-center bg-light";
        const sm = document.createElement("small");
        sm.className = "text-muted";
        sm.textContent = `+ ${total - shown.length} additional posts analyzed`;
        more.appendChild(sm);
        container.appendChild(more);
    }
}

function renderResults(data) {
    document.getElementById("result-question").textContent = String(data.question || "");
    document.getElementById("result-post-count").textContent = String(data.post_count || 0);
    const overallEl = document.getElementById("result-overall-emotion");
    const overallEmotion = String(data.overall_emotion || "neutral");
    overallEl.textContent = overallEmotion;
    overallEl.style.color = sanitizeHexColor(null, overallEmotion);

    renderPrivacyBanner(data);
    renderSamplePosts(data);
    createEmotionDonutChart("emotionChart", data);
    createEmotionRadarChart("emotionRadarChart", data);
    createEmotionBreakdownChart("emotionBreakdownChart", data);

    const resultsEl = document.getElementById("results");
    resultsEl.style.display = "block";
    resultsEl.scrollIntoView({ behavior: "smooth", block: "start" });
}

function createEmotionDonutChart(canvasId, data) {
    const ctx = document.getElementById(canvasId).getContext("2d");
    if (emotionChart) {
        emotionChart.destroy();
    }
    const labels = Object.keys(data.emotion_counts || {});
    const counts = Object.values(data.emotion_counts || {});
    const colors = labels.map((lbl, idx) =>
        sanitizeHexColor((data.colors || [])[idx], lbl)
    );

    emotionChart = new Chart(ctx, {
        type: "doughnut",
        data: {
            labels,
            datasets: [{ data: counts, backgroundColor: colors, hoverOffset: 8 }],
        },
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
    const ctx = document.getElementById(canvasId).getContext("2d");
    if (emotionRadarChart) {
        emotionRadarChart.destroy();
    }
    const labels = Object.keys(data.emotion_scores || {});
    const scores = Object.values(data.emotion_scores || {});
    const colors = labels.map((lbl, idx) =>
        sanitizeHexColor((data.colors || [])[idx], lbl)
    );

    emotionRadarChart = new Chart(ctx, {
        type: "radar",
        data: {
            labels,
            datasets: [
                {
                    label: "Mean Emotion Probability",
                    data: scores,
                    backgroundColor: "rgba(54, 162, 235, 0.2)",
                    borderColor: "rgb(54, 162, 235)",
                    pointBackgroundColor: colors,
                    pointBorderColor: "#fff",
                },
            ],
        },
        options: {
            responsive: true,
            scales: {
                r: { beginAtZero: true, max: 1, ticks: { stepSize: 0.2 } },
            },
        },
    });
}

function createEmotionBreakdownChart(canvasId, data) {
    const ctx = document.getElementById(canvasId).getContext("2d");
    if (emotionBreakdownChart) {
        emotionBreakdownChart.destroy();
    }
    const items = (data.emotions_data || []).slice(0, 10);
    const emotions = Object.keys(data.emotion_scores || {});
    const datasets = emotions.map((emotion) => ({
        label: emotion,
        data: items.map((entry) => (entry.emotions || {})[emotion] || 0),
        backgroundColor: getEmotionColor(emotion),
    }));

    emotionBreakdownChart = new Chart(ctx, {
        type: "bar",
        data: {
            labels: items.map((_, idx) => `Post ${idx + 1}`),
            datasets,
        },
        options: {
            responsive: true,
            scales: {
                x: { stacked: true },
                y: { stacked: true, beginAtZero: true, max: 1 },
            },
        },
    });
}

document.addEventListener("DOMContentLoaded", () => {
    const form = document.getElementById("sentimentForm");
    const loader = document.getElementById("loader");
    const submitBtn = document.getElementById("submitBtn");
    const testAuthBtn = document.getElementById("testAuth");

    form.addEventListener("submit", async (event) => {
        event.preventDefault();
        clearAlert();

        const question = document.getElementById("question").value.trim();
        if (!question) {
            showAlert("Please enter a question or topic to analyze.", "warning");
            return;
        }

        const payload = {
            question,
            limit: Number(document.getElementById("postLimit").value) || 20,
            privacy_backend: document.getElementById("privacyBackend").value,
            username: document.getElementById("username").value.trim() || null,
            password: document.getElementById("password").value || null,
        };

        submitBtn.disabled = true;
        loader.style.display = "block";
        document.getElementById("results").style.display = "none";
        setProgress(10, "Submitting job...");

        try {
            const { ok, data } = await postJson("/api/v1/analyze", payload);
            if (!ok) {
                throw new Error(data.error || "Failed to queue analysis.");
            }
            const result = await pollJob(data.poll_url);
            if (!result || !result.post_count) {
                showAlert("No matching Bluesky posts were found for this query.", "warning");
                return;
            }
            renderResults(result);
        } catch (err) {
            showAlert(err instanceof Error ? err.message : "Analysis failed.", "danger");
        } finally {
            submitBtn.disabled = false;
            loader.style.display = "none";
        }
    });

    testAuthBtn.addEventListener("click", async () => {
        clearAlert();
        const username = document.getElementById("username").value.trim();
        const password = document.getElementById("password").value;
        if (!username || !password) {
            showAlert("Provide both Bluesky handle and app password to test.", "warning");
            return;
        }
        testAuthBtn.disabled = true;
        try {
            const { ok, data } = await postJson("/api/v1/auth/test", { username, password });
            showAlert(
                ok ? "Authentication successful." : data.error || "Authentication failed.",
                ok ? "success" : "danger"
            );
        } finally {
            testAuthBtn.disabled = false;
        }
    });
});
