const form = document.getElementById("ask-form");
const questionEl = document.getElementById("question");
const submitBtn = document.getElementById("submit-btn");
const ingestBtn = document.getElementById("ingest-btn");
const ingestStatus = document.getElementById("ingest-status");
const errorBox = document.getElementById("error");
const emptyEl = document.getElementById("empty");
const answerEl = document.getElementById("answer");
const metricsEl = document.getElementById("metrics");
const chunksEl = document.getElementById("chunks");
const chunksEmpty = document.getElementById("chunks-empty");
const intentLabel = document.getElementById("intent-label");
const agentLabel = document.getElementById("agent-label");
const ragLabel = document.getElementById("rag-label");

function showError(message) {
  errorBox.textContent = message;
  errorBox.classList.remove("hidden");
}

function clearError() {
  errorBox.classList.add("hidden");
}

function renderMetrics(metrics) {
  const rows = [
    ["Latency", `${metrics.latency_ms ?? "-"} ms`],
    ["Prompt tokens", metrics.prompt_tokens ?? "-"],
    ["Completion tokens", metrics.completion_tokens ?? "-"],
    ["Total tokens", metrics.total_tokens ?? "-"],
    ["Estimated cost", `$${Number(metrics.estimated_cost_usd ?? 0).toFixed(6)}`],
    ["Model", metrics.model ?? "-"],
  ];
  metricsEl.innerHTML = "";
  rows.forEach(([label, value]) => {
    const item = document.createElement("div");
    item.className = "metric";
    item.innerHTML = "<dt></dt><dd></dd>";
    item.querySelector("dt").textContent = label;
    item.querySelector("dd").textContent = value;
    metricsEl.appendChild(item);
  });
  metricsEl.classList.remove("hidden");
}

function renderChunks(chunks) {
  chunksEl.innerHTML = "";
  if (!chunks || !chunks.length) {
    chunksEmpty.classList.remove("hidden");
    return;
  }
  chunksEmpty.classList.add("hidden");
  chunks.forEach((chunk, index) => {
    const score = Math.max(0, Math.min(1, Number(chunk.relevance) || 0));
    const meta = chunk.metadata || {};
    const card = document.createElement("article");
    card.className = "chunk";
    card.innerHTML = `
      <div class="chunk-meta">
        <span>${meta.store || "chroma"} · ${meta.source || "faq"} · chunk ${meta.chunk_id ?? index}</span>
        <span>${Math.round(score * 100)}% match</span>
      </div>
      <p></p>
    `;
    card.querySelector("p").textContent = chunk.text;
    chunksEl.appendChild(card);
  });
}

function showResult(data) {
  intentLabel.textContent = (data.intent || "unknown").toUpperCase();
  agentLabel.textContent = data.routed_agent || "—";
  ragLabel.textContent =
    data.routed_agent === "orchestrator" ? "Skipped (out of scope)" : "Ran on Chroma collection";
  emptyEl.classList.add("hidden");
  answerEl.classList.remove("hidden");
  answerEl.textContent = data.system_answer;
  renderMetrics(data.metrics || {});
  renderChunks(data.chunks_related || []);
}

form.addEventListener("submit", async (event) => {
  event.preventDefault();
  clearError();
  submitBtn.disabled = true;
  submitBtn.textContent = "Routing...";
  intentLabel.textContent = "Classifying...";
  agentLabel.textContent = "—";
  ragLabel.textContent = "—";

  try {
    const response = await fetch("/ask", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ question: questionEl.value.trim() }),
    });
    const payload = await response.json();
    if (!response.ok) {
      throw new Error(payload.detail || "Request failed");
    }
    showResult(payload);
  } catch (error) {
    showError(error.message || "Could not get an answer.");
  } finally {
    submitBtn.disabled = false;
    submitBtn.textContent = "Classify & route";
  }
});

ingestBtn.addEventListener("click", async () => {
  ingestBtn.disabled = true;
  ingestStatus.textContent = "Building HR and Tech Chroma collections...";
  try {
    const response = await fetch("/ingest", { method: "POST" });
    const payload = await response.json();
    if (!response.ok) {
      throw new Error(payload.detail || "Ingest failed");
    }
    const hr = payload.hr?.chunk_count ?? "?";
    const tech = payload.tech?.chunk_count ?? "?";
    ingestStatus.textContent = `Indexed HR ${hr} / Tech ${tech} in Chroma.`;
  } catch (error) {
    ingestStatus.textContent = error.message || "Ingest failed.";
  } finally {
    ingestBtn.disabled = false;
  }
});

document.querySelectorAll(".chip").forEach((button) => {
  button.addEventListener("click", () => {
    questionEl.value = button.dataset.q;
    questionEl.focus();
  });
});
