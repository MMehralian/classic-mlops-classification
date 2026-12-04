/* Breast Cancer Classifier -- browser interface.
 *
 * This file builds the form, validates it, and renders what the API returns.
 * It deliberately contains no model logic: every prediction comes from
 * `POST /predict`, the same endpoint any other client calls, so the page can
 * never disagree with the deployed model.
 *
 * Two contracts it must respect, both enforced by the backend schema:
 *   - values are sent as JSON *numbers*. The request fields are declared
 *     `strict=True`, so a numeric string is rejected.
 *   - the payload holds exactly the 30 feature keys. The schema sets
 *     `extra="forbid"`, so a stray key is a 422.
 *
 * Paths are relative, so the page works unchanged behind a path prefix and
 * needs no CORS configuration: every request is same-origin.
 */

"use strict";

const SCHEMA_URL = "./static/form-schema.json";
const PREDICT_URL = "./predict";
const MODEL_INFO_URL = "./model-info";

const dom = {
  form: document.getElementById("predict-form"),
  sections: document.getElementById("feature-sections"),
  schemaLoading: document.getElementById("schema-loading"),
  featureCount: document.getElementById("feature-count"),
  exampleSelect: document.getElementById("example-select"),
  loadExample: document.getElementById("load-example"),
  resetForm: document.getElementById("reset-form"),
  predictButton: document.getElementById("predict-button"),
  formStatus: document.getElementById("form-status"),

  badgeStatus: document.getElementById("badge-status"),
  badgeModel: document.getElementById("badge-model"),
  badgeVersion: document.getElementById("badge-version"),

  resultEmpty: document.getElementById("result-empty"),
  resultLoading: document.getElementById("result-loading"),
  resultError: document.getElementById("result-error"),
  resultSuccess: document.getElementById("result-success"),

  errorTitle: document.getElementById("error-title"),
  errorMessage: document.getElementById("error-message"),
  errorList: document.getElementById("error-list"),

  verdict: document.getElementById("verdict"),
  verdictLabel: document.getElementById("verdict-label"),
  verdictNote: document.getElementById("verdict-note"),
  bars: document.getElementById("probability-bars"),
  metaClass: document.getElementById("meta-class"),
  metaVersion: document.getElementById("meta-version"),
  metaLatency: document.getElementById("meta-latency"),
};

/* Populated once, from the generated schema. `featureNames` preserves the
 * order the model was fitted in; the payload is built from it so the JSON key
 * order matches too -- not required by the API, but it keeps request logs
 * readable against the feature contract. */
let featureNames = [];
let examples = [];
let positiveClass = null;

/* ---------- small helpers ---------- */

function show(element) {
  for (const panel of [
    dom.resultEmpty,
    dom.resultLoading,
    dom.resultError,
    dom.resultSuccess,
  ]) {
    panel.classList.toggle("is-hidden", panel !== element);
  }
}

function titleCase(text) {
  return text.charAt(0).toUpperCase() + text.slice(1);
}

function formatRange(min, max) {
  return `${min} – ${max}`;
}

/* ---------- form construction ---------- */

function buildField(feature) {
  const wrapper = document.createElement("div");
  wrapper.className = "field";

  const inputId = `feature-${feature.name}`;

  const label = document.createElement("label");
  label.setAttribute("for", inputId);
  label.textContent = feature.label;

  /* `type="number"` for the numeric keypad and spinners, `step="any"` because
   * these are continuous measurements, and `min="0"` because every one of them
   * is a non-negative magnitude. The real check still happens in
   * `collectPayload`: a browser left to itself will happily hand over "1e999",
   * which parses to Infinity and the API rejects. */
  const input = document.createElement("input");
  input.id = inputId;
  input.name = feature.name;
  input.type = "number";
  input.step = "any";
  input.min = "0";
  input.required = true;
  input.autocomplete = "off";
  input.setAttribute("aria-describedby", `${inputId}-hint`);
  input.placeholder = formatRange(feature.observed_min, feature.observed_max);

  /* The exact API field name is shown, not just hinted at, so the form can be
   * read against /model-info without guessing which input is which. */
  const hint = document.createElement("span");
  hint.className = "field__hint";
  hint.id = `${inputId}-hint`;
  hint.textContent = `${feature.name} · ${formatRange(
    feature.observed_min,
    feature.observed_max,
  )}`;

  const error = document.createElement("span");
  error.className = "field__error";
  error.id = `${inputId}-error`;

  wrapper.append(label, input, hint, error);
  return wrapper;
}

function buildSections(schema) {
  const fragment = document.createDocumentFragment();

  for (const group of schema.groups) {
    const section = document.createElement("section");
    section.className = "section";

    const heading = document.createElement("h3");
    heading.className = "section__title";
    const title = document.createElement("span");
    title.textContent = group.title;
    const count = document.createElement("span");
    count.className = "section__count";
    count.textContent = `${group.features.length} features`;
    heading.append(title, count);

    const description = document.createElement("p");
    description.className = "section__description";
    description.textContent = group.description;

    const grid = document.createElement("div");
    grid.className = "grid";
    for (const feature of group.features) {
      grid.append(buildField(feature));
    }

    section.append(heading, description, grid);
    fragment.append(section);
  }

  dom.sections.replaceChildren(fragment);
}

function buildExampleOptions(schema) {
  dom.exampleSelect.replaceChildren(
    ...schema.examples.map((example) => {
      const option = document.createElement("option");
      option.value = example.id;
      option.textContent = example.title;
      option.title = example.description;
      return option;
    }),
  );
}

/* ---------- validation and payload ---------- */

function inputFor(name) {
  return dom.form.elements.namedItem(name);
}

function setFieldError(name, message) {
  const input = inputFor(name);
  if (!input) {
    return;
  }
  input.classList.toggle("is-invalid", Boolean(message));
  input.setAttribute("aria-invalid", message ? "true" : "false");
  const error = document.getElementById(`feature-${name}-error`);
  if (error) {
    error.textContent = message || "";
  }
}

function clearFieldErrors() {
  for (const name of featureNames) {
    setFieldError(name, "");
  }
}

/* Reads every field, returning either a ready-to-send payload or the list of
 * problems. Catching missing, non-numeric, NaN, and infinite values here means
 * the common mistakes are reported next to the field that caused them instead
 * of arriving back as a flat 422. */
function collectPayload() {
  const payload = {};
  const problems = [];

  for (const name of featureNames) {
    const input = inputFor(name);
    const raw = input ? input.value.trim() : "";

    if (raw === "") {
      problems.push({ name, message: "Required." });
      continue;
    }

    /* `Number()` rather than `parseFloat()`: parseFloat("12abc") is 12, which
     * would silently send a different value than the one on screen. */
    const value = Number(raw);
    if (!Number.isFinite(value)) {
      problems.push({
        name,
        message: Number.isNaN(value) ? "Must be a number." : "Must be finite.",
      });
      continue;
    }

    payload[name] = value;
  }

  return { payload, problems };
}

function reportProblems(problems) {
  clearFieldErrors();
  for (const problem of problems) {
    setFieldError(problem.name, problem.message);
  }

  const first = inputFor(problems[0].name);
  if (first) {
    first.focus();
    first.scrollIntoView({ block: "center", behavior: "smooth" });
  }

  dom.errorTitle.textContent = "Check the highlighted fields";
  dom.errorMessage.textContent =
    problems.length === 1
      ? "One field needs attention before the sample can be scored."
      : `${problems.length} fields need attention before the sample can be scored.`;
  dom.errorList.replaceChildren(
    ...problems.slice(0, 8).map((problem) => {
      const item = document.createElement("li");
      const code = document.createElement("code");
      code.textContent = problem.name;
      item.append(code, document.createTextNode(` — ${problem.message}`));
      return item;
    }),
  );
  if (problems.length > 8) {
    const item = document.createElement("li");
    item.textContent = `…and ${problems.length - 8} more.`;
    dom.errorList.append(item);
  }
  show(dom.resultError);
}

/* ---------- rendering ---------- */

function renderApiError(title, message, details) {
  dom.errorTitle.textContent = title;
  dom.errorMessage.textContent = message;
  dom.errorList.replaceChildren(...(details || []));
  show(dom.resultError);
}

/* The 422 body is `{"detail": [{type, loc, msg}, ...]}`. The rejected value is
 * deliberately not echoed by the API, so there is nothing to display but the
 * field and the reason -- `loc` is ["body", "<field>"], hence the last element. */
function validationDetails(detail) {
  return detail.map((item) => {
    const listItem = document.createElement("li");
    const location = Array.isArray(item.loc) ? item.loc[item.loc.length - 1] : null;
    if (location) {
      const code = document.createElement("code");
      code.textContent = String(location);
      listItem.append(code, document.createTextNode(` — ${item.msg || item.type}`));
    } else {
      listItem.textContent = item.msg || item.type || "Invalid value.";
    }
    return listItem;
  });
}

function renderResult(result, elapsedMs) {
  const label = result.predicted_label;

  dom.verdict.className = `verdict verdict--${label}`;
  dom.verdictLabel.textContent = titleCase(label);
  dom.verdictNote.textContent =
    positiveClass && label === positiveClass
      ? "The positive class for this model."
      : "";

  /* Sorted by probability, so the predicted class is always the top bar. The
   * keys come from the response, which is already keyed by class name -- the
   * column order of predict_proba is resolved server-side from `classes_`, so
   * nothing here has to assume it. */
  const entries = Object.entries(result.probabilities).sort((a, b) => b[1] - a[1]);

  dom.bars.replaceChildren(
    ...entries.map(([name, probability], index) => {
      const bar = document.createElement("div");
      bar.className = index === 0 ? "bar bar--top" : "bar";

      const head = document.createElement("div");
      head.className = "bar__head";

      const barName = document.createElement("span");
      barName.className = "bar__name";
      barName.textContent = titleCase(name);
      if (positiveClass && name === positiveClass) {
        const tag = document.createElement("span");
        tag.className = "bar__tag";
        tag.textContent = "positive";
        barName.append(tag);
      }

      const value = document.createElement("span");
      value.className = "bar__value";
      value.textContent = `${(probability * 100).toFixed(2)}%`;

      head.append(barName, value);

      const track = document.createElement("div");
      track.className = "bar__track";
      /* Written as an explicit meter for assistive technology; the visual bar
       * is decorative once the numbers are present. */
      track.setAttribute("role", "meter");
      track.setAttribute("aria-label", `Probability of ${name}`);
      track.setAttribute("aria-valuenow", probability.toFixed(4));
      track.setAttribute("aria-valuemin", "0");
      track.setAttribute("aria-valuemax", "1");

      const fill = document.createElement("div");
      fill.className = "bar__fill";
      fill.style.width = `${Math.max(0, Math.min(1, probability)) * 100}%`;
      track.append(fill);

      /* The rounded percentage is for scanning; the raw probability is what the
       * model actually produced, so it stays on screen rather than being
       * hidden behind the bar. */
      const exact = document.createElement("p");
      exact.className = "bar__exact";
      exact.textContent = `p = ${probability.toFixed(6)}`;

      bar.append(head, track, exact);
      return bar;
    }),
  );

  dom.metaClass.textContent = `${result.prediction} (${label})`;
  dom.metaVersion.textContent = result.model_version || "not reported";
  dom.metaLatency.textContent = `${Math.round(elapsedMs)} ms`;

  show(dom.resultSuccess);
}

/* ---------- actions ---------- */

function setBusy(busy) {
  dom.predictButton.disabled = busy;
  dom.predictButton.classList.toggle("is-busy", busy);
  dom.predictButton.querySelector(".button__label").textContent = busy
    ? "Predicting…"
    : "Predict";
}

async function predict(event) {
  event.preventDefault();

  const { payload, problems } = collectPayload();
  if (problems.length > 0) {
    reportProblems(problems);
    return;
  }
  clearFieldErrors();

  setBusy(true);
  show(dom.resultLoading);

  /* Measured around the request only, so it reflects the API round trip rather
   * than the time spent rendering afterwards. */
  const started = performance.now();
  let response;
  try {
    response = await fetch(PREDICT_URL, {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify(payload),
    });
  } catch (error) {
    setBusy(false);
    renderApiError(
      "Could not reach the API",
      `The request did not complete: ${error.message}. Check that the service is running, then try again.`,
    );
    return;
  }
  const elapsedMs = performance.now() - started;
  setBusy(false);

  let body = null;
  try {
    body = await response.json();
  } catch {
    /* A non-JSON body (a proxy error page, say) is handled below by status. */
  }

  if (response.ok) {
    renderResult(body, elapsedMs);
    return;
  }

  if (response.status === 422 && Array.isArray(body?.detail)) {
    renderApiError(
      "The API rejected these values",
      "The measurements did not pass server-side validation.",
      validationDetails(body.detail),
    );
    return;
  }

  if (response.status === 503) {
    renderApiError(
      "The model is not loaded",
      typeof body?.detail === "string"
        ? body.detail
        : "The service is running but has no model available, so it cannot score a sample.",
    );
    return;
  }

  renderApiError(
    `Prediction failed (HTTP ${response.status})`,
    typeof body?.detail === "string"
      ? body.detail
      : "The API returned an unexpected response.",
  );
}

function loadExample() {
  const chosen = examples.find((example) => example.id === dom.exampleSelect.value);
  if (!chosen) {
    return;
  }

  for (const name of featureNames) {
    const input = inputFor(name);
    if (input) {
      input.value = String(chosen.values[name]);
    }
  }
  clearFieldErrors();

  dom.formStatus.textContent = `Loaded the ${chosen.title.toLowerCase()}.`;
  show(dom.resultEmpty);
}

function resetForm() {
  dom.form.reset();
  clearFieldErrors();
  dom.formStatus.textContent = "";
  show(dom.resultEmpty);
}

/* ---------- startup ---------- */

/* Advisory only: the page is usable without it, so a failure here must not stop
 * the form from working. It confirms which model is actually loaded, which is
 * the first thing to check when a prediction looks wrong. */
async function loadModelInfo() {
  try {
    const response = await fetch(MODEL_INFO_URL);
    if (!response.ok) {
      throw new Error(`HTTP ${response.status}`);
    }
    const info = await response.json();
    positiveClass = info.positive_class || null;
    dom.badgeStatus.textContent = "model loaded";
    dom.badgeStatus.className = "pill pill--ok";
    dom.badgeModel.textContent = info.model_type || "—";
    dom.badgeVersion.textContent = info.model_version || "—";
  } catch {
    dom.badgeStatus.textContent = "unavailable";
    dom.badgeStatus.className = "pill pill--bad";
    dom.badgeModel.textContent = "—";
    dom.badgeVersion.textContent = "—";
  }
}

async function start() {
  dom.form.addEventListener("submit", predict);
  dom.loadExample.addEventListener("click", loadExample);
  dom.resetForm.addEventListener("click", resetForm);

  try {
    const response = await fetch(SCHEMA_URL);
    if (!response.ok) {
      throw new Error(`HTTP ${response.status}`);
    }
    const schema = await response.json();

    featureNames = schema.feature_names;
    examples = schema.examples;

    dom.featureCount.textContent = String(featureNames.length);
    buildSections(schema);
    buildExampleOptions(schema);
  } catch (error) {
    dom.schemaLoading.textContent = `Could not load the feature schema (${error.message}). Reload the page to try again.`;
    dom.predictButton.disabled = true;
    dom.loadExample.disabled = true;
  }

  /* After the form, so the interface is interactive before this resolves. */
  await loadModelInfo();
}

start();
