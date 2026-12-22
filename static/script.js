const COUNTRIES = [
  "Afghanistan", "Albania", "Andorra", "Argentina", "Armenia", "Australia",
  "Austria", "Azerbaijan", "Bahamas", "Bahrain", "Bangladesh", "Belarus",
  "Belgium", "Bhutan", "Bolivia", "Bosnia", "Brazil", "Bulgaria", "Canada",
  "Chile", "China", "Colombia", "Costa Rica", "Croatia", "Cyprus",
  "Czech Republic", "Denmark", "Ecuador", "Egypt", "Estonia", "Finland",
  "France", "Georgia", "Germany", "Ghana", "Greece", "Hong Kong", "Hungary",
  "Iceland", "India", "Indonesia", "Iraq", "Ireland", "Israel", "Italy",
  "Jamaica", "Japan", "Jordan", "Kazakhstan", "Kenya", "Kosovo", "Kuwait",
  "Kyrgyzstan", "Latvia", "Lebanon", "Liechtenstein", "Lithuania",
  "Luxembourg", "Malaysia", "Maldives", "Malta", "Mexico", "Moldova",
  "Monaco", "Montenegro", "Morocco", "Nepal", "Netherlands", "New Zealand",
  "Nigeria", "North Macedonia", "Norway", "Oman", "Other", "Pakistan",
  "Panama", "Paraguay", "Peru", "Philippines", "Poland", "Portugal", "Qatar",
  "Romania", "Russia", "San Marino", "Serbia", "Singapore", "Slovakia",
  "Slovenia", "South Africa", "South Korea", "Spain", "Sri Lanka", "Sweden",
  "Switzerland", "Syria", "Taiwan", "Tajikistan", "Thailand", "Trinidad",
  "Turkey", "UAE", "UK", "Ukraine", "Uruguay", "Uzbekistan", "Vatican City",
  "Venezuela", "Vietnam", "Yemen",
];

const form = document.getElementById("predict-form");
const submitBtn = document.getElementById("submit-btn");
const statusEl = document.getElementById("status");
const resultEl = document.getElementById("result");
const errorBox = document.getElementById("error-box");
const countrySelect = document.getElementById("country");

function fillCountries() {
  for (const country of COUNTRIES) {
    const option = document.createElement("option");
    option.value = country;
    option.textContent = country;
    if (country === "Canada") option.selected = true;
    countrySelect.appendChild(option);
  }
}

function setStatus(kind, message) {
  statusEl.className = `status ${kind}`;
  statusEl.textContent = message;
}

function prettyFeature(name) {
  return name
    .replace("Plain_Numeric__", "")
    .replace("Skewed_Pipeline__", "")
    .replace("Ordinal__", "")
    .replace("Normal__", "")
    .replaceAll("_", " ");
}

function formatValidationError(detail) {
  if (typeof detail === "string") return detail;
  if (!Array.isArray(detail)) return JSON.stringify(detail, null, 2);

  return detail
    .map((item) => {
      const field = Array.isArray(item.loc) ? item.loc[item.loc.length - 1] : "input";
      return `${field}: ${item.msg}`;
    })
    .join("\n");
}

function showResult(data) {
  resultEl.classList.remove("hidden");
  errorBox.classList.add("hidden");
  document.getElementById("score").textContent = data.predicted_mental_health_score.toFixed(2);
  document.getElementById("band").textContent = `${data.band} score band`;
  document.getElementById("note").textContent = data.note;
  document.getElementById("confidence").textContent = `${Math.round(data.confidence * 100)}%`;
  document.getElementById("uncertainty").textContent = data.uncertainty.toFixed(3);
  document.getElementById("typical-error").textContent = `±${data.typical_error.toFixed(3)}`;
}

function showError(message) {
  resultEl.classList.add("hidden");
  errorBox.classList.remove("hidden");
  errorBox.textContent = message;
}

function readForm() {
  const data = new FormData(form);
  return {
    Age: Number(data.get("Age")),
    Gender: data.get("Gender"),
    Country: data.get("Country"),
    Academic_Level: data.get("Academic_Level"),
    Most_Used_Platform: data.get("Most_Used_Platform"),
    Purpose_Of_Use: data.get("Purpose_Of_Use"),
    Avg_Daily_Usage_Hours: Number(data.get("Avg_Daily_Usage_Hours")),
    Daily_Unlocks: Number(data.get("Daily_Unlocks")),
    Study_Hours: Number(data.get("Study_Hours")),
    Physical_Activity_Hours: Number(data.get("Physical_Activity_Hours")),
    Sleep_Hours_Per_Night: Number(data.get("Sleep_Hours_Per_Night")),
    Stress_Level: data.get("Stress_Level"),
  };
}

async function loadMeta() {
  try {
    const response = await fetch("/meta");
    if (!response.ok) return;
    const meta = await response.json();

    document.getElementById("stats").hidden = false;
    document.getElementById("stat-r2").textContent = meta.test_r2.toFixed(3);
    document.getElementById("stat-mae").textContent = meta.test_mae.toFixed(3);
    document.getElementById("stat-rows").textContent = meta.n_rows.toLocaleString();
    document.getElementById("stat-model").textContent = "Random Forest";

    if (meta.top_features?.length) {
      const list = document.getElementById("feature-list");
      list.innerHTML = "";
      for (const item of meta.top_features) {
        const li = document.createElement("li");
        li.textContent = `${prettyFeature(item.feature)} (${(item.importance * 100).toFixed(1)}%)`;
        list.appendChild(li);
      }
      document.getElementById("features").hidden = false;
    }
  } catch (_error) {
    // The form can still work even if the model card request fails.
  }
}

async function predict(payload) {
  submitBtn.disabled = true;
  setStatus("loading", "Sending request to /predict...");
  resultEl.classList.add("hidden");
  errorBox.classList.add("hidden");

  const slowTimer = setTimeout(() => {
    setStatus(
      "loading",
      "Still waiting. Free hosting can take 30-50 seconds to wake up after idle time."
    );
  }, 4000);

  try {
    const response = await fetch("/predict", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify(payload),
    });

    const body = await response.json();

    if (!response.ok) {
      setStatus("error", `Request failed with HTTP ${response.status}.`);
      showError(formatValidationError(body.detail));
      return;
    }

    setStatus("success", "Prediction received from the model.");
    showResult(body);
  } catch (error) {
    setStatus("error", "Could not reach the server.");
    showError(String(error));
  } finally {
    clearTimeout(slowTimer);
    submitBtn.disabled = false;
  }
}

form.addEventListener("submit", (event) => {
  event.preventDefault();
  predict(readForm());
});

fillCountries();
loadMeta();
