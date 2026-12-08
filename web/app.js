"use strict";

const COLORS = {
  "IC-filter composite": "#4cc9f0",
  "LightGBM": "#f9c74f",
  "Ridge": "#90be6d",
  "Stockformer-X": "#f72585",
  "CLOSE1": "#b8b8d1",
  "Equal-weight": "#ffffff",
  "Nifty": "#8d99ae",
};
const DASHED = ["CLOSE1", "Equal-weight", "Nifty"];
const colorOf = (n) => { for (const k in COLORS) if (n.startsWith(k)) return COLORS[k]; return "#888"; };
const dashOf = (n) => (DASHED.some((k) => n.startsWith(k)) ? [6, 4] : []);
const $ = (id) => document.getElementById(id);

Chart.defaults.color = "#9aa4b2";
Chart.defaults.borderColor = "#232d42";
Chart.defaults.font.family = "system-ui, -apple-system, 'Segoe UI', Roboto, sans-serif";

const charts = {};
function mount(id, config) {
  if (charts[id]) charts[id].destroy();
  charts[id] = new Chart($(id), config);
}
const dateTicks = {
  maxTicksLimit: 9,
  maxRotation: 0,
  callback(v) { return this.getLabelForValue(v).slice(0, 7); },
};
const baseOpts = { responsive: true, maintainAspectRatio: false };

fetch("data/results.json")
  .then((r) => { if (!r.ok) throw new Error(r.status); return r.json(); })
  .then(init)
  .catch(() => {
    $("finding").innerHTML =
      "<h2>Could not load data/results.json</h2><p>Browsers block reading local files directly. " +
      "Start a small local server in the <code>web</code> folder: <code>python -m http.server 8000</code>, " +
      "then open <code>http://localhost:8000</code>.</p>";
  });

function init(D) {
  renderHero(D);
  renderSummary(D);
  drawCum(D);
  const sel = $("winModel");
  sel.innerHTML = Object.keys(D.win_ic).map((m) => `<option>${m}</option>`).join("");
  sel.value = "IC-filter composite";
  sel.onchange = () => drawWin(D, sel.value);
  drawWin(D, sel.value);
  setupBacktest(D);
  renderStrat(D);
  drawFactors(D);
  renderAblation(D);
}

/* ---------- hero ---------- */
function renderHero(D) {
  const M = D.meta;
  const years = ((new Date(M.test_end) - new Date(M.test_start)) / (365.25 * 864e5)).toFixed(1);
  const tiles = [
    [M.n_stocks, "NSE stocks"],
    [M.n_windows, "walk-forward windows"],
    [M.test_days.toLocaleString(), "out-of-sample days"],
    [years + " yrs", "test period"],
    [M.cost_per_side.toFixed(2) + "%", "cost per side"],
  ];
  $("tiles").innerHTML = tiles.map(([a, b]) => `<div class="tile"><b>${a}</b><span>${b}</span></div>`).join("");

  const strat = D.strategies.filter((r) => r.rule !== "buy and hold");
  const eq = D.strategies.find((r) => r.model.startsWith("Equal-weight"));
  const nf = D.strategies.find((r) => r.model.startsWith("Nifty"));
  const best = strat.reduce((a, b) => (b.net > a.net ? b : a));
  const beat = strat.filter((r) => r.net > eq.net).length;
  const get = (n) => D.summary.find((s) => s.model.startsWith(n));
  const comp = get("IC-filter"), sx = get("Stockformer-X"), lg = get("LightGBM");

  $("finding").innerHTML = `
    <h2>Headline finding</h2>
    <p>On ${M.n_stocks} Indian stocks, a leak-free test finds a <b>real but tiny</b> short-term reversal signal.
    The best honest signal is a simple composite of factors chosen on training days only
    (RankIC ${comp.rank_ic.toFixed(4)}, t = ${comp.t_stat.toFixed(1)}). The wavelet + attention network
    averages ${sx.rank_ic.toFixed(4)}, statistically indistinguishable from LightGBM (${lg.rank_ic.toFixed(4)}).</p>
    <p>After ${M.cost_per_side.toFixed(2)}% cost per side, <b>${beat} of ${strat.length}</b> strategy and rule combinations
    beat equal-weight holding (${eq.net.toFixed(1)}%/yr). The best was ${best.model}, ${best.rule}, at ${best.net.toFixed(1)}%/yr.
    The Nifty 50 price index returned ${nf.net.toFixed(1)}%/yr. Paired tests against equal-weight (Newey-West) found no strategy significantly ahead after costs, and six of ten tested rules significantly behind.</p>`;
}

/* ---------- signal ---------- */
function renderSummary(D) {
  const max = Math.max(...D.summary.map((s) => s.rank_ic));
  $("sumBody").innerHTML = D.summary.map((s) => `
    <tr>
      <td><span class="dot" style="background:${colorOf(s.model)}"></span>${s.model}</td>
      <td><span class="bar"><span style="width:${Math.max(0, (s.rank_ic / max) * 100)}%;background:${colorOf(s.model)}"></span></span><b>${s.rank_ic.toFixed(4)}</b></td>
      <td class="${s.t_stat >= 2 ? "good" : "muted"}">${s.t_stat.toFixed(1)}</td>
      <td>${s.days_positive}%</td>
      <td>${s.windows_positive}%</td>
    </tr>`).join("");
}

function drawCum(D) {
  const ds = Object.entries(D.cum_ic.series).map(([n, v]) => ({
    label: n, data: v, borderColor: colorOf(n), borderDash: dashOf(n),
    borderWidth: n.startsWith("Stockformer") ? 2.4 : 1.6, pointRadius: 0, tension: 0,
  }));
  mount("chartCum", {
    type: "line",
    data: { labels: D.cum_ic.dates, datasets: ds },
    options: {
      ...baseOpts,
      interaction: { mode: "nearest", axis: "x", intersect: false },
      plugins: { legend: { position: "bottom" }, tooltip: { callbacks: { label: (c) => `${c.dataset.label}: ${c.parsed.y.toFixed(2)}` } } },
      scales: { x: { ticks: dateTicks, grid: { display: false } }, y: { title: { display: true, text: "Cumulative daily RankIC" } } },
    },
  });
}

function drawWin(D, model) {
  const vals = D.win_ic[model];
  mount("chartWin", {
    type: "bar",
    data: {
      labels: D.windows.map((w) => w.start.slice(0, 7)),
      datasets: [{
        label: model, data: vals, borderRadius: 3,
        backgroundColor: vals.map((v) => (v >= 0 ? "rgba(82,214,161,.75)" : "rgba(255,107,129,.75)")),
      }],
    },
    options: {
      ...baseOpts,
      plugins: {
        legend: { display: false },
        tooltip: { callbacks: { title: (it) => { const w = D.windows[it[0].dataIndex]; return `Window ${w.n}: ${w.start} to ${w.end}`; } } },
      },
      scales: { x: { ticks: { maxRotation: 60, autoSkip: true }, grid: { display: false } }, y: { title: { display: true, text: "Mean RankIC in window" } } },
    },
  });
}

/* ---------- backtest ---------- */
function setupBacktest(D) {
  const draw = (mode) => {
    document.querySelectorAll("#modeSeg button").forEach((b) => b.classList.toggle("on", b.dataset.mode === mode));
    drawEquity(D, mode);
  };
  document.querySelectorAll("#modeSeg button").forEach((b) => (b.onclick = () => draw(b.dataset.mode)));
  draw("net");
}

function drawEquity(D, mode) {
  const names = Object.keys(D.curves.series).filter((n) => {
    if (n.endsWith("(gross)")) return mode === "gross";
    if (n.includes("(net")) return mode === "net";
    return true;
  });
  const ds = names.map((n) => {
    const bench = n.startsWith("Equal-weight") || n.startsWith("Nifty");
    return {
      label: n.replace(/\s\((gross|net[^)]*)\)$/, ""),
      data: D.curves.series[n], borderColor: colorOf(n), borderDash: dashOf(n),
      borderWidth: bench ? 2.2 : 1.6, pointRadius: 0, tension: 0, hidden: n.startsWith("CLOSE1"),
    };
  });
  mount("chartEq", {
    type: "line",
    data: { labels: D.curves.dates, datasets: ds },
    options: {
      ...baseOpts,
      interaction: { mode: "nearest", axis: "x", intersect: false },
      plugins: { legend: { position: "bottom" }, tooltip: { callbacks: { label: (c) => `${c.dataset.label}: ${c.parsed.y.toFixed(2)}x` } } },
      scales: { x: { ticks: dateTicks, grid: { display: false } }, y: { title: { display: true, text: "Growth of 1.0" } } },
    },
  });
}

function renderStrat(D) {
  const eq = D.strategies.find((r) => r.model.startsWith("Equal-weight"));
  const rules = [...new Set(D.strategies.filter((r) => r.rule !== "buy and hold").map((r) => r.rule))];
  const sel = $("ruleFilter");
  sel.innerHTML = `<option value="all">All trading rules</option>` + rules.map((r) => `<option>${r}</option>`).join("");
  const cols = [["model", "Model"], ["rule", "Rule"], ["gross", "Before costs %/yr"], ["net", "After costs %/yr"],
                ["sharpe", "Sharpe"], ["maxdd", "Max drawdown %"], ["turnover", "Traded %/day"]];
  let sort = { key: "net", dir: -1 };

  function draw() {
    const f = sel.value;
    const rows = D.strategies
      .filter((r) => r.rule === "buy and hold" || f === "all" || r.rule === f)
      .slice()
      .sort((a, b) => {
        const x = a[sort.key], y = b[sort.key];
        return (typeof x === "string" ? x.localeCompare(y) : x - y) * sort.dir;
      });
    $("stratHead").innerHTML = "<tr>" + cols.map(([k, l]) =>
      `<th data-k="${k}">${l}${sort.key === k ? (sort.dir < 0 ? " ▾" : " ▴") : ""}</th>`).join("") + "</tr>";
    $("stratBody").innerHTML = rows.map((r) => {
      const bench = r.rule === "buy and hold";
      const beat = !bench && r.net > eq.net;
      return `<tr class="${bench ? "bench" : ""}"><td>${r.model}</td><td>${r.rule}</td>
        <td>${r.gross.toFixed(1)}</td><td class="${beat ? "good" : ""}">${r.net.toFixed(1)}</td>
        <td>${r.sharpe.toFixed(2)}</td><td>${r.maxdd.toFixed(1)}</td><td>${bench ? "–" : r.turnover.toFixed(1)}</td></tr>`;
    }).join("");
    $("stratHead").querySelectorAll("th").forEach((th) => (th.onclick = () => {
      const k = th.dataset.k;
      sort = sort.key === k ? { key: k, dir: -sort.dir } : { key: k, dir: k === "model" || k === "rule" ? 1 : -1 };
      draw();
    }));
  }
  sel.onchange = draw;
  draw();
}

/* ---------- factors ---------- */
function drawFactors(D) {
  mount("chartFac", {
    type: "bar",
    data: {
      labels: D.factors.map((f) => f.factor),
      datasets: [{ data: D.factors.map((f) => f.windows), backgroundColor: "rgba(76,201,240,.75)", borderRadius: 3 }],
    },
    options: {
      ...baseOpts, indexAxis: "y",
      plugins: { legend: { display: false } },
      scales: { x: { max: D.meta.n_windows, title: { display: true, text: "Windows (of " + D.meta.n_windows + ") where it ranked in the top 10" } }, y: { grid: { display: false } } },
    },
  });
}

/* ---------- ablation ---------- */
function renderAblation(D) {
  const A = D.ablation;
  const seeds = A.filter((a) => a.variant.startsWith("Full model")).map((a) => a.rank_ic);
  const lo = Math.min(...seeds), hi = Math.max(...seeds);
  const mean = seeds.reduce((a, b) => a + b, 0) / seeds.length;
  const labels = A.map((a) => a.variant);

  mount("chartAbl", {
    data: {
      labels,
      datasets: [
        { type: "bar", label: "RankIC", data: A.map((a) => a.rank_ic), borderRadius: 3,
          backgroundColor: A.map((a) => (a.variant.startsWith("Full") ? "rgba(247,37,133,.8)" : "rgba(154,164,178,.6)")) },
        { type: "line", label: "Lowest seed", data: labels.map(() => lo), borderColor: "#f9c74f", borderDash: [5, 4], borderWidth: 1.5, pointRadius: 0 },
        { type: "line", label: "Highest seed", data: labels.map(() => hi), borderColor: "#f9c74f", borderDash: [5, 4], borderWidth: 1.5, pointRadius: 0 },
      ],
    },
    options: {
      ...baseOpts, indexAxis: "x",
      plugins: { legend: { position: "bottom" } },
      scales: { x: { ticks: { maxRotation: 55, autoSkip: false, font: { size: 11 } }, grid: { display: false } }, y: { title: { display: true, text: "Mean RankIC over 28 windows" } } },
    },
  });

  const variants = A.filter((a) => !a.variant.startsWith("Full"));
  const maxGap = Math.max(...variants.map((a) => Math.abs(a.rank_ic - mean)));
  const spread = hi - lo;
  $("ablText").innerHTML =
    `The identical full model scored between <b>${lo.toFixed(4)}</b> and <b>${hi.toFixed(4)}</b> across three random seeds ` +
    `(spread ${spread.toFixed(4)}, mean ${mean.toFixed(4)}). ` +
    (maxGap <= spread
      ? `Every variant sits within that spread of the full-model mean, so <b>no component shows a measurable effect</b> in this setup. The paper's claim that each part helps was not reproduced.`
      : `At least one variant moves farther than the seed spread. It would need more seeds to confirm.`);
  $("ablBody").innerHTML = A.map((a) =>
    `<tr><td>${a.variant}</td><td>${a.rank_ic.toFixed(4)}</td><td>${a.rank_icir.toFixed(4)}</td></tr>`).join("");
}