(function () {
  const BLACK = 1, WHITE = -1, EMPTY = 0;
  const PHASE_PLACE = 0, PHASE_CHOOSE_LINE = 1, PHASE_REMOVE = 2;
  const AXES = [[0, 1], [1, 0], [1, 1], [1, -1]];
  const KOMI_LABELS = {
    equal: "双方等量 (ΔR=0)",
    w_plus_1_2: "白贴 1~2 子",
    w_plus_3_5: "白贴 3~5 子",
    b_plus_1_2: "黑多 1~2 子",
    b_plus_3_5: "黑多 3~5 子",
    other: "大非对称",
  };
  const TERM_LABELS = {
    1: "敌子全灭",
    2: "储备耗尽",
    3: "满盘比储备",
    4: "步数上限",
  };

  let allGames = [];
  let replayTimeline = [];
  let currentStep = 0;
  let selectedGame = null;
  let replayAnalysis = [];
  let replayHasAnalysis = false;
  let replayOverlayMode = "diff"; // "diff" | "rem" | "none"
  let statsViewMode = "buckets"; // "buckets" | "recent"
  let latestOpeningKomi = [];
  let latestKomiStats = null;
  let latestMetrics = [];
  let playTimer = null;
  const chartSeriesVisible = {
    elo: { elo: true, heur: true, best: true },
    loss: { total: true, policy: true, val_policy: true, value: true, val_value: true, aux: true },
  };
  const replaySeriesVisible = {
    "win-black": true,
    "win-white": true,
    "actual-diff-black": true,
    "actual-diff-white": true,
    "pred-diff-black": true,
    "pred-diff-white": true,
    "pred-rem": true,
    "actual-rem": true,
  };

  async function fetchJson(path, fallback) {
    try {
      const resp = await fetch(`${path}?t=${Date.now()}`);
      if (!resp.ok) return fallback;
      return await resp.json();
    } catch {
      return fallback;
    }
  }

  function formatChartNumber(value, maximumFractionDigits = 2) {
    return value.toLocaleString("zh-CN", { maximumFractionDigits });
  }

  function chartAxisScale(axis, seriesList) {
    const values = seriesList.flatMap(s => s.data.filter(Number.isFinite));
    let min = axis.min ?? Math.min(...values);
    let max = axis.max ?? Math.max(...values);
    if (!values.length && (axis.min == null || axis.max == null)) {
      return { min: axis.min ?? 0, max: axis.max ?? 1, ticks: [] };
    }
    if (min === max) {
      const padding = Math.max(1, Math.abs(min) * 0.05);
      min = axis.min ?? min - padding;
      max = axis.max ?? max + padding;
    }
    if (max <= min) {
      max = min + Math.max(1, Math.abs(min) * 0.05);
    }
    const roughStep = (max - min) / 4;
    const magnitude = 10 ** Math.floor(Math.log10(roughStep));
    const step = [1, 2, 2.5, 5, 10].find(n => n * magnitude >= roughStep) * magnitude;
    const floorMin = axis.nonNegative ? Math.max(0, Math.floor(min / step) * step) : Math.floor(min / step) * step;
    min = axis.min ?? floorMin;
    max = axis.max ?? Math.ceil(max / step) * step;
    const ticks = [];
    for (let value = Math.ceil(min / step) * step; value <= max + step * 1e-6; value += step) {
      ticks.push(Number(value.toPrecision(12)));
    }
    const decimals = Math.min(12, Math.max(0, 1 - Math.floor(Math.log10(step))));
    return { min, max, ticks, decimals };
  }

  function hideActiveChartTooltip() {
    const tip = document.getElementById("chart-tooltip");
    if (tip) tip.classList.add("hidden");
    document.querySelectorAll(".chart-crosshair").forEach(line => {
      line.style.display = "none";
    });
  }

  function renderSvgChart(containerId, seriesList, xValues, { leftAxis, rightAxis, emptyMsg }) {
    const el = document.getElementById(containerId);
    if (!seriesList.length) {
      el.innerHTML = `<div class="empty-msg">${emptyMsg || "请至少勾选一条曲线"}</div>`;
      return;
    }
    if (!xValues.length || seriesList.every(s => s.data.every(v => !Number.isFinite(v)))) {
      el.innerHTML = `<div class="empty-msg">等待更多迭代数据...</div>`;
      return;
    }

    const W = Math.max(200, el.clientWidth), H = 260;
    const leftSeries = seriesList.filter(s => s.axis !== "right");
    const rightSeries = seriesList.filter(s => s.axis === "right");
    const useLeft = leftSeries.length > 0;
    const useRight = Boolean(rightAxis && rightSeries.length > 0);
    const padL = 60, padR = useRight ? 52 : 18, padT = 38, padB = 50;
    const plotW = W - padL - padR, plotH = H - padT - padB;
    const leftScale = useLeft ? chartAxisScale(leftAxis, leftSeries) : null;
    const rightScale = useRight ? chartAxisScale(rightAxis, rightSeries) : null;
    const xMin = Math.min(...xValues), xMax = Math.max(...xValues);
    const xToPx = value => padL + (xMin === xMax ? plotW / 2 : (value - xMin) / (xMax - xMin) * plotW);
    const yToPx = (value, scale) => padT + plotH - (scale.max <= scale.min ? 0.5 : (value - scale.min) / (scale.max - scale.min)) * plotH;

    let axes = `<path d="M${padL},${padT} V${H - padB} H${W - padR}" fill="none" stroke="#52627a"/>`;
    if (useLeft) {
      axes += `<text class="chart-axis-title" x="16" y="18" fill="${leftAxis.color || "#b8c7dc"}">${leftAxis.label}</text>`;
      leftScale.ticks.forEach(value => {
        const y = yToPx(value, leftScale);
        axes += `<line x1="${padL}" y1="${y}" x2="${W - padR}" y2="${y}" stroke="#283449"/>`;
        axes += `<text class="chart-tick" x="${padL - 8}" y="${y + 4}" text-anchor="end">${formatChartNumber(value, leftScale.decimals)}</text>`;
      });
    } else if (rightScale) {
      rightScale.ticks.forEach(value => {
        const y = yToPx(value, rightScale);
        axes += `<line x1="${padL}" y1="${y}" x2="${W - padR}" y2="${y}" stroke="#283449"/>`;
      });
    }
    if (useRight) {
      axes += `<text class="chart-axis-title" x="${W - 8}" y="18" text-anchor="end" fill="#b8c7dc">${rightAxis.label}</text>`;
      axes += `<line x1="${W - padR}" y1="${padT}" x2="${W - padR}" y2="${H - padB}" stroke="#52627a"/>`;
      rightScale.ticks.forEach(value => {
        const y = yToPx(value, rightScale);
        axes += `<text class="chart-tick" x="${W - padR + 8}" y="${y + 4}">${formatChartNumber(value, 0)}%</text>`;
      });
      const midY = yToPx(50, rightScale);
      axes += `<line x1="${padL}" y1="${midY}" x2="${W - padR}" y2="${midY}" stroke="#64748b" stroke-dasharray="4 4"/>`;
    }

    let paths = "";
    seriesList.forEach(s => {
      const scale = s.axis === "right" ? rightScale : leftScale;
      if (!scale) return;
      let d = "";
      const points = [];
      s.data.forEach((value, i) => {
        if (!Number.isFinite(value)) return;
        const x = xToPx(xValues[i]), y = yToPx(value, scale);
        d += `${d ? " L" : "M"}${x.toFixed(2)},${y.toFixed(2)}`;
        points.push(`<circle cx="${x.toFixed(2)}" cy="${y.toFixed(2)}" r="2.8" fill="${s.color}"/>`);
      });
      if (d) {
        paths += `<path d="${d}" fill="none" stroke="${s.color}" stroke-width="2.2" stroke-dasharray="${s.dash || "none"}" stroke-linejoin="round"/>`;
        if (xValues.length <= 40 || points.length === 1) paths += points.join("");
      }
    });

    const xLabels = [0, Math.floor((xValues.length - 1) / 2), xValues.length - 1]
      .filter((value, i, indices) => indices.indexOf(value) === i)
      .map(i => `<text class="chart-tick" x="${xToPx(xValues[i])}" y="${H - padB + 21}" text-anchor="middle">${xValues[i]}</text>`)
      .join("");
    const xTitle = `<text class="chart-axis-title" x="${padL + plotW / 2}" y="${H - 5}" text-anchor="middle" fill="#b8c7dc">训练轮次（Iter）</text>`;
    const description = `${leftAxis.label}${rightAxis ? `，右轴${rightAxis.label}` : ""}，横轴为训练轮次`;
    el.innerHTML = `<svg viewBox="0 0 ${W} ${H}" role="img" aria-label="${description}">${axes}<line class="chart-crosshair" y1="${padT}" y2="${H - padB}" stroke="#fbbf24" stroke-dasharray="3 3" style="display:none"/>${paths}${xLabels}${xTitle}</svg>`;
    const svg = el.querySelector("svg");
    const crosshair = svg.querySelector(".chart-crosshair");
    const tip = document.getElementById("chart-tooltip");
    let touchActive = false;

    const showTipAt = (e, clampToPlot) => {
      const rect = svg.getBoundingClientRect();
      if (!rect.width || !rect.height) return;
      let relX = (e.clientX - rect.left) / rect.width * W;
      const relY = (e.clientY - rect.top) / rect.height * H;
      if (!clampToPlot) {
        if (relX < padL || relX > W - padR || relY < padT || relY > H - padB) {
          tip.classList.add("hidden");
          if (crosshair) crosshair.style.display = "none";
          return;
        }
      } else {
        relX = Math.max(padL, Math.min(W - padR, relX));
      }
      const iteration = xMin + (relX - padL) / plotW * (xMax - xMin);
      const idx = xValues.reduce((nearest, value, i) => Math.abs(value - iteration) < Math.abs(xValues[nearest] - iteration) ? i : nearest, 0);
      const snapX = xToPx(xValues[idx]);
      if (crosshair) {
        crosshair.setAttribute("x1", snapX);
        crosshair.setAttribute("x2", snapX);
        crosshair.style.display = "";
      }
      const rows = seriesList.map(s => {
        const value = s.data[idx];
        const valueText = Number.isFinite(value) ? `${formatChartNumber(value, s.decimals ?? 2)} ${s.unit}` : "暂无数据";
        const axisText = (useLeft && useRight) ? `（${s.axis === "right" ? "右" : "左"}轴）` : "";
        return `<div><span style="color:${s.color}">●</span> ${s.label}${axisText} <b>${valueText}</b></div>`;
      });
      tip.innerHTML = `<div><b>训练轮次 ${xValues[idx]}</b></div>${rows.join("")}`;
      tip.classList.remove("hidden");
      const isTouch = e.pointerType === "touch" || e.pointerType === "pen";
      if (isTouch) {
        const leftPos = Math.max(8, Math.min(e.clientX - tip.offsetWidth / 2, window.innerWidth - tip.offsetWidth - 8));
        let topPos = e.clientY - tip.offsetHeight - 28;
        if (topPos < 8) {
          topPos = Math.min(e.clientY + 24, window.innerHeight - tip.offsetHeight - 8);
        }
        tip.style.left = `${leftPos}px`;
        tip.style.top = `${Math.max(8, topPos)}px`;
      } else {
        tip.style.left = `${Math.max(8, Math.min(e.clientX + 12, window.innerWidth - tip.offsetWidth - 8))}px`;
        tip.style.top = `${Math.max(8, Math.min(e.clientY + 12, window.innerHeight - tip.offsetHeight - 8))}px`;
      }
    };

    svg.addEventListener("pointerdown", e => {
      if (e.pointerType !== "mouse") {
        hideActiveChartTooltip();
        touchActive = true;
        showTipAt(e, true);
      } else {
        showTipAt(e, false);
      }
    });
    svg.addEventListener("pointermove", e => {
      if (e.pointerType === "mouse") {
        showTipAt(e, false);
      } else if (touchActive) {
        showTipAt(e, true);
      }
    });
    svg.addEventListener("pointerup", () => {
      touchActive = false;
    });
    svg.addEventListener("pointerleave", e => {
      if (e.pointerType === "mouse") {
        tip.classList.add("hidden");
        if (crosshair) crosshair.style.display = "none";
      }
    });
    svg.addEventListener("pointercancel", () => {
      touchActive = false;
      tip.classList.add("hidden");
      if (crosshair) crosshair.style.display = "none";
    });
    svg.addEventListener("contextmenu", e => e.preventDefault());
  }

  function winColorBadge(prob) {
    const pct = (prob * 100).toFixed(1) + "%";
    const diff = Math.abs(prob - 0.5);
    let bg = "rgba(96, 165, 250, 0.16)", fg = "#93c5fd";
    if (diff <= 0.04) { bg = "rgba(52, 211, 153, 0.2)"; fg = "#34d399"; }
    else if (prob > 0.58) { bg = "rgba(251, 191, 36, 0.18)"; fg = "#fbbf24"; }
    else if (prob < 0.42) { bg = "rgba(248, 113, 113, 0.18)"; fg = "#fca5a5"; }
    return `<span class="win-bar-badge" style="background:${bg};color:${fg}">${pct}</span>`;
  }

  function renderKpis(summary, metrics) {
    const latest = metrics.length ? metrics[metrics.length - 1] : null;
    document.getElementById("run-pill").textContent = summary?.run_name || "main_v3";
    document.getElementById("stage-pill").textContent = summary?.stage || latest?.stage || "waiting";
    document.getElementById("preset-pill").textContent = `${summary?.preset || "main"} (${((summary?.n_params || 3028060) / 1e6).toFixed(2)}M)`;
    document.getElementById("gpu-pill").textContent = summary?.gpu_name || "GPU";
    document.getElementById("updated-at").textContent = summary?.updated_at || "尚未同步";

    document.getElementById("kpi-iter").textContent = summary?.iteration != null ? `Iter ${summary.iteration}` : "--";
    const cuTxt = summary?.cu_used != null ? ` · 预算 ${Number(summary.cu_used).toFixed(1)}/${Number(summary.max_cu || 30).toFixed(0)} CU` : "";
    document.getElementById("kpi-games").textContent = `累计 ${summary?.total_games ?? 0} 局${cuTxt}`;
    document.getElementById("kpi-elo").textContent = summary?.elo_estimate != null ? `${summary.elo_estimate >= 0 ? "+" : ""}${Number(summary.elo_estimate).toFixed(0)}` : "--";
    document.getElementById("kpi-heur").textContent = summary?.vs_heur_score != null ? `对启发式得分率 ${(summary.vs_heur_score * 100).toFixed(1)}%` : "对启发式得分率 待评估";
    document.getElementById("kpi-evals").textContent = summary?.sp_evals_per_sec != null ? `${Number(summary.sp_evals_per_sec).toFixed(0)} evals/s` : "--";
    document.getElementById("kpi-gpm").textContent = summary?.sp_games_per_min != null ? `${Number(summary.sp_games_per_min).toFixed(1)} games/min` : "--";
    document.getElementById("kpi-loss").textContent = summary?.train_loss != null ? Number(summary.train_loss).toFixed(3) : "--";
    const valOos = summary?.val_value_loss ?? latest?.val_value_loss;
    const auxVal = summary?.aux_loss ?? latest?.aux_loss;
    document.getElementById("kpi-loss-sub").textContent = summary?.policy_loss != null
      ? `pol ${Number(summary.policy_loss).toFixed(3)} / val ${Number(summary.value_loss).toFixed(3)}${valOos != null ? ` / val_oos ${Number(valOos).toFixed(3)}` : ""}${auxVal != null ? ` / aux ${Number(auxVal).toFixed(3)}` : ""}`
      : "--";
    document.getElementById("kpi-captures").textContent = summary?.avg_captures != null ? `${Number(summary.avg_captures).toFixed(2)} 次/局` : "--";
    document.getElementById("kpi-chain").textContent = `最高连击: ${summary?.max_chain_seen ?? "--"}`;
  }

  let latestChartMetrics = [];

  function renderCharts(metrics) {
    latestChartMetrics = metrics;
    document.getElementById("chart-tooltip").classList.add("hidden");
    const iters = metrics.map(m => m.iteration);
    const eloSeries = [
      { key: "elo", label: "估算 Elo", color: "#34d399", unit: "分", data: metrics.map(m => m.elo_estimate) },
      { key: "heur", label: "对启发式得分率", color: "#60a5fa", axis: "right", unit: "%", data: metrics.map(m => Number.isFinite(m.vs_heur_score) ? m.vs_heur_score * 100 : null) },
      { key: "best", label: "对历史最佳得分率", color: "#fbbf24", axis: "right", unit: "%", dash: "6 3", data: metrics.map(m => Number.isFinite(m.vs_best_score) ? m.vs_best_score * 100 : null) },
    ].filter(s => chartSeriesVisible.elo[s.key]);
    renderSvgChart("chart-elo", eloSeries, iters, {
      leftAxis: { label: "估算 Elo（分）", color: "#34d399" },
      rightAxis: { label: "得分率（%）", min: 0, max: 100 },
    });

    const lossSeries = [
      { key: "total", label: "总损失 Total", color: "#f472b6", unit: "", decimals: 4, data: metrics.map(m => m.train_loss) },
      { key: "policy", label: "策略损失 Policy", color: "#818cf8", unit: "", decimals: 4, data: metrics.map(m => m.policy_loss) },
      { key: "val_policy", label: "验证策略损失 Val Policy", color: "#818cf8", dash: "5 4", unit: "", decimals: 4, data: metrics.map(m => m.val_policy_loss) },
      { key: "value", label: "价值损失 Value", color: "#2dd4bf", unit: "", decimals: 4, data: metrics.map(m => m.value_loss) },
      { key: "val_value", label: "验证价值损失 Val Value", color: "#2dd4bf", dash: "5 4", unit: "", decimals: 4, data: metrics.map(m => m.val_value_loss) },
      { key: "aux", label: "辅助损失 Aux", color: "#fbbf24", unit: "", decimals: 4, data: metrics.map(m => m.aux_loss) },
    ].filter(s => chartSeriesVisible.loss[s.key]);
    renderSvgChart("chart-loss", lossSeries, iters, { leftAxis: { label: "损失值（无量纲）", nonNegative: true } });

    renderSvgChart("chart-perf", [
      { label: "神经网络评估速度", color: "#38bdf8", unit: "次/秒", data: metrics.map(m => m.sp_evals_per_sec) },
    ], iters, { leftAxis: { label: "评估速度（次/秒）", min: 0 } });

    renderSvgChart("chart-plies", [
      { label: "平均对局长度", color: "#c084fc", unit: "动作/局", data: metrics.map(m => m.sp_avg_plies) },
    ], iters, { leftAxis: { label: "对局长度（动作/局）", min: 0 } });

    renderSvgChart("chart-captures", [
      { label: "局均连五收子", color: "#fb923c", unit: "次/局", data: metrics.map(m => m.avg_captures) },
    ], iters, { leftAxis: { label: "收子频次（次/局）", min: 0 } });
  }

  function renderKomiTables(openingKomi, komiStats, metrics) {
    const obody = document.querySelector("#opening-komi-table tbody");
    if (!openingKomi || !openingKomi.length) {
      obody.innerHTML = `<tr><td colspan="6" style="color:var(--muted)">暂无开局探针数据</td></tr>`;
    } else {
      obody.innerHTML = openingKomi.map(r => `
        <tr>
          <td><b>${r.board}</b></td>
          <td>${r.reserve_b} : ${r.reserve_w}</td>
          <td>${winColorBadge(r.raw_black_win_prob)}</td>
          <td>${winColorBadge(r.mcts_black_win_prob)}</td>
          <td>${r.pred_stone_diff >= 0 ? "+" : ""}${Number(r.pred_stone_diff).toFixed(2)}</td>
          <td><code>${r.best_first_move}</code></td>
        </tr>
      `).join("");
    }

    const recent = (metrics || [])
      .filter(m => Number.isFinite(m.iteration) && Number.isFinite(m.sp_games) && m.sp_games > 0)
      .slice(-10);
    const useRecent = statsViewMode === "recent";
    const totalG = useRecent
      ? recent.reduce((sum, m) => sum + m.sp_games, 0)
      : (komiStats?.total_games || 0);
    document.getElementById("term-total-tag").textContent = useRecent
      ? (recent.length ? `最近 ${recent.length} 轮 · ${totalG} 局` : "暂无近期数据")
      : `累计 ${totalG} 局`;
    document.getElementById("term-note").textContent = useRecent
      ? (recent.length
          ? `仅统计 Iter ${recent[0].iteration}–${recent[recent.length - 1].iteration} 的自博弈；条形长度表示该终局方式占近期对局的比例。`
          : "等待最近几轮的自博弈统计。")
      : "条形长度表示该终局方式占累计自博弈局数的比例，右侧显示局数与占比（%）。";

    const tc = useRecent
      ? recent.reduce((counts, m) => {
          Object.entries(m.term_counts || {}).forEach(([k, v]) => {
            counts[k] = (counts[k] || 0) + Number(v || 0);
          });
          return counts;
        }, {})
      : (komiStats?.term_counts || {});
    const termItems = [
      ["敌子全灭", tc.wiped_out || 0, "#34d399"],
      ["储备耗尽", tc.reserve_exhausted || 0, "#60a5fa"],
      ["满盘比储备", tc.board_full || 0, "#fbbf24"],
      ["步数上限", tc.max_plies || 0, "#94a3b8"],
    ];
    document.getElementById("term-bars").innerHTML = termItems.map(([name, cnt, col]) => {
      const pct = totalG > 0 ? ((cnt / totalG) * 100).toFixed(1) : "0.0";
      return `
        <div class="term-row">
          <span>${name}</span>
          <div class="term-track"><div class="term-fill" style="width:${pct}%;background:${col}"></div></div>
          <span style="text-align:right;color:var(--muted)">${cnt} 局 (${pct}%)</span>
        </div>
      `;
    }).join("");

    const ehead = document.querySelector("#empirical-komi-table thead");
    const ebody = document.querySelector("#empirical-komi-table tbody");
    if (useRecent) {
      ehead.innerHTML = "<tr><th>轮次</th><th>局数</th><th>黑胜率</th><th>白胜率</th><th>和局</th><th>平均长度</th><th>局均收子</th></tr>";
      if (!recent.length) {
        ebody.innerHTML = `<tr><td colspan="7" style="color:var(--muted)">暂无近期自博弈统计</td></tr>`;
      } else {
        ebody.innerHTML = recent.slice().reverse().map(m => {
          const g = Math.max(1, m.sp_games);
          return `
            <tr>
              <td><b>Iter ${m.iteration}</b></td>
              <td>${m.sp_games}</td>
              <td>${winColorBadge(m.sp_black_wins / g)}</td>
              <td>${winColorBadge(m.sp_white_wins / g)}</td>
              <td>${m.sp_draws}</td>
              <td>${formatChartNumber(m.sp_avg_plies, 1)}</td>
              <td>${formatChartNumber(m.avg_captures, 2)}</td>
            </tr>
          `;
        }).join("");
      }
      return;
    }

    ehead.innerHTML = "<tr><th>棋盘</th><th>储备差档位</th><th>局数</th><th>黑胜率</th><th>白胜率</th><th>和局</th></tr>";
    const buckets = komiStats?.buckets || {};
    const keys = Object.keys(buckets).sort((a, b) => {
      const [na, ka] = a.split("|"), [nb, kb] = b.split("|");
      return (parseInt(na) - parseInt(nb)) || ka.localeCompare(kb);
    });
    if (!keys.length) {
      ebody.innerHTML = `<tr><td colspan="6" style="color:var(--muted)">暂无自博弈分桶统计</td></tr>`;
    } else {
      ebody.innerHTML = keys.map(k => {
        const [sz, bk] = k.split("|");
        const v = buckets[k];
        const g = Math.max(1, v.games);
        return `
          <tr>
            <td><b>${sz}</b></td>
            <td>${KOMI_LABELS[bk] || bk}</td>
            <td>${v.games}</td>
            <td>${winColorBadge(v.black_wins / g)}</td>
            <td>${((v.white_wins / g) * 100).toFixed(1)}%</td>
            <td>${v.draws}</td>
          </tr>
        `;
      }).join("");
    }
  }

  // Exact JS CaptureGomoku state simulator for interactive replay
  function buildReplayTimeline(game) {
    const n = game.n;
    const nn = n * n;
    const board = new Int8Array(nn);
    let toPlay = BLACK;
    let phase = PHASE_PLACE;
    let rb = game.rb, rw = game.rw;
    let onB = 0, onW = 0;
    let empty = nn;
    let lastPlace = -1;
    let cmask = 0;
    let isBonus = false;
    let chain = 0;
    let captures = 0;
    let done = false;
    let winner = EMPTY;

    const getRes = (p) => p === BLACK ? rb : rw;
    const setRes = (p, v) => { if (p === BLACK) rb = v; else rw = v; };
    const getOn = (p) => p === BLACK ? onB : onW;
    const setOn = (p, v) => { if (p === BLACK) onB = v; else onW = v; };
    const countDir = (r, c, dr, dc, col) => {
      let cnt = 0, rr = r + dr, cc = c + dc;
      while (rr >= 0 && rr < n && cc >= 0 && cc < n && board[rr * n + cc] === col) {
        cnt++; rr += dr; cc += dc;
      }
      return cnt;
    };

    const snap = (desc, highlightCoords = [], removedIdx = -1, actor = BLACK) => ({
      n, board: board.slice(), toPlay, phase, rb, rw, onB, onW,
      lastPlace, isBonus, chain, captures, done, winner,
      desc, highlightCoords, removedIdx, actor,
    });

    const timeline = [snap(`开局 (${n}×${n}, 黑${rb}子 vs 白${rw}子)`)];

    const resolveLine = (lineIdx, actor) => {
      const opp = -actor;
      const axis = Math.floor(lineIdx / 5), offset = lineIdx % 5;
      const [dr, dc] = AXES[axis];
      const r0 = Math.floor(lastPlace / n), c0 = lastPlace % n;
      const lineCoords = [];
      for (let k = 0; k < 5; k++) {
        const rr = r0 + (k - offset) * dr, cc = c0 + (k - offset) * dc;
        board[rr * n + cc] = EMPTY;
        lineCoords.push([rr, cc]);
      }
      setOn(actor, getOn(actor) - 5);
      setRes(actor, getRes(actor) + 5);
      empty += 5;
      cmask = 0;
      captures += 1;

      if (getOn(opp) > 0) {
        phase = PHASE_REMOVE;
        return { lineCoords, descExtra: "成连五收回5子，选择移除敌子" };
      } else {
        if (getRes(opp) > 0) setRes(opp, getRes(opp) - 1);
        if (getOn(opp) + getRes(opp) === 0) {
          done = true; winner = actor;
          return { lineCoords, descExtra: "成连五扣光对手储备获胜！" };
        }
        phase = PHASE_PLACE; isBonus = true; chain += 1;
        return { lineCoords, descExtra: "成连五扣对手1储备子，奖励再落一子" };
      }
    };

    for (const action of (game.moves || [])) {
      if (done) break;
      const actor = toPlay;
      const who = actor === BLACK ? "黑" : "白";
      if (phase === PHASE_PLACE) {
        const r = Math.floor(action / n), c = action % n;
        board[action] = actor;
        setRes(actor, getRes(actor) - 1);
        setOn(actor, getOn(actor) + 1);
        empty -= 1;
        lastPlace = action;

        let mask = 0, lcnt = 0, single = -1;
        for (let a = 0; a < 4; a++) {
          const [dr, dc] = AXES[a];
          const neg = countDir(r, c, -dr, -dc, actor), pos = countDir(r, c, dr, dc, actor);
          if (neg + 1 + pos >= 5) {
            const lo = Math.max(0, 4 - pos), hi = Math.min(4, neg);
            for (let off = lo; off <= hi; off++) {
              const idx = a * 5 + off;
              mask |= (1 << idx); lcnt++; single = idx;
            }
          }
        }
        if (mask === 0) {
          cmask = 0;
          toPlay = -actor; phase = PHASE_PLACE; isBonus = false; chain = 0;
          const opp = toPlay;
          if (getRes(opp) + getOn(opp) === 0 || (empty > 0 && getRes(opp) === 0)) {
            done = true; winner = actor;
          } else if (empty === 0) {
            done = true;
            winner = rb > rw ? BLACK : (rw > rb ? WHITE : EMPTY);
          }
          timeline.push(snap(`${who}落 (${r},${c})`, [], -1, actor));
        } else if (lcnt === 1) {
          const resInfo = resolveLine(single, actor);
          timeline.push(snap(`${who}落 (${r},${c}) → ${resInfo.descExtra}`, resInfo.lineCoords, -1, actor));
        } else {
          cmask = mask; phase = PHASE_CHOOSE_LINE;
          timeline.push(snap(`${who}落 (${r},${c}) 同成${lcnt}条连五线，待选段`, [], -1, actor));
        }
      } else if (phase === PHASE_CHOOSE_LINE) {
        const lineIdx = action - nn;
        const resInfo = resolveLine(lineIdx, actor);
        timeline.push(snap(`${who}选定连线#${lineIdx} → ${resInfo.descExtra}`, resInfo.lineCoords, -1, actor));
      } else if (phase === PHASE_REMOVE) {
        const opp = -actor;
        const r = Math.floor(action / n), c = action % n;
        board[action] = EMPTY;
        setOn(opp, getOn(opp) - 1);
        empty += 1;
        if (getOn(opp) + getRes(opp) === 0) {
          done = true; winner = actor;
          timeline.push(snap(`${who}移除敌子 (${r},${c}) → 全灭敌方获胜！`, [], action, actor));
        } else {
          phase = PHASE_PLACE; isBonus = true; chain += 1;
          timeline.push(snap(`${who}移除敌子 (${r},${c})，奖励再落一子 (连击×${chain})`, [], action, actor));
        }
      }
    }
    return timeline;
  }

  function decodeReplayAnalysis(game, length) {
    const analysis = Array.isArray(game.analysis) ? game.analysis : [];
    const predDiff = Array.isArray(game.pred_diff) ? game.pred_diff : [];
    const predRem = Array.isArray(game.pred_rem) ? game.pred_rem : [];
    const validRate = n => Number.isInteger(n) && n >= 0 && n <= 1000;
    return Array.from({ length }, (_, i) => {
      const st = replayTimeline[i];
      const actualDiff = st ? (st.rb + st.onB) - (st.rw + st.onW) : null;
      const actualRem = Math.max(0, length - 1 - i);
      const pDiff = i < (game.moves || []).length && Number.isFinite(predDiff[i]) ? predDiff[i] / 10 : null;
      const pRem = i < (game.moves || []).length && Number.isFinite(predRem[i]) && predRem[i] >= 0 ? predRem[i] : null;
      const entry = analysis[i];
      if (i >= (game.moves || []).length || !Array.isArray(entry) || !validRate(entry[0])) {
        return { blackRate: null, currentRate: null, candidates: [], actualDiff, predDiff: pDiff, predRem: pRem, actualRem };
      }
      const candidates = (Array.isArray(entry[1]) ? entry[1] : []).filter(c =>
        Array.isArray(c) && Number.isInteger(c[0]) && c[0] >= 0 && c[0] < game.n ** 2 + 20 &&
        Number.isInteger(c[1]) && c[1] > 0 && validRate(c[2])
      ).slice(0, 3);
      return {
        blackRate: entry[0],
        currentRate: validRate(entry[2]) ? entry[2] : null,
        candidates,
        actualDiff,
        predDiff: pDiff,
        predRem: pRem,
        actualRem,
      };
    });
  }

  const replayPercent = rate => (rate / 10).toFixed(1) + "%";

  function markCandidates(ctx, st, candidates, pad, cell) {
    const { n, phase, lastPlace } = st;
    const nn = n * n;
    ctx.save();
    ctx.textAlign = "center";
    ctx.textBaseline = "middle";
    for (const [[action, , rate], i] of candidates.map((c, i) => [c, i]).reverse()) {
      let r, c;
      if (phase === PHASE_CHOOSE_LINE && action >= nn && lastPlace >= 0) {
        const line = action - nn, [dr, dc] = AXES[Math.floor(line / 5)];
        const offset = line % 5, r0 = Math.floor(lastPlace / n), c0 = lastPlace % n;
        ctx.strokeStyle = ["#22d3a5", "#fbbf24", "#60a5fa"][i];
        ctx.lineWidth = 4;
        ctx.beginPath();
        ctx.moveTo(pad + (c0 - offset * dc) * cell, pad + (r0 - offset * dr) * cell);
        ctx.lineTo(pad + (c0 + (4 - offset) * dc) * cell, pad + (r0 + (4 - offset) * dr) * cell);
        ctx.stroke();
        // Keep numbers for overlapping five-stone lines out of the board drawing.
        continue;
      }
      if (action >= nn || (phase === PHASE_PLACE && st.board[action] !== EMPTY) ||
          (phase === PHASE_REMOVE && st.board[action] !== -st.toPlay)) continue;
      r = Math.floor(action / n); c = action % n;
      const x = pad + c * cell, y = pad + r * cell;
      const w = Math.min(46, cell * 0.94), h = Math.min(20, cell * 0.62);
      ctx.fillStyle = "#083b31";
      ctx.fillRect(x - w / 2, y - h / 2, w, h);
      ctx.strokeStyle = ["#22d3a5", "#fbbf24", "#60a5fa"][i];
      ctx.lineWidth = 2;
      ctx.strokeRect(x - w / 2, y - h / 2, w, h);
      ctx.font = "600 12px sans-serif";
      ctx.fillStyle = "#f0fdfa";
      ctx.fillText(Math.round(rate / 10) + "%", x, y + 1);
    }
    ctx.restore();
  }

  function renderCandidates(st, analysis) {
    const el = document.getElementById("candidate-list");
    if (!analysis || !analysis.candidates.length) {
      el.textContent = currentStep === replayTimeline.length - 1 && currentStep > 0 ?
        "棋谱结束，无候选动作" : replayHasAnalysis ?
        "此步没有搜索记录（例如只有一个合法动作）" : "这局棋谱未记录搜索数据";
      return;
    }
    const who = st.toPlay === BLACK ? "黑方" : "白方";
    const colors = ["#22d3a5", "#fbbf24", "#60a5fa"];
    el.innerHTML = '<table aria-label="MCTS 候选动作"><thead><tr><th>候选动作</th><th>' + who +
      '估计胜率</th><th>访问次数</th></tr></thead><tbody>' + analysis.candidates.map(([action, visits, rate], i) => {
        const label = action >= st.n ** 2 ? "连线 #" + (action - st.n ** 2) :
          (st.phase === PHASE_REMOVE ? "移除 " : "落子 ") + "(" + Math.floor(action / st.n) + ", " + action % st.n + ")";
        return '<tr><td><span class="candidate-rank" style="color:' + colors[i] + '">● ' + (i + 1) + '</span> ' + label +
          '</td><td>' + replayPercent(rate) + '</td><td>' + visits + '</td></tr>';
      }).join("") + '</tbody></table>';
  }

  const replayPlot = { width: 380, height: 146, left: 34, right: 340, top: 12, bottom: 118 };
  const replayWinSeries = [
    {
      id: "black",
      side: "黑方胜率",
      color: "#60a5fa",
      dash: "none",
      hollow: false,
      val: (s, i) => {
        if (!s || s.blackRate == null) return null;
        if (!replayTimeline[i] || replayTimeline[i].done) return null;
        if (replayTimeline[i].toPlay !== BLACK) return undefined;
        return s.currentRate != null ? s.currentRate : s.blackRate;
      },
    },
    {
      id: "white",
      side: "白方胜率",
      color: "#f1f5f9",
      dash: "4 3",
      hollow: true,
      val: (s, i) => {
        if (!s || s.blackRate == null) return null;
        if (!replayTimeline[i] || replayTimeline[i].done) return null;
        if (replayTimeline[i].toPlay !== WHITE) return undefined;
        return s.currentRate != null ? s.currentRate : (1000 - s.blackRate);
      },
    },
  ];
  const replayX = i => replayPlot.left + (replayPlot.right - replayPlot.left) * i / Math.max(1, replayTimeline.length - 1);
  const replayYWin = rate => replayPlot.bottom - (replayPlot.bottom - replayPlot.top) * rate / 1000;

  function buildRightOverlayConfig() {
    if (replayOverlayMode === "none" || !replayAnalysis.length) {
      return null;
    }
    if (replayOverlayMode === "diff") {
      const actualBlack = [];
      const actualWhite = [];
      const predBlack = [];
      const predWhite = [];
      replayAnalysis.forEach((s, i) => {
        const st = replayTimeline[i];
        if (!st) {
          actualBlack.push(undefined);
          actualWhite.push(undefined);
          predBlack.push(undefined);
          predWhite.push(undefined);
          return;
        }
        if (!st.done && st.toPlay !== BLACK) {
          actualBlack.push(undefined);
          predBlack.push(undefined);
        } else {
          actualBlack.push(s && Number.isFinite(s.actualDiff) ? s.actualDiff : null);
          predBlack.push(s && Number.isFinite(s.predDiff) ? s.predDiff : null);
        }
        if (!st.done && st.toPlay !== WHITE) {
          actualWhite.push(undefined);
          predWhite.push(undefined);
        } else {
          actualWhite.push(s && Number.isFinite(s.actualDiff) ? -s.actualDiff : null);
          predWhite.push(s && Number.isFinite(s.predDiff) ? -s.predDiff : null);
        }
      });
      const hasPredBlack = predBlack.some(Number.isFinite);
      const hasPredWhite = predWhite.some(Number.isFinite);
      const hasPred = hasPredBlack || hasPredWhite;
      const allSeries = [
        { id: "actual-diff-black", label: "黑实际子差", color: "#fbbf24", dash: "2 2", hollow: false, values: actualBlack, fmt: v => `${v >= 0 ? "+" : ""}${v.toFixed(0)} 子` },
        { id: "actual-diff-white", label: "白实际子差", color: "#fb923c", dash: "2 2", hollow: true, values: actualWhite, fmt: v => `${v >= 0 ? "+" : ""}${v.toFixed(0)} 子` },
      ];
      if (hasPredBlack) {
        allSeries.push({ id: "pred-diff-black", label: "黑预测子差", color: "#34d399", dash: "none", hollow: false, values: predBlack, fmt: v => `${v >= 0 ? "+" : ""}${v.toFixed(1)} 子` });
      }
      if (hasPredWhite) {
        allSeries.push({ id: "pred-diff-white", label: "白预测子差", color: "#f472b6", dash: "4 3", hollow: true, values: predWhite, fmt: v => `${v >= 0 ? "+" : ""}${v.toFixed(1)} 子` });
      }
      const visibleSeries = allSeries.filter(s => replaySeriesVisible[s.id] !== false);
      const boundRef = visibleSeries.length ? visibleSeries : allSeries;
      const all = boundRef.flatMap(s => s.values).filter(Number.isFinite);
      const boundary = Math.max(2, ...all.map(v => Math.abs(v)));
      const bound = Math.ceil(boundary);
      return {
        allSeries,
        series: visibleSeries,
        min: -bound,
        max: bound,
        ticks: [bound, 0, -bound],
        tickFmt: v => (v > 0 ? `+${v}` : `${v}`) + "子",
        missingPredHint: hasPred ? "" : "（模型预测子差将在下轮新增棋谱中显示）",
      };
    }
    // "rem" mode
    const predRemVals = replayAnalysis.map(s => (s && Number.isFinite(s.predRem) ? s.predRem : null));
    const actualRemVals = replayAnalysis.map(s => (s && Number.isFinite(s.actualRem) ? s.actualRem : null));
    const hasPredRem = predRemVals.some(Number.isFinite);
    const allSeries = [];
    if (hasPredRem) {
      allSeries.push({ id: "pred-rem", label: "预测剩步", color: "#c084fc", dash: "none", hollow: false, values: predRemVals, fmt: v => `${Math.round(v)} 步` });
    }
    allSeries.push({ id: "actual-rem", label: "实际剩步", color: "#94a3b8", dash: "3 3", hollow: true, values: actualRemVals, fmt: v => `${Math.round(v)} 步` });
    const visibleSeries = allSeries.filter(s => replaySeriesVisible[s.id] !== false);
    const boundRef = visibleSeries.length ? visibleSeries : allSeries;
    const maxRem = Math.max(10, ...boundRef.flatMap(s => s.values).filter(Number.isFinite));
    const ceilRem = Math.ceil(maxRem / 10) * 10;
    return {
      allSeries,
      series: visibleSeries,
      min: 0,
      max: ceilRem,
      ticks: [ceilRem, Math.round(ceilRem / 2), 0],
      tickFmt: v => `${v}步`,
      missingPredHint: hasPredRem ? "" : "（旧棋谱未含模型预测剩步，仅显示实际剩步）",
    };
  }

  let activeRightOverlay = null;

  function renderReplayCurve() {
    const el = document.getElementById("replay-winrate");
    const togglesEl = document.getElementById("replay-curve-toggles");
    if (!replayTimeline.length) {
      el.textContent = "暂无棋谱数据";
      if (togglesEl) togglesEl.innerHTML = "";
      return;
    }
    activeRightOverlay = buildRightOverlayConfig();
    if (!replayHasAnalysis && !activeRightOverlay) {
      el.textContent = "这局棋谱未记录逐步胜率";
      if (togglesEl) togglesEl.innerHTML = "";
      return;
    }
    const dashClass = dash =>
      !dash || dash === "none" ? ""
        : (dash.includes("4") || dash.includes("2")) ? "legend-dashed"
        : "legend-dotted";
    const toggleItems = [];
    if (replayHasAnalysis) {
      replayWinSeries.forEach(s => {
        toggleItems.push({ key: `win-${s.id}`, label: s.side, color: s.color, dash: s.dash });
      });
    }
    if (activeRightOverlay) {
      activeRightOverlay.allSeries.forEach(s => {
        toggleItems.push({ key: s.id, label: s.label, color: s.color, dash: s.dash });
      });
    }
    if (togglesEl) {
      togglesEl.innerHTML = toggleItems.map(it => {
        const checked = replaySeriesVisible[it.key] !== false ? " checked" : "";
        const uncheckedCls = checked ? "" : " unchecked";
        const swatchCls = dashClass(it.dash);
        const swatchStyle = swatchCls ? `color:${it.color}` : `background:${it.color}`;
        return `<label class="leg-item leg-toggle${uncheckedCls}"><input type="checkbox" data-replay-toggle="${it.key}"${checked} /><i class="${swatchCls}" style="${swatchStyle}"></i>${it.label}</label>`;
      }).join("");
      togglesEl.querySelectorAll("[data-replay-toggle]").forEach(chk => {
        chk.addEventListener("change", () => {
          replaySeriesVisible[chk.dataset.replayToggle] = chk.checked;
          chk.closest?.(".leg-toggle")?.classList.toggle("unchecked", !chk.checked);
          renderReplayCurve();
          updateReplayCurve(replayAnalysis[currentStep]);
        });
      });
    }
    const { width, height, left, bottom } = replayPlot;
    const winActive = replayHasAnalysis
      ? replayWinSeries.map(s => ({ ...s, values: replayAnalysis.map((a, i) => s.val(a, i)) }))
          .filter(s => s.values.some(Number.isFinite))
      : [];
    const visibleWin = winActive.filter(s => replaySeriesVisible[`win-${s.id}`] !== false);
    const hasRightOverlay = Boolean(activeRightOverlay && activeRightOverlay.series.length > 0);
    if (!visibleWin.length && !hasRightOverlay) {
      el.innerHTML = `<div class="empty-msg" style="height:120px">请至少勾选一条曲线</div><div id="winrate-current"></div>`;
      return;
    }
    const right = hasRightOverlay ? replayPlot.right : 362;
    const xAt = i => left + (right - left) * i / Math.max(1, replayTimeline.length - 1);
    const top = replayPlot.top;
    const last = replayTimeline.length - 1;
    const grid = [0, 500, 1000].map(rate => {
      const y = replayYWin(rate);
      return `<line x1="${left}" x2="${right}" y1="${y}" y2="${y}" stroke="#43526a" stroke-dasharray="${rate === 500 ? "3 3" : "none"}"/>
        <text x="${left - 4}" y="${y + 3}" text-anchor="end">${rate / 10}%</text>`;
    }).join("");

    const rightMapY = v => {
      const span = Math.max(1e-6, activeRightOverlay.max - activeRightOverlay.min);
      return bottom - (bottom - top) * (v - activeRightOverlay.min) / span;
    };
    const rightAxisSvg = hasRightOverlay
      ? `<line x1="${right}" x2="${right}" y1="${top}" y2="${bottom}" stroke="#52627a"/>` +
        activeRightOverlay.ticks.map(v => {
          const y = rightMapY(v);
          return `<text x="${right + 4}" y="${y + 3}" text-anchor="start" fill="#9caec7">${activeRightOverlay.tickFmt(v)}</text>`;
        }).join("")
      : "";

    const renderSeriesPaths = (seriesList, yFn, dotPrefix) => seriesList.map(s => {
      const pointFill = s.hollow ? "#0b0f17" : s.color;
      let path = "", prev = false;
      const isolated = [];
      s.values.forEach((value, i) => {
        if (value === undefined) return;
        if (!Number.isFinite(value)) { prev = false; return; }
        const x = xAt(i).toFixed(2), y = yFn(value).toFixed(2);
        path += `${prev ? "L" : "M"}${x},${y}`;
        if (!prev && !s.values.slice(i + 1).some(Number.isFinite)) {
          isolated.push(`<circle cx="${x}" cy="${y}" r="${s.hollow ? 3 : 2}" fill="${pointFill}" stroke="${s.color}"/>`);
        }
        prev = true;
      });
      const stroke = `stroke="${s.color}" stroke-width="1.9" stroke-dasharray="${s.dash}"`;
      return `<path d="${path}" fill="none" ${stroke}/>${isolated.join("")}
        <circle id="${dotPrefix}-${s.id}" r="${s.hollow ? 4.5 : 3}" fill="${pointFill}" stroke="${s.color}" stroke-width="1.5" style="display:none"/>`;
    }).join("");

    const winSvg = renderSeriesPaths(visibleWin, replayYWin, "winrate-dot");
    const overlaySvg = hasRightOverlay ? renderSeriesPaths(activeRightOverlay.series, rightMapY, "overlay-dot") : "";

    el.innerHTML = `<svg role="img" aria-label="黑白各自回合胜率与模型预测曲线" viewBox="0 0 ${width} ${height}" fill="#aab9cf" font-size="10">
      ${grid}${rightAxisSvg}<line id="winrate-cursor" y1="${top}" y2="${bottom}" stroke="#fbbf24" stroke-dasharray="3 3"/>
      ${overlaySvg}${winSvg}
      <text x="${left}" y="136" text-anchor="middle">0</text><text x="${(left + right) / 2}" y="136" text-anchor="middle">步数</text>
      <text x="${right}" y="136" text-anchor="middle">${last}</text></svg><div id="winrate-current"></div>`;
    const svg = el.querySelector("svg");
    let scrubActive = false;
    const scrubTo = e => {
      const box = svg.getBoundingClientRect();
      if (!box.width) return;
      const px = (e.clientX - box.left) * width / box.width;
      stopAutoPlay();
      showStep(Math.round((px - left) * last / Math.max(1, right - left)));
    };
    svg.addEventListener("pointerdown", e => {
      scrubActive = true;
      scrubTo(e);
    });
    svg.addEventListener("pointermove", e => {
      if (scrubActive) scrubTo(e);
    });
    svg.addEventListener("pointerup", () => { scrubActive = false; });
    svg.addEventListener("pointercancel", () => { scrubActive = false; });
    svg.addEventListener("contextmenu", e => e.preventDefault());
  }

  function updateReplayCurve(analysis) {
    const cursor = document.getElementById("winrate-cursor");
    const curEl = document.getElementById("winrate-current");
    if (!cursor || !curEl) return;
    const hasRightOverlay = Boolean(activeRightOverlay && activeRightOverlay.series.length > 0);
    const right = hasRightOverlay ? replayPlot.right : 362;
    const x = replayPlot.left + (right - replayPlot.left) * currentStep / Math.max(1, replayTimeline.length - 1);
    cursor.setAttribute("x1", x);
    cursor.setAttribute("x2", x);
    const parts = [];
    if (replayHasAnalysis) {
      replayWinSeries.forEach(s => {
        const visible = replaySeriesVisible[`win-${s.id}`] !== false;
        const value = analysis ? s.val(analysis, currentStep) : null;
        const dot = document.getElementById(`winrate-dot-${s.id}`);
        if (dot) {
          dot.style.display = (visible && Number.isFinite(value)) ? "" : "none";
          if (visible && Number.isFinite(value)) {
            dot.setAttribute("cx", x);
            dot.setAttribute("cy", replayYWin(value));
          }
        }
        if (visible && Number.isFinite(value)) parts.push(`${s.side} ${replayPercent(value)}`);
      });
    }
    if (hasRightOverlay) {
      const span = Math.max(1e-6, activeRightOverlay.max - activeRightOverlay.min);
      const rightMapY = v => replayPlot.bottom - (replayPlot.bottom - replayPlot.top) * (v - activeRightOverlay.min) / span;
      activeRightOverlay.series.forEach(s => {
        const value = s.values[currentStep];
        const dot = document.getElementById(`overlay-dot-${s.id}`);
        if (dot) {
          dot.style.display = Number.isFinite(value) ? "" : "none";
          if (Number.isFinite(value)) {
            dot.setAttribute("cx", x);
            dot.setAttribute("cy", rightMapY(value));
          }
        }
        if (Number.isFinite(value)) parts.push(`${s.label} ${s.fmt(value)}`);
      });
    }
    const hint = activeRightOverlay?.missingPredHint ? ` ${activeRightOverlay.missingPredHint}` : "";
    curEl.textContent = `第 ${currentStep} 步 · ${parts.length ? parts.join(" · ") : "暂无搜索估值"}${hint}`;
  }

  function drawBoard(st, candidates) {
    const canvas = document.getElementById("board-canvas");
    const ctx = canvas.getContext("2d");
    const size = canvas.width;
    const n = st.n;
    const pad = 28;
    const cell = (size - pad * 2) / Math.max(1, n - 1);

    ctx.fillStyle = "#d9b37c";
    ctx.fillRect(0, 0, size, size);

    ctx.strokeStyle = "#4a3218";
    ctx.lineWidth = 1.35;
    for (let i = 0; i < n; i++) {
      const p = pad + i * cell;
      ctx.beginPath(); ctx.moveTo(pad, p); ctx.lineTo(size - pad, p); ctx.stroke();
      ctx.beginPath(); ctx.moveTo(p, pad); ctx.lineTo(p, size - pad); ctx.stroke();
    }

    ctx.fillStyle = "#4a3218";
    ctx.font = "11px sans-serif";
    ctx.textAlign = "center";
    for (let i = 0; i < n; i++) {
      const p = pad + i * cell;
      ctx.fillText(String(i), p, pad - 10);
      ctx.fillText(String(i), pad - 14, p + 4);
    }

    // Highlight recovered 5-in-a-row cells
    st.highlightCoords.forEach(([r, c]) => {
      const x = pad + c * cell, y = pad + r * cell;
      ctx.strokeStyle = "#10b981";
      ctx.lineWidth = 2.5;
      ctx.setLineDash([4, 3]);
      ctx.beginPath(); ctx.arc(x, y, cell * 0.42, 0, Math.PI * 2); ctx.stroke();
      ctx.setLineDash([]);
    });

    // Highlight permanently removed enemy stone
    if (st.removedIdx >= 0) {
      const r = Math.floor(st.removedIdx / n), c = st.removedIdx % n;
      const x = pad + c * cell, y = pad + r * cell, d = cell * 0.25;
      ctx.strokeStyle = "#ef4444";
      ctx.lineWidth = 3;
      ctx.beginPath(); ctx.moveTo(x - d, y - d); ctx.lineTo(x + d, y + d); ctx.stroke();
      ctx.beginPath(); ctx.moveTo(x + d, y - d); ctx.lineTo(x - d, y + d); ctx.stroke();
    }

    // Stones
    const rad = cell * 0.43;
    for (let r = 0; r < n; r++) {
      for (let c = 0; c < n; c++) {
        const v = st.board[r * n + c];
        if (v === EMPTY) continue;
        const x = pad + c * cell, y = pad + r * cell;
        const grad = ctx.createRadialGradient(x - rad * 0.3, y - rad * 0.3, rad * 0.1, x, y, rad);
        if (v === BLACK) {
          grad.addColorStop(0, "#4b5563");
          grad.addColorStop(1, "#090d16");
        } else {
          grad.addColorStop(0, "#ffffff");
          grad.addColorStop(1, "#cbd5e1");
        }
        ctx.fillStyle = grad;
        ctx.beginPath(); ctx.arc(x, y, rad, 0, Math.PI * 2); ctx.fill();
        ctx.strokeStyle = v === BLACK ? "#000" : "#94a3b8";
        ctx.lineWidth = 0.8;
        ctx.stroke();

        if (st.lastPlace === r * n + c) {
          ctx.strokeStyle = "#f59e0b";
          ctx.lineWidth = 2.2;
          ctx.beginPath(); ctx.arc(x, y, rad * 0.45, 0, Math.PI * 2); ctx.stroke();
        }
      }
    }
    markCandidates(ctx, st, candidates, pad, cell);
  }

  function showStep(idx) {
    if (!replayTimeline.length) return;
    currentStep = Math.max(0, Math.min(replayTimeline.length - 1, idx));
    const st = replayTimeline[currentStep];
    const analysis = replayAnalysis[currentStep];
    drawBoard(st, analysis?.candidates ?? []);
    renderCandidates(st, analysis);
    updateReplayCurve(analysis);

    document.getElementById("b-res").textContent = st.rb;
    document.getElementById("b-on").textContent = st.onB;
    document.getElementById("w-res").textContent = st.rw;
    document.getElementById("w-on").textContent = st.onW;
    document.getElementById("box-black").classList.toggle("active", !st.done && st.toPlay === BLACK);
    document.getElementById("box-white").classList.toggle("active", !st.done && st.toPlay === WHITE);

    const wTxt = st.done ? (st.winner === BLACK ? " | 胜者: 黑方" : st.winner === WHITE ? " | 胜者: 白方" : " | 平局") : "";
    document.getElementById("turn-info").textContent = `${st.desc} (累计收子 ${st.captures})${wTxt}`;
    document.getElementById("ply-slider").value = String(currentStep);
    document.getElementById("ply-counter").textContent = `步数: ${currentStep} / ${replayTimeline.length - 1}`;

    const logEl = document.getElementById("move-log");
    const chips = logEl.querySelectorAll(".move-chip");
    chips.forEach((el, i) => el.classList.toggle("current", i === currentStep));

    const chipRect = chips[currentStep].getBoundingClientRect();
    const visibleTop = logEl.getBoundingClientRect().top + logEl.clientTop;
    const visibleBottom = visibleTop + logEl.clientHeight;
    if (chipRect.top < visibleTop) {
      logEl.scrollTop -= visibleTop - chipRect.top;
    } else if (chipRect.bottom > visibleBottom) {
      logEl.scrollTop += chipRect.bottom - visibleBottom;
    }
  }

  function loadSelectedGame(idx) {
    stopAutoPlay();
    const g = allGames[idx];
    if (!g) return;
    selectedGame = g;
    replayTimeline = buildReplayTimeline(g);
    replayAnalysis = decodeReplayAnalysis(g, replayTimeline.length);
    replayHasAnalysis = replayAnalysis.some(s => s && s.blackRate != null);
    renderReplayCurve();
    const slider = document.getElementById("ply-slider");
    slider.max = String(replayTimeline.length - 1);
    const logEl = document.getElementById("move-log");
    logEl.innerHTML = replayTimeline.map((s, i) =>
      `<span class="move-chip" data-idx="${i}">#${i} ${s.desc.slice(0, 18)}</span>`
    ).join("");
    logEl.querySelectorAll(".move-chip").forEach(chip => {
      chip.addEventListener("click", () => showStep(Number(chip.dataset.idx)));
    });
    showStep(0);
  }

  function stopAutoPlay() {
    if (playTimer) {
      clearInterval(playTimer);
      playTimer = null;
      document.getElementById("btn-play").textContent = "播放";
    }
  }

  function toggleAutoPlay() {
    if (playTimer) {
      stopAutoPlay();
      return;
    }
    const ms = Number(document.getElementById("speed-select").value || 500);
    document.getElementById("btn-play").textContent = "暂停";
    playTimer = setInterval(() => {
      if (currentStep >= replayTimeline.length - 1) {
        stopAutoPlay();
      } else {
        showStep(currentStep + 1);
      }
    }, ms);
  }


  function renderNonNnEngine(data) {
    const sec = document.getElementById("non-nn-section");
    if (!sec) return;
    if (!data || !data.latest) {
      sec.style.display = "none";
      return;
    }
    sec.style.display = "";
    const L = data.latest;
    const pill = document.getElementById("non-nn-ver-pill");
    if (pill) pill.textContent = `${L.version} · 0 NN · ≤${L.time_budget_ms}ms`;
    const codeLink = document.getElementById("non-nn-code-link");
    if (codeLink && L.repo_url) codeLink.href = L.repo_url;
    const repLink = document.getElementById("non-nn-report-link");
    if (repLink && L.report_url) repLink.href = L.report_url;

    const kpis = document.getElementById("non-nn-kpis");
    if (kpis) {
      kpis.innerHTML = `
        <div class="kpi-card">
          <div class="kpi-label">最新版本 / 实时耗时上限</div>
          <div class="kpi-value accent-green">${L.version} · ${L.max_move_ms}ms</div>
          <div class="kpi-sub">纯 C++17 零神经网络 · 预算 ${L.time_budget_ms}ms/步 · ${L.updated_at}</div>
        </div>
        <div class="kpi-card">
          <div class="kpi-label">9×9 对阵 Lv.10 @ 64po</div>
          <div class="kpi-value accent-blue">${L.score_9x9_64po}</div>
          <div class="kpi-sub">${L.score_9x9_combined} · 8po 峰值 ${L.score_8po_peak}</div>
        </div>
        <div class="kpi-card">
          <div class="kpi-label">${L.kpi3_label || "区块验证精度 (Value / Policy)"}</div>
          <div class="kpi-value accent-amber">${L.kpi3_value || ("Sign " + L.val_sign_acc + "%")}</div>
          <div class="kpi-sub">${L.kpi3_sub || ("15×15 R²=" + L.val_r2_15x15 + " · Place Top-5=" + L.place_top5 + "% · Rem Top-5=" + L.remove_top5 + "%")}</div>
        </div>
        <div class="kpi-card">
          <div class="kpi-label">双线程搜索吞吐 (节点/步)</div>
          <div class="kpi-value">${L.nodes_9x9}</div>
          <div class="kpi-sub">9×9: ${L.nodes_9x9} · 15×15: ${L.nodes_15x15}</div>
        </div>
      `;
    }

    const tags = document.getElementById("non-nn-tags");
    if (tags && Array.isArray(L.highlights)) {
      tags.innerHTML = L.highlights.map(h => `<span class="non-nn-tag">${h}</span>`).join("");
    }

    const tbody = document.querySelector("#non-nn-table tbody");
    if (tbody && Array.isArray(data.versions)) {
      tbody.innerHTML = data.versions.map(v => `
        <tr class="${v.is_latest ? "non-nn-latest-row" : ""}">
          <td>${v.version}${v.is_latest ? " (Latest)" : ""}</td>
          <td>${v.arch}</td>
          <td>${v.vs_8po}</td>
          <td>${v.vs_64po_9x9}</td>
          <td>${v.vs_64po_15x15}</td>
          <td>${v.max_ms}</td>
          <td>${v.nodes}</td>
        </tr>
      `).join("");
    }
  }

  async function refreshAll() {
    const [summary, metrics, openingKomi, komiStats, games, nonNnData] = await Promise.all([
      fetchJson("data/summary.json", null),
      fetchJson("data/metrics.json", []),
      fetchJson("data/opening_komi.json", []),
      fetchJson("data/komi_stats.json", null),
      fetchJson("data/games.json", []),
      fetchJson("data/non_nn_engine.json", null),
    ]);

    latestOpeningKomi = openingKomi || [];
    latestKomiStats = komiStats;
    latestMetrics = metrics || [];
    renderKpis(summary, latestMetrics);
    renderCharts(latestMetrics);
    renderKomiTables(latestOpeningKomi, latestKomiStats, latestMetrics);
    renderNonNnEngine(nonNnData);

    if (Array.isArray(games) && games.length) {
      const key = g => JSON.stringify([g.iteration, g.n, g.rb, g.rw, g.moves]);
      const selectedKey = selectedGame && key(selectedGame);
      const selectedIndex = games.findIndex(g => key(g) === selectedKey);
      allGames = games;
      const sel = document.getElementById("game-select");
      sel.innerHTML = games.map((g, i) => {
        const w = g.winner === BLACK ? "黑胜" : g.winner === WHITE ? "白胜" : "和";
        const tr = TERM_LABELS[g.term_reason] || "";
        return `<option value="${i}">Iter ${g.iteration ?? "?"} · ${g.n}×${g.n} (${g.rb}:${g.rw}) · ${w} (${tr}) · 收子${g.captures} 连击${g.max_chain}</option>`;
      }).join("");
      if (!selectedGame) {
        loadSelectedGame(games.length - 1);
        sel.value = String(games.length - 1);
      } else {
        // Keep the current replay running even when the rolling window drops it.
        if (selectedIndex < 0) sel.insertAdjacentHTML("afterbegin", '<option value="-1" disabled>当前棋谱（已移出最新列表）</option>');
        sel.value = String(selectedIndex);
      }
    }
  }

  document.getElementById("refresh-btn").addEventListener("click", refreshAll);
  document.getElementById("game-select").addEventListener("change", (e) => loadSelectedGame(Number(e.target.value)));
  document.getElementById("btn-first").addEventListener("click", () => { stopAutoPlay(); showStep(0); });
  document.getElementById("btn-prev").addEventListener("click", () => { stopAutoPlay(); showStep(currentStep - 1); });
  document.getElementById("btn-next").addEventListener("click", () => { stopAutoPlay(); showStep(currentStep + 1); });
  document.getElementById("btn-last").addEventListener("click", () => { stopAutoPlay(); showStep(replayTimeline.length - 1); });
  document.getElementById("btn-play").addEventListener("click", toggleAutoPlay);
  document.getElementById("ply-slider").addEventListener("input", (e) => { stopAutoPlay(); showStep(Number(e.target.value)); });

  setInterval(() => {
    if (document.getElementById("auto-refresh-chk").checked) {
      refreshAll();
    }
  }, 60000);

  document.querySelectorAll("[data-stats-mode]").forEach(btn => {
    btn.addEventListener("click", () => {
      statsViewMode = btn.dataset.statsMode;
      document.querySelectorAll("[data-stats-mode]").forEach(b => b.classList.toggle("active", b === btn));
      renderKomiTables(latestOpeningKomi, latestKomiStats, latestMetrics);
    renderNonNnEngine(nonNnData);
    });
  });

  document.querySelectorAll("[data-overlay]").forEach(btn => {
    btn.addEventListener("click", () => {
      replayOverlayMode = btn.dataset.overlay;
      document.querySelectorAll("[data-overlay]").forEach(b => b.classList.toggle("active", b === btn));
      if (replayTimeline.length) {
        renderReplayCurve();
        updateReplayCurve(replayAnalysis[currentStep]);
      }
    });
  });

  document.querySelectorAll("[data-series-toggle]").forEach(chk => {
    chk.addEventListener("change", () => {
      const [chartKey, seriesKey] = chk.dataset.seriesToggle.split(":");
      if (chartSeriesVisible[chartKey]) {
        chartSeriesVisible[chartKey][seriesKey] = chk.checked;
      }
      chk.closest?.(".leg-toggle")?.classList.toggle("unchecked", !chk.checked);
      renderCharts(latestChartMetrics);
    });
  });

  document.addEventListener("pointerdown", e => {
    if (!e.target?.closest?.(".chart-box svg")) {
      hideActiveChartTooltip();
    }
  });

  window.addEventListener("resize", () => renderCharts(latestChartMetrics));
  refreshAll();
})();
