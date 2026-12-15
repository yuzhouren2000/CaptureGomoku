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
  let playTimer = null;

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
    min = axis.min ?? Math.floor(min / step) * step;
    max = axis.max ?? Math.ceil(max / step) * step;
    const ticks = [];
    for (let value = Math.ceil(min / step) * step; value <= max + step * 1e-6; value += step) {
      ticks.push(Number(value.toPrecision(12)));
    }
    const decimals = Math.min(12, Math.max(0, 1 - Math.floor(Math.log10(step))));
    return { min, max, ticks, decimals };
  }

  function renderSvgChart(containerId, seriesList, xValues, { leftAxis, rightAxis }) {
    const el = document.getElementById(containerId);
    if (!xValues.length || seriesList.every(s => s.data.every(v => !Number.isFinite(v)))) {
      el.innerHTML = `<div class="empty-msg">等待更多迭代数据...</div>`;
      return;
    }

    const W = Math.max(200, el.clientWidth), H = 260;
    const padL = 60, padR = rightAxis ? 52 : 18, padT = 38, padB = 50;
    const plotW = W - padL - padR, plotH = H - padT - padB;
    const leftScale = chartAxisScale(leftAxis, seriesList.filter(s => s.axis !== "right"));
    const rightScale = rightAxis && chartAxisScale(rightAxis, seriesList.filter(s => s.axis === "right"));
    const xMin = Math.min(...xValues), xMax = Math.max(...xValues);
    const xToPx = value => padL + (xMin === xMax ? plotW / 2 : (value - xMin) / (xMax - xMin) * plotW);
    const yToPx = (value, scale) => padT + plotH - (scale.max <= scale.min ? 0.5 : (value - scale.min) / (scale.max - scale.min)) * plotH;

    let axes = `<text class="chart-axis-title" x="16" y="18" fill="${leftAxis.color || "#b8c7dc"}">${leftAxis.label}</text>`;
    axes += `<path d="M${padL},${padT} V${H - padB} H${W - padR}" fill="none" stroke="#52627a"/>`;
    leftScale.ticks.forEach(value => {
      const y = yToPx(value, leftScale);
      axes += `<line x1="${padL}" y1="${y}" x2="${W - padR}" y2="${y}" stroke="#283449"/>`;
      axes += `<text class="chart-tick" x="${padL - 8}" y="${y + 4}" text-anchor="end">${formatChartNumber(value, leftScale.decimals)}</text>`;
    });
    if (rightAxis) {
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
    el.innerHTML = `<svg viewBox="0 0 ${W} ${H}" role="img" aria-label="${description}">${axes}${paths}${xLabels}${xTitle}</svg>`;
    const svg = el.querySelector("svg");
    const tip = document.getElementById("chart-tooltip");
    svg.addEventListener("pointermove", e => {
      const rect = svg.getBoundingClientRect();
      const relX = (e.clientX - rect.left) / rect.width * W;
      const relY = (e.clientY - rect.top) / rect.height * H;
      if (relX < padL || relX > W - padR || relY < padT || relY > H - padB) {
        tip.classList.add("hidden");
        return;
      }
      const iteration = xMin + (relX - padL) / plotW * (xMax - xMin);
      const idx = xValues.reduce((nearest, value, i) => Math.abs(value - iteration) < Math.abs(xValues[nearest] - iteration) ? i : nearest, 0);
      const rows = seriesList.map(s => {
        const value = s.data[idx];
        const valueText = Number.isFinite(value) ? `${formatChartNumber(value, s.decimals ?? 2)} ${s.unit}` : "暂无数据";
        const axisText = rightAxis ? `（${s.axis === "right" ? "右" : "左"}轴）` : "";
        return `<div><span style="color:${s.color}">●</span> ${s.label}${axisText} <b>${valueText}</b></div>`;
      });
      tip.innerHTML = `<div><b>训练轮次 ${xValues[idx]}</b></div>${rows.join("")}`;
      tip.classList.remove("hidden");
      tip.style.left = `${Math.max(8, Math.min(e.clientX + 12, window.innerWidth - tip.offsetWidth - 8))}px`;
      tip.style.top = `${Math.max(8, Math.min(e.clientY + 12, window.innerHeight - tip.offsetHeight - 8))}px`;
    });
    svg.addEventListener("pointerleave", () => tip.classList.add("hidden"));
    svg.addEventListener("pointerup", e => {
      if (e.pointerType === "touch") tip.classList.add("hidden");
    });
    svg.addEventListener("pointercancel", () => tip.classList.add("hidden"));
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
    document.getElementById("stage-pill").textContent = summary?.stage || latest?.stage || "waiting";
    document.getElementById("preset-pill").textContent = `${summary?.preset || "main"} (${((summary?.n_params || 2990809) / 1e6).toFixed(2)}M)`;
    document.getElementById("updated-at").textContent = summary?.updated_at || "尚未同步";

    document.getElementById("kpi-iter").textContent = summary?.iteration != null ? `Iter ${summary.iteration}` : "--";
    const cuTxt = summary?.cu_used != null ? ` · 预算 ${Number(summary.cu_used).toFixed(1)}/${Number(summary.max_cu || 30).toFixed(0)} CU` : "";
    document.getElementById("kpi-games").textContent = `累计 ${summary?.total_games ?? 0} 局${cuTxt}`;
    document.getElementById("kpi-elo").textContent = summary?.elo_estimate != null ? `${summary.elo_estimate >= 0 ? "+" : ""}${Number(summary.elo_estimate).toFixed(0)}` : "--";
    document.getElementById("kpi-heur").textContent = summary?.vs_heur_score != null ? `对启发式得分率 ${(summary.vs_heur_score * 100).toFixed(1)}%` : "对启发式得分率 待评估";
    document.getElementById("kpi-evals").textContent = summary?.sp_evals_per_sec != null ? `${Number(summary.sp_evals_per_sec).toFixed(0)} evals/s` : "--";
    document.getElementById("kpi-gpm").textContent = summary?.sp_games_per_min != null ? `${Number(summary.sp_games_per_min).toFixed(1)} games/min` : "--";
    document.getElementById("kpi-loss").textContent = summary?.train_loss != null ? Number(summary.train_loss).toFixed(3) : "--";
    document.getElementById("kpi-loss-sub").textContent = summary?.policy_loss != null ? `pol ${Number(summary.policy_loss).toFixed(3)} / val ${Number(summary.value_loss).toFixed(3)}` : "--";
    document.getElementById("kpi-captures").textContent = summary?.avg_captures != null ? `${Number(summary.avg_captures).toFixed(2)} 次/局` : "--";
    document.getElementById("kpi-chain").textContent = `最高连击: ${summary?.max_chain_seen ?? "--"}`;
  }

  let latestChartMetrics = [];

  function renderCharts(metrics) {
    latestChartMetrics = metrics;
    document.getElementById("chart-tooltip").classList.add("hidden");
    const iters = metrics.map(m => m.iteration);
    renderSvgChart("chart-elo", [
      { label: "估算 Elo", color: "#34d399", unit: "分", data: metrics.map(m => m.elo_estimate) },
      { label: "对启发式得分率", color: "#60a5fa", axis: "right", unit: "%", data: metrics.map(m => Number.isFinite(m.vs_heur_score) ? m.vs_heur_score * 100 : null) },
      { label: "对历史最佳得分率", color: "#fbbf24", axis: "right", unit: "%", dash: "6 3", data: metrics.map(m => Number.isFinite(m.vs_best_score) ? m.vs_best_score * 100 : null) },
    ], iters, {
      leftAxis: { label: "估算 Elo（分）", color: "#34d399" },
      rightAxis: { label: "得分率（%）", min: 0, max: 100 },
    });

    renderSvgChart("chart-loss", [
      { label: "总损失 Total", color: "#f472b6", unit: "", decimals: 4, data: metrics.map(m => m.train_loss) },
      { label: "策略损失 Policy", color: "#818cf8", unit: "", decimals: 4, data: metrics.map(m => m.policy_loss) },
      { label: "价值损失 Value", color: "#2dd4bf", unit: "", decimals: 4, data: metrics.map(m => m.value_loss) },
    ], iters, { leftAxis: { label: "损失值（无量纲）", min: 0 } });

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

  function renderKomiTables(openingKomi, komiStats) {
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

    const totalG = komiStats?.total_games || 0;
    document.getElementById("term-total-tag").textContent = `累计 ${totalG} 局`;
    const tc = komiStats?.term_counts || {};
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

    const ebody = document.querySelector("#empirical-komi-table tbody");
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
    const validRate = n => Number.isInteger(n) && n >= 0 && n <= 1000;
    return Array.from({ length }, (_, i) => {
      const entry = analysis[i];
      if (i >= (game.moves || []).length || !Array.isArray(entry) || !validRate(entry[0])) return null;
      const candidates = (Array.isArray(entry[1]) ? entry[1] : []).filter(c =>
        Array.isArray(c) && Number.isInteger(c[0]) && c[0] >= 0 && c[0] < game.n ** 2 + 20 &&
        Number.isInteger(c[1]) && c[1] > 0 && validRate(c[2])
      ).slice(0, 3);
      return { blackRate: entry[0], candidates };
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

  const replayPlot = { width: 360, height: 130, left: 34, right: 346, top: 28, bottom: 108 };
  const replaySeries = [
    { side: "黑方", color: "#60a5fa", dash: "none", rate: s => s.blackRate },
    { side: "白方", color: "#f1f5f9", dash: "4 3", rate: s => 1000 - s.blackRate },
  ];
  const replayX = i => replayPlot.left + (replayPlot.right - replayPlot.left) * i / Math.max(1, replayTimeline.length - 1);
  const replayY = rate => replayPlot.bottom - (replayPlot.bottom - replayPlot.top) * rate / 1000;

  function renderReplayCurve() {
    const el = document.getElementById("replay-winrate");
    if (!replayHasAnalysis) {
      el.textContent = "这局棋谱未记录逐步胜率";
      return;
    }
    const { width, height, left, right, top, bottom } = replayPlot;
    const last = replayTimeline.length - 1;
    const grid = [0, 500, 1000].map(rate => {
      const y = replayY(rate);
      return `<line x1="${left}" x2="${right}" y1="${y}" y2="${y}" stroke="#43526a" stroke-dasharray="${rate === 500 ? "3 3" : "none"}"/>
        <text x="${left - 4}" y="${y + 3}" text-anchor="end">${rate / 10}%</text>`;
    }).join("");
    const curves = replaySeries.map(({ side, color, dash, rate }, j) => {
      const pointFill = j ? "none" : color;
      let path = "", prev = false;
      const isolated = [];
      replayAnalysis.forEach((s, i) => {
        if (!s) { prev = false; return; }
        const x = replayX(i).toFixed(2), y = replayY(rate(s)).toFixed(2);
        path += `${prev ? "L" : "M"}${x},${y}`;
        if (!prev && !replayAnalysis[i + 1]) {
          isolated.push(`<circle cx="${x}" cy="${y}" r="${j ? 3.5 : 2}" fill="${pointFill}" stroke="${color}"/>`);
        }
        prev = true;
      });
      const legendX = left + j * 62;
      const stroke = `stroke="${color}" stroke-width="2" stroke-dasharray="${dash}"`;
      return `<line x1="${legendX}" x2="${legendX + 17}" y1="9" y2="9" ${stroke}/>
        <text x="${legendX + 22}" y="12">${side}</text>
        <path d="${path}" fill="none" ${stroke}/>${isolated.join("")}
        <circle id="winrate-dot-${j}" r="${j ? 5 : 3}" fill="${pointFill}" stroke="${color}" stroke-width="1.5"/>`;
    }).join("");
    el.innerHTML = `<svg role="img" aria-label="黑白双方估计胜率随步数变化，共用百分比纵轴" viewBox="0 0 ${width} ${height}" fill="#aab9cf" font-size="10">
      ${grid}<line id="winrate-cursor" y1="${top}" y2="${bottom}" stroke="#fbbf24" stroke-dasharray="3 3"/>${curves}
      <text x="${left}" y="124" text-anchor="middle">0</text><text x="180" y="124" text-anchor="middle">步数</text>
      <text x="${right}" y="124" text-anchor="middle">${last}</text></svg><div id="winrate-current"></div>`;
    const svg = el.querySelector("svg");
    svg.addEventListener("click", e => {
      const box = svg.getBoundingClientRect();
      if (!box.width) return;
      const px = (e.clientX - box.left) * width / box.width;
      stopAutoPlay();
      showStep(Math.round((px - left) * last / (right - left)));
    });
  }

  function updateReplayCurve(analysis) {
    if (!replayHasAnalysis) return;
    const x = replayX(currentStep);
    const cursor = document.getElementById("winrate-cursor");
    cursor.setAttribute("x1", x);
    cursor.setAttribute("x2", x);
    replaySeries.forEach(({ rate }, j) => {
      const dot = document.getElementById(`winrate-dot-${j}`);
      dot.style.display = analysis ? "" : "none";
      if (analysis) {
        dot.setAttribute("cx", x);
        dot.setAttribute("cy", replayY(rate(analysis)));
      }
    });
    const rates = analysis ? replaySeries.map(({ side, rate }) => `${side} ${replayPercent(rate(analysis))}`).join(" · ") : "暂无搜索估值";
    document.getElementById("winrate-current").textContent = `第 ${currentStep} 步 · ${rates}`;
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

    ctx.strokeStyle = "#5c4324";
    ctx.lineWidth = 1.1;
    for (let i = 0; i < n; i++) {
      const p = pad + i * cell;
      ctx.beginPath(); ctx.moveTo(pad, p); ctx.lineTo(size - pad, p); ctx.stroke();
      ctx.beginPath(); ctx.moveTo(p, pad); ctx.lineTo(p, size - pad); ctx.stroke();
    }

    ctx.fillStyle = "#5c4324";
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
    replayHasAnalysis = replayAnalysis.some(Boolean);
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

  async function refreshAll() {
    const [summary, metrics, openingKomi, komiStats, games] = await Promise.all([
      fetchJson("data/summary.json", null),
      fetchJson("data/metrics.json", []),
      fetchJson("data/opening_komi.json", []),
      fetchJson("data/komi_stats.json", null),
      fetchJson("data/games.json", []),
    ]);

    renderKpis(summary, metrics || []);
    renderCharts(metrics || []);
    renderKomiTables(openingKomi || [], komiStats);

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

  window.addEventListener("resize", () => renderCharts(latestChartMetrics));
  refreshAll();
})();
