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

  function renderSvgChart(containerId, seriesList, xValues, yMinFixed, yMaxFixed) {
    const el = document.getElementById(containerId);
    if (!xValues.length || seriesList.every(s => s.data.every(v => v == null))) {
      el.innerHTML = `<div class="empty-msg">等待更多迭代数据...</div>`;
      return;
    }

    const W = 560, H = 220, padL = 44, padR = 16, padT = 14, padB = 26;
    const plotW = W - padL - padR, plotH = H - padT - padB;

    let allVals = [];
    seriesList.forEach(s => s.data.forEach(v => { if (v != null && Number.isFinite(v)) allVals.push(v); }));
    let yMin = yMinFixed != null ? yMinFixed : Math.min(...allVals);
    let yMax = yMaxFixed != null ? yMaxFixed : Math.max(...allVals);
    if (yMax - yMin < 1e-6) { yMin -= 1; yMax += 1; }
    const padY = (yMax - yMin) * 0.08;
    if (yMinFixed == null) yMin -= padY;
    if (yMaxFixed == null) yMax += padY;

    const xToPx = (i) => padL + (xValues.length === 1 ? plotW / 2 : (i / (xValues.length - 1)) * plotW);
    const yToPx = (v, sMin, sMax) => padT + plotH - ((v - sMin) / Math.max(1e-9, sMax - sMin)) * plotH;

    let grid = "";
    for (let g = 0; g <= 4; g++) {
      const y = padT + (g / 4) * plotH;
      const val = yMax - (g / 4) * (yMax - yMin);
      grid += `<line x1="${padL}" y1="${y}" x2="${W - padR}" y2="${y}" stroke="#1f2a3d" stroke-width="1"/>`;
      grid += `<text x="${padL - 6}" y="${y + 4}" fill="#7c8da6" font-size="10" text-anchor="end">${val.toFixed(val >= 100 || val <= -100 ? 0 : 2)}</text>`;
    }

    let paths = "";
    seriesList.forEach(s => {
      const sMin = s.yMin != null ? s.yMin : yMin;
      const sMax = s.yMax != null ? s.yMax : yMax;
      let d = "";
      let pts = [];
      s.data.forEach((v, i) => {
        if (v == null || !Number.isFinite(v)) return;
        const px = xToPx(i), py = yToPx(v, sMin, sMax);
        d += (d === "" ? `M${px.toFixed(1)},${py.toFixed(1)}` : ` L${px.toFixed(1)},${py.toFixed(1)}`);
        pts.push(`<circle cx="${px.toFixed(1)}" cy="${py.toFixed(1)}" r="2.6" fill="${s.color}" />`);
      });
      if (d) {
        paths += `<path d="${d}" fill="none" stroke="${s.color}" stroke-width="2.2" stroke-linejoin="round"/>`;
        if (xValues.length <= 40) paths += pts.join("");
      }
    });

    const xLabels = [0, Math.floor((xValues.length - 1) / 2), xValues.length - 1]
      .filter((v, idx, arr) => arr.indexOf(v) === idx)
      .map(idx => `<text x="${xToPx(idx)}" y="${H - 6}" fill="#7c8da6" font-size="10" text-anchor="middle">Iter ${xValues[idx]}</text>`)
      .join("");

    el.innerHTML = `<svg viewBox="0 0 ${W} ${H}" preserveAspectRatio="none">${grid}${paths}${xLabels}</svg>`;
    const svg = el.querySelector("svg");
    const tip = document.getElementById("chart-tooltip");
    svg.addEventListener("mousemove", (e) => {
      const rect = svg.getBoundingClientRect();
      const relX = ((e.clientX - rect.left) / rect.width) * W;
      const frac = Math.max(0, Math.min(1, (relX - padL) / plotW));
      const idx = xValues.length === 1 ? 0 : Math.round(frac * (xValues.length - 1));
      const rows = seriesList.map(s => {
        const v = s.data[idx];
        return v == null ? null : `<span style="color:${s.color}">●</span> ${s.label}: <b>${typeof v === "number" ? v.toFixed(2) : v}</b>`;
      }).filter(Boolean);
      if (!rows.length) { tip.classList.add("hidden"); return; }
      tip.innerHTML = `<div><b>Iter ${xValues[idx]}</b></div>${rows.join("<br/>")}`;
      tip.style.left = `${e.clientX + 12}px`;
      tip.style.top = `${e.clientY + 12}px`;
      tip.classList.remove("hidden");
    });
    svg.addEventListener("mouseleave", () => tip.classList.add("hidden"));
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
    const cuTxt = summary?.cu_used != null ? ` · 预算 ${Number(summary.cu_used).toFixed(1)}/${Number(summary.max_cu || 48).toFixed(0)} CU` : "";
    document.getElementById("kpi-games").textContent = `累计 ${summary?.total_games ?? 0} 局${cuTxt}`;
    document.getElementById("kpi-elo").textContent = summary?.elo_estimate != null ? `${summary.elo_estimate >= 0 ? "+" : ""}${Number(summary.elo_estimate).toFixed(0)}` : "--";
    document.getElementById("kpi-heur").textContent = summary?.vs_heur_score != null ? `对启发式胜率: ${(summary.vs_heur_score * 100).toFixed(1)}%` : "对启发式胜率: 待评估";
    document.getElementById("kpi-evals").textContent = summary?.sp_evals_per_sec != null ? `${Number(summary.sp_evals_per_sec).toFixed(0)} evals/s` : "--";
    document.getElementById("kpi-gpm").textContent = summary?.sp_games_per_min != null ? `${Number(summary.sp_games_per_min).toFixed(1)} games/min` : "--";
    document.getElementById("kpi-loss").textContent = summary?.train_loss != null ? Number(summary.train_loss).toFixed(3) : "--";
    document.getElementById("kpi-loss-sub").textContent = summary?.policy_loss != null ? `pol ${Number(summary.policy_loss).toFixed(3)} / val ${Number(summary.value_loss).toFixed(3)}` : "--";
    document.getElementById("kpi-captures").textContent = summary?.avg_captures != null ? Number(summary.avg_captures).toFixed(2) : "--";
    document.getElementById("kpi-chain").textContent = `最高连击: ${summary?.max_chain_seen ?? "--"}`;
  }

  function renderCharts(metrics) {
    const iters = metrics.map(m => m.iteration);
    renderSvgChart("chart-elo", [
      { label: "Elo", color: "#34d399", data: metrics.map(m => m.elo_estimate ?? null) },
      { label: "对启发式 %", color: "#60a5fa", data: metrics.map(m => m.vs_heur_score != null ? m.vs_heur_score * 100 : null), yMin: 0, yMax: 100 },
      { label: "对历史最佳 %", color: "#fbbf24", data: metrics.map(m => m.vs_best_score != null ? m.vs_best_score * 100 : null), yMin: 0, yMax: 100 },
    ], iters);

    renderSvgChart("chart-loss", [
      { label: "Total Loss", color: "#f472b6", data: metrics.map(m => m.train_loss) },
      { label: "Policy Loss", color: "#818cf8", data: metrics.map(m => m.policy_loss) },
      { label: "Value Loss", color: "#2dd4bf", data: metrics.map(m => m.value_loss) },
    ], iters, 0, null);

    renderSvgChart("chart-perf", [
      { label: "Evals/s (×100)", color: "#38bdf8", data: metrics.map(m => m.sp_evals_per_sec / 100.0) },
      { label: "平均手数", color: "#c084fc", data: metrics.map(m => m.sp_avg_plies) },
      { label: "局均收子 (×10)", color: "#fb923c", data: metrics.map(m => (m.avg_captures ?? 0) * 10.0) },
    ], iters, 0, null);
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
          <span style="text-align:right;color:var(--muted)">${cnt} (${pct}%)</span>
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

  function drawBoard(st) {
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
  }

  function showStep(idx) {
    if (!replayTimeline.length) return;
    currentStep = Math.max(0, Math.min(replayTimeline.length - 1, idx));
    const st = replayTimeline[currentStep];
    drawBoard(st);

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

    document.querySelectorAll(".move-chip").forEach((el, i) => {
      el.classList.toggle("current", i === currentStep);
      if (i === currentStep) el.scrollIntoView({ block: "nearest", inline: "nearest" });
    });
  }

  function loadSelectedGame(idx) {
    stopAutoPlay();
    const g = allGames[idx];
    if (!g) return;
    replayTimeline = buildReplayTimeline(g);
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
      const prevLen = allGames.length;
      allGames = games;
      const sel = document.getElementById("game-select");
      sel.innerHTML = games.map((g, i) => {
        const w = g.winner === BLACK ? "黑胜" : g.winner === WHITE ? "白胜" : "和";
        const tr = TERM_LABELS[g.term_reason] || "";
        return `<option value="${i}">Iter ${g.iteration ?? "?"} · ${g.n}×${g.n} (${g.rb}:${g.rw}) · ${w} (${tr}) · 收子${g.captures} 连击${g.max_chain}</option>`;
      }).join("");
      if (prevLen === 0) {
        loadSelectedGame(games.length - 1);
        sel.value = String(games.length - 1);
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

  refreshAll();
})();
