(function () {
  "use strict";

  const CFG = Object.assign(
    {
      mode: "ws",
      modelsUrl: "/api/models",
      replaysUrl: "/api/replays",
      modelsBase: "./models/",
      dashboardUrl: "../",
      workerUrl: "./engine_worker.js",
    },
    window.STUDIO_CONFIG || {}
  );
  const IS_TOUCH = !!(window.matchMedia && window.matchMedia("(pointer: coarse)").matches);

  // ==================== Constants & Rules Engine (1:1 with game_py.py) ====================
  const BLACK = 1, WHITE = -1, EMPTY = 0;
  const PHASE_PLACE = 0, PHASE_CHOOSE_LINE = 1, PHASE_REMOVE = 2;
  const TERM_NONE = 0, TERM_WIPED_OUT = 1, TERM_RESERVE_EXHAUSTED = 2, TERM_BOARD_FULL = 3, TERM_MAX_PLIES = 4;
  const NUM_LINE_ACTIONS = 20;
  const AXES = [[0, 1], [1, 0], [1, 1], [1, -1]];
  const COLS = "ABCDEFGHIJKLMNOPQRS";

  function coordLabel(r, c) {
    return `${COLS[c]}${r + 1}`;
  }

  function lineCoordsFor(action, n, phase, lastPlace) {
    if (phase !== PHASE_CHOOSE_LINE) return null;
    const nn = n * n;
    const lineIdx = action - nn;
    if (lineIdx < 0 || lineIdx >= NUM_LINE_ACTIONS || lastPlace < 0) return null;
    const axis = Math.floor(lineIdx / 5), offset = lineIdx % 5;
    const [dr, dc] = AXES[axis];
    const r0 = Math.floor(lastPlace / n), c0 = lastPlace % n;
    const coords = [];
    for (let k = 0; k < 5; k++) {
      coords.push([r0 + (k - offset) * dr, c0 + (k - offset) * dc]);
    }
    return coords;
  }

  function actionLabel(action, n, phase, lastPlace) {
    const nn = n * n;
    if (phase === PHASE_CHOOSE_LINE && action >= nn) {
      const coords = lineCoordsFor(action, n, phase, lastPlace);
      if (coords) {
        const a = coordLabel(coords[0][0], coords[0][1]);
        const b = coordLabel(coords[4][0], coords[4][1]);
        return `选线 ${a}-${b}`;
      }
      return `选线#${action - nn}`;
    }
    const r = Math.floor(action / n), c = action % n;
    const base = coordLabel(r, c);
    return phase === PHASE_REMOVE ? `移除 ${base}` : base;
  }

  class GameState {
    constructor(n = 15, rb = 40, rw = 40) {
      this.n = n;
      this.init_rb = rb;
      this.init_rw = rw;
      this.board = new Array(n * n).fill(EMPTY);
      this.to_play = BLACK;
      this.phase = PHASE_PLACE;
      this.reserve_black = rb;
      this.reserve_white = rw;
      this.on_board_black = 0;
      this.on_board_white = 0;
      this.empty_count = n * n;
      this.last_place_idx = -1;
      this.candidate_lines_mask = 0;
      this.is_bonus_move = false;
      this.chain_length = 0;
      this.total_captures = 0;
      this.max_chain = 0;
      this.ply = 0;
      this.done = false;
      this.winner = EMPTY;
      this.term_reason = TERM_NONE;
    }

    clone() {
      const s = new GameState(this.n, this.init_rb, this.init_rw);
      s.board = this.board.slice();
      s.to_play = this.to_play;
      s.phase = this.phase;
      s.reserve_black = this.reserve_black;
      s.reserve_white = this.reserve_white;
      s.on_board_black = this.on_board_black;
      s.on_board_white = this.on_board_white;
      s.empty_count = this.empty_count;
      s.last_place_idx = this.last_place_idx;
      s.candidate_lines_mask = this.candidate_lines_mask;
      s.is_bonus_move = this.is_bonus_move;
      s.chain_length = this.chain_length;
      s.total_captures = this.total_captures;
      s.max_chain = this.max_chain;
      s.ply = this.ply;
      s.done = this.done;
      s.winner = this.winner;
      s.term_reason = this.term_reason;
      return s;
    }

    toBackend() {
      return {
        n: this.n,
        init_rb: this.init_rb,
        init_rw: this.init_rw,
        board: this.board,
        to_play: this.to_play,
        phase: this.phase,
        reserve_black: this.reserve_black,
        reserve_white: this.reserve_white,
        on_board_black: this.on_board_black,
        on_board_white: this.on_board_white,
        empty_count: this.empty_count,
        last_place_idx: this.last_place_idx,
        candidate_lines_mask: this.candidate_lines_mask,
        is_bonus_move: this.is_bonus_move,
        chain_length: this.chain_length,
        total_captures: this.total_captures,
        max_chain: this.max_chain,
        ply: this.ply,
        done: this.done,
        winner: this.winner,
        term_reason: this.term_reason,
      };
    }

    getReserve(p) { return p === BLACK ? this.reserve_black : this.reserve_white; }
    setReserve(p, v) { if (p === BLACK) this.reserve_black = v; else this.reserve_white = v; }
    getOnBoard(p) { return p === BLACK ? this.on_board_black : this.on_board_white; }
    setOnBoard(p, v) { if (p === BLACK) this.on_board_black = v; else this.on_board_white = v; }

    countDir(r, c, dr, dc, color) {
      const n = this.n, b = this.board;
      let cnt = 0, rr = r + dr, cc = c + dc;
      while (rr >= 0 && rr < n && cc >= 0 && cc < n && b[rr * n + cc] === color) {
        cnt++; rr += dr; cc += dc;
      }
      return cnt;
    }

    resolveLine(lineIdx) {
      const n = this.n, me = this.to_play, opp = -me;
      const axis = Math.floor(lineIdx / 5), offset = lineIdx % 5;
      const [dr, dc] = AXES[axis];
      const r0 = Math.floor(this.last_place_idx / n), c0 = this.last_place_idx % n;
      for (let k = 0; k < 5; k++) {
        const rr = r0 + (k - offset) * dr, cc = c0 + (k - offset) * dc;
        this.board[rr * n + cc] = EMPTY;
      }
      this.setOnBoard(me, this.getOnBoard(me) - 5);
      this.setReserve(me, this.getReserve(me) + 5);
      this.empty_count += 5;
      this.candidate_lines_mask = 0;
      this.total_captures += 1;

      if (this.getOnBoard(opp) > 0) {
        this.phase = PHASE_REMOVE;
      } else {
        const oppRes = this.getReserve(opp);
        if (oppRes > 0) this.setReserve(opp, oppRes - 1);
        if (this.getOnBoard(opp) + this.getReserve(opp) === 0) {
          this.done = true;
          this.winner = me;
          this.term_reason = TERM_WIPED_OUT;
        } else {
          this.phase = PHASE_PLACE;
          this.is_bonus_move = true;
          this.chain_length += 1;
          if (this.chain_length > this.max_chain) this.max_chain = this.chain_length;
        }
      }
    }

    legalActions() {
      if (this.done) return [];
      const nn = this.n * this.n;
      if (this.phase === PHASE_PLACE) {
        if (this.getReserve(this.to_play) <= 0) return [];
        const res = [];
        for (let i = 0; i < nn; i++) if (this.board[i] === EMPTY) res.push(i);
        return res;
      }
      if (this.phase === PHASE_CHOOSE_LINE) {
        const res = [];
        for (let i = 0; i < NUM_LINE_ACTIONS; i++) {
          if ((this.candidate_lines_mask >> i) & 1) res.push(nn + i);
        }
        return res;
      }
      if (this.phase === PHASE_REMOVE) {
        const opp = -this.to_play, res = [];
        for (let i = 0; i < nn; i++) if (this.board[i] === opp) res.push(i);
        return res;
      }
      return [];
    }

    step(action) {
      if (this.done) throw new Error("Game finished");
      const nn = this.n * this.n;
      const me = this.to_play, opp = -me;
      this.ply += 1;

      if (this.phase === PHASE_PLACE) {
        if (action < 0 || action >= nn || this.board[action] !== EMPTY) throw new Error("Invalid place");
        if (this.getReserve(me) <= 0) throw new Error("No reserve");
        this.board[action] = me;
        this.setReserve(me, this.getReserve(me) - 1);
        this.setOnBoard(me, this.getOnBoard(me) + 1);
        this.empty_count -= 1;
        this.last_place_idx = action;

        const r = Math.floor(action / this.n), c = action % this.n;
        let cmask = 0;
        for (let a = 0; a < 4; a++) {
          const [dr, dc] = AXES[a];
          const neg = this.countDir(r, c, -dr, -dc, me);
          const pos = this.countDir(r, c, dr, dc, me);
          if (neg + 1 + pos >= 5) {
            const lo = Math.max(0, 4 - pos), hi = Math.min(4, neg);
            for (let off = lo; off <= hi; off++) cmask |= (1 << (a * 5 + off));
          }
        }
        if (cmask === 0) {
          this.candidate_lines_mask = 0;
          this.to_play = opp;
          this.phase = PHASE_PLACE;
          this.is_bonus_move = false;
          this.chain_length = 0;
          if (this.getReserve(opp) + this.getOnBoard(opp) === 0) {
            this.done = true; this.winner = me; this.term_reason = TERM_WIPED_OUT;
          } else if (this.empty_count === 0) {
            this.done = true; this.term_reason = TERM_BOARD_FULL;
            this.winner = this.reserve_black > this.reserve_white ? BLACK : (this.reserve_white > this.reserve_black ? WHITE : EMPTY);
          } else if (this.getReserve(opp) === 0) {
            this.done = true; this.winner = me; this.term_reason = TERM_RESERVE_EXHAUSTED;
          }
        } else {
          this.candidate_lines_mask = cmask;
          if (popcount(maskLow32(cmask)) === 1) {
            let idx = 0;
            for (let i = 0; i < NUM_LINE_ACTIONS; i++) if ((cmask >> i) & 1) { idx = i; break; }
            this.resolveLine(idx);
          } else {
            this.phase = PHASE_CHOOSE_LINE;
          }
        }
        return;
      }

      if (this.phase === PHASE_CHOOSE_LINE) {
        const lineIdx = action - nn;
        if (lineIdx < 0 || lineIdx >= NUM_LINE_ACTIONS || !((this.candidate_lines_mask >> lineIdx) & 1)) {
          throw new Error("Invalid line choice");
        }
        this.resolveLine(lineIdx);
        return;
      }

      if (this.phase === PHASE_REMOVE) {
        if (action < 0 || action >= nn || this.board[action] !== opp) throw new Error("Invalid remove");
        this.board[action] = EMPTY;
        this.setOnBoard(opp, this.getOnBoard(opp) - 1);
        this.empty_count += 1;
        if (this.getOnBoard(opp) + this.getReserve(opp) === 0) {
          this.done = true; this.winner = me; this.term_reason = TERM_WIPED_OUT;
        } else {
          this.phase = PHASE_PLACE;
          this.is_bonus_move = true;
          this.chain_length += 1;
          if (this.chain_length > this.max_chain) this.max_chain = this.chain_length;
        }
        return;
      }
    }
  }

  function maskLow32(x) { return (x & 0x3fffff); }
  function popcount(x) { let c = 0; while (x) { c += x & 1; x >>>= 1; } return c; }

  // ==================== Global Studio State ====================
  const studio = {
    models: [],
    presets: [],
    modelById: {},
    ws: null,
    worker: null,
    wsConnected: false,
    wsRetryTimer: null,
    engineBackend: "wasm",
    adapterInfo: null,
    selfTestDiff: null,
    fallbackReason: null,
    engineReady: false,
    aiLog: [],
    reqSeq: 1,
    pendingAiReqId: null,
    pendingAiModelId: null,
    activePonderId: null,
    // Variation tree
    nodes: [],
    nodeById: new Map(),
    currentNode: null,
    // Overlays & display
    showCandidates: true,
    showPvPreview: true,
    showOwnership: true,
    showRawPolicy: false,
    showOppPolicy: false,
    showCoords: true,
    showLastMove: true,
    darkBoard: false,
    moveNumMode: "last5",
    showChartWr: true,
    showChartDiff: true,
    // Analysis & match control
    ponderEnabled: true,
    autoPlay: false,
    setupMode: false,
    setupTool: "black",
    setupBackupState: null,
    batchBusy: false,
    aiBusy: false,
    aiTimer: null,
    hoverCandidate: null, // {candidate, pv}
    hoverBoardIdx: -1,
    pendingTap: null, // {idx, nodeId, kind} touch two-tap confirmation
    // Replays & comparison/review
    replays: [],
    compareRows: [],
    compareReqId: null,
    reviewReqId: null,
    reviewPlies: [],
    reviewNodes: [],
    // Board geometry
    pad: 42,
    cell: 46,
    bubbleHit: [],
    lineHit: [],
    // Cache
    lastAnalysisNode: null,
    // UI state & throttles
    treeCollapsed: false,
    treeExpanded: false,
    treeRaf: 0,
    lastTreeKey: "",
    lastTreeLayout: null,
    lastHoverKey: "",
    lastBlockedToastTs: 0,
    resizeRaf: 0,
  };

  // ==================== Helpers ====================
  function clampInt(raw, min, max, fallback) {
    const v = Number(raw);
    if (!Number.isFinite(v)) return fallback;
    return Math.max(min, Math.min(max, Math.round(v)));
  }

  function showToast(message, level = "info", durationMs = 3400) {
    const box = $("toast-container");
    if (!box) return;
    const el = document.createElement("div");
    el.className = `toast toast-${level}`;
    el.textContent = message;
    box.appendChild(el);
    while (box.children.length > 4) box.removeChild(box.firstChild);
    setTimeout(() => {
      if (el.parentNode) el.parentNode.removeChild(el);
    }, durationMs);
  }

  function syncNewGameInputs(n, rb, rw) {
    const qn = $("quick-size"), qrb = $("quick-rb"), qrw = $("quick-rw");
    if (qn) qn.value = String(n);
    if (qrb) qrb.value = String(rb);
    if (qrw) qrw.value = String(rw);
    const mn = $("new-size"), mrb = $("new-rb"), mrw = $("new-rw");
    if (mn) mn.value = String(n);
    if (mrb) mrb.value = String(rb);
    if (mrw) mrw.value = String(rw);
  }

  function invalidatePendingAi(sendCancel = true) {
    clearTimeout(studio.aiTimer);
    studio.aiTimer = null;
    const hadPending = studio.aiBusy || studio.pendingAiReqId !== null;
    studio.pendingAiReqId = null;
    studio.pendingAiModelId = null;
    studio.aiBusy = false;
    if (sendCancel && hadPending && CFG.mode === "static") {
      wsSend({ type: "cancel_ai" });
    }
  }

  function clearReviewState() {
    if (studio.reviewReqId !== null && studio.batchBusy) {
      wsSend({ type: "cancel_job" });
      studio.batchBusy = false;
    }
    studio.reviewReqId = null;
    studio.reviewPlies = [];
    studio.reviewNodes = [];
    for (const nd of studio.nodes) {
      if (nd && nd.review) nd.review = null;
    }
    const rt = $("review-tbody"), rs = $("review-summary"), rst = $("review-status"), rpb = $("review-progress-bar");
    if (rt) rt.innerHTML = '<tr><td colspan="7" class="empty-cell">点击「开始复盘」逐手检测恶手与胜率曲线</td></tr>';
    if (rs) rs.innerHTML = "";
    if (rst) rst.textContent = "就绪";
    if (rpb) rpb.style.width = "0%";
  }

  function notifyThrottled(message, level = "warn", cooldownMs = 900) {
    const now = Date.now();
    if (now - studio.lastBlockedToastTs < cooldownMs) return;
    studio.lastBlockedToastTs = now;
    showToast(message, level, 2200);
  }

  function isHumanVsAiFrontier(node) {
    if (!node || node.state.done) return false;
    const toPlay = node.state.to_play;
    return isAiSide(toPlay) && !isAiSide(-toPlay) && node.children.length === 0;
  }

  function checkUserMoveAllowed(node, notify = true) {
    if (studio.setupMode) return false;
    if (!node || node.state.done) return false;
    if (studio.autoPlay) {
      if (notify) notifyThrottled("自动对弈进行中，请先暂停再手动落子", "warn");
      return false;
    }
    if (studio.aiBusy || studio.aiTimer !== null) {
      if (notify) notifyThrottled("AI 正在思考落子，请稍候", "warn");
      return false;
    }
    if (isHumanVsAiFrontier(node)) {
      if (notify) notifyThrottled("轮到 AI 行棋（点「走一步」触发，或将该方设为「人类」）", "warn");
      return false;
    }
    return true;
  }

  function guardNotSetupMode() {
    if (!studio.setupMode) return true;
    notifyThrottled("请先「应用并分析」或「取消」摆子模式", "warn");
    return false;
  }

  function setAutoPlayState(on) {
    studio.autoPlay = Boolean(on);
    const btn = $("btn-auto-play");
    if (btn) {
      btn.textContent = studio.autoPlay ? "暂停自动对弈" : "AI 自动对弈";
      btn.classList.toggle("active", studio.autoPlay);
      btn.classList.toggle("btn-accent", studio.autoPlay);
    }
  }

  function clearCompareState() {
    if (studio.compareReqId !== null && studio.batchBusy) {
      wsSend({ type: "cancel_job" });
      studio.batchBusy = false;
    }
    studio.compareReqId = null;
    studio.compareRows = [];
    const ct = $("compare-tbody"), cst = $("compare-status"), cpb = $("compare-progress-bar");
    if (ct) ct.innerHTML = '<tr><td colspan="6" class="empty-cell">点击「开始对比」横向评估全部 10 个模型</td></tr>';
    if (cst) cst.textContent = "等待开始";
    if (cpb) cpb.style.width = "0%";
    const cc = $("compare-chart");
    if (cc && typeof cc.getContext === "function") {
      const g = cc.getContext("2d");
      if (g) {
        g.clearRect(0, 0, cc.width, cc.height);
        g.fillStyle = "#101725";
        g.fillRect(0, 0, cc.width, cc.height);
      }
    }
  }

  function resetMatchUiOnNewTree(initialState) {
    invalidatePendingAi(true);
    clearReviewState();
    clearCompareState();
    studio.activePonderId = null;
    studio.hoverCandidate = null;
    studio.lastHoverKey = "";
    studio.pendingTap = null;
    studio.lastTreeKey = "";
    studio.lastTreeLayout = null;
    studio.aiLog = [];
    syncNewGameInputs(initialState.n, initialState.init_rb, initialState.init_rw);
  }

  // ==================== DOM Helpers ====================
  const $ = id => document.getElementById(id);
  const canvas = $("board-canvas");
  const ctx = canvas.getContext("2d");
  const treeCanvas = $("tree-canvas");
  const tctx = treeCanvas.getContext("2d");
  const chartCanvas = $("eval-chart");
  const cctx = chartCanvas.getContext("2d");

  // ==================== Variation Tree Management ====================
  function initTree(initialState, desc = "开局") {
    resetMatchUiOnNewTree(initialState);
    const root = {
      id: 0,
      parent: null,
      children: [],
      action: -1,
      label: "开局",
      state: initialState,
      analysis: null,
      moveNumber: 0,
      desc,
    };
    studio.nodes = [root];
    studio.nodeById = new Map([[0, root]]);
    studio.currentNode = root;
    studio.hoverCandidate = null;
    studio.pendingTap = null;
  }

  function addNodeChild(parent, action, desc = "") {
    const st = parent.state.clone();
    const moverColor = parent.state.to_play;
    const lbl = actionLabel(action, st.n, st.phase, st.last_place_idx);
    st.step(action);
    const child = {
      id: studio.nodes.length,
      parent,
      children: [],
      action,
      label: lbl,
      state: st,
      analysis: null,
      moveNumber: parent.moveNumber + 1,
      desc: desc || `${moverColor === BLACK ? "黑" : "白"} ${lbl}`,
    };
    parent.children.push(child);
    studio.nodes.push(child);
    studio.nodeById.set(child.id, child);
    return child;
  }

  function playMoveOnTree(action, opts = {}) {
    if (studio.setupMode) return;
    const cur = studio.currentNode;
    if (!cur || cur.state.done) return;
    const fromUser = opts.fromUser !== false;
    if (fromUser && !checkUserMoveAllowed(cur, true)) return;
    // Check legal
    const legal = cur.state.legalActions();
    if (!legal.includes(action)) return;
    if (fromUser) {
      invalidatePendingAi(true);
    }
    // Follow existing child if already explored
    let next = cur.children.find(ch => ch.action === action);
    if (!next) {
      next = addNodeChild(cur, action, opts.desc || "");
    }
    studio.currentNode = next;
    studio.hoverCandidate = null;
    studio.lastHoverKey = "";
    onPositionChanged({
      triggerAi: opts.triggerAi !== false,
      fromUser,
      skipPonder: Boolean(opts.skipPonder),
    });
  }

  function jumpToNode(node) {
    if (!node || !guardNotSetupMode()) return;
    invalidatePendingAi(true);
    studio.currentNode = node;
    studio.hoverCandidate = null;
    studio.lastHoverKey = "";
    onPositionChanged({ triggerAi: false, fromUser: false });
  }

  function undoMove() {
    if (!guardNotSetupMode()) return;
    const cur = studio.currentNode;
    if (!cur || !cur.parent) return;
    const aiPending = studio.aiBusy || studio.aiTimer !== null;
    let target = cur.parent;
    // In live Human-vs-AI play, undo past AI's reply back to the human's last turn
    if (
      !studio.autoPlay &&
      !aiPending &&
      isAiSide(target.state.to_play) &&
      !isAiSide(-target.state.to_play) &&
      target.parent &&
      !isAiSide(target.parent.state.to_play)
    ) {
      target = target.parent;
    }
    jumpToNode(target);
  }

  function navigateStep(delta) {
    const cur = studio.currentNode;
    if (!cur) return;
    if (delta < 0 && cur.parent) {
      jumpToNode(cur.parent);
    } else if (delta > 0 && cur.children.length > 0) {
      jumpToNode(cur.children[0]);
    }
  }

  function navigateSibling(dir) {
    const cur = studio.currentNode;
    if (!cur || !cur.parent || cur.parent.children.length <= 1) return;
    const sibs = cur.parent.children;
    const idx = sibs.indexOf(cur);
    const nextIdx = (idx + dir + sibs.length) % sibs.length;
    jumpToNode(sibs[nextIdx]);
  }

  function getMainLineNodes() {
    const line = [];
    let cur = studio.nodes[0];
    while (cur) {
      line.push(cur);
      cur = cur.children.length > 0 ? cur.children[0] : null;
    }
    return line;
  }

  function getCurrentPath() {
    const path = [];
    let cur = studio.currentNode;
    while (cur) { path.unshift(cur); cur = cur.parent; }
    return path;
  }

  // ==================== Transport (Local WS or Static Worker) ====================
  function setEnginePill() {
    const pill = $("ws-pill");
    if (!pill) return;
    if (CFG.mode === "static" && studio.engineReady) {
      const label = studio.engineBackend === "webgpu" ? "WebGPU 就绪" : "WASM 就绪";
      pill.textContent = label;
      pill.className = "pill pill-ok";
    }
  }

  function connectWs() {
    if (CFG.mode === "static") {
      const pill = $("ws-pill");
      pill.textContent = "初始化引擎...";
      pill.className = "pill pill-warn";
      try {
        const worker = new Worker(CFG.workerUrl);
        studio.worker = worker;
        studio.wsConnected = true;
        worker.onmessage = ev => {
          try {
            handleWsMessage(ev.data);
          } catch (err) {
            console.error("Worker msg error", err);
          }
        };
        worker.onerror = err => {
          studio.wsConnected = false;
          invalidatePendingAi(false);
          studio.batchBusy = false;
          pill.textContent = "引擎异常";
          pill.className = "pill pill-err";
          showToast("浏览器引擎发生异常，请刷新页面重试", "err");
          console.error("Worker error", err);
        };
        worker.postMessage({
          type: "init",
          models: studio.models,
          modelsBase: CFG.modelsBase,
        });
      } catch (err) {
        studio.wsConnected = false;
        pill.textContent = "Worker 启动失败";
        pill.className = "pill pill-err";
        console.error("Worker init error", err);
      }
      return;
    }

    const proto = location.protocol === "https:" ? "wss:" : "ws:";
    const ws = new WebSocket(`${proto}//${location.host}/ws`);
    studio.ws = ws;

    ws.onopen = () => {
      studio.wsConnected = true;
      const pill = $("ws-pill");
      pill.textContent = "已连接";
      pill.className = "pill pill-ok";
      if (studio.ponderEnabled) startPondering();
    };
    ws.onclose = () => {
      studio.wsConnected = false;
      invalidatePendingAi(false);
      studio.batchBusy = false;
      const pill = $("ws-pill");
      pill.textContent = "已断开，重连中...";
      pill.className = "pill pill-err";
      clearTimeout(studio.wsRetryTimer);
      studio.wsRetryTimer = setTimeout(connectWs, 1500);
    };
    ws.onerror = () => {};
    ws.onmessage = ev => {
      try {
        const msg = JSON.parse(ev.data);
        handleWsMessage(msg);
      } catch (err) {
        console.error("WS parse error", err);
      }
    };
  }

  function wsSend(payload) {
    if (CFG.mode === "static") {
      if (studio.worker) {
        studio.worker.postMessage(payload);
      }
      return;
    }
    if (studio.ws && studio.ws.readyState === WebSocket.OPEN) {
      studio.ws.send(JSON.stringify(payload));
    }
  }

  function startPondering() {
    if (!studio.wsConnected || !studio.currentNode || studio.setupMode) return;
    if (CFG.mode === "static" && !studio.engineReady) return;
    const st = studio.currentNode.state;
    if (st.done) {
      studio.activePonderId = null;
      wsSend({ type: "ponder_stop" });
      return;
    }
    if (studio.batchBusy || studio.aiBusy) return;
    const modelId = $("engine-select").value || "lv10";
    const maxVisits = Number($("engine-max-visits").value || 4000);
    const ponderId = studio.reqSeq++;
    studio.activePonderId = ponderId;
    wsSend({
      type: "ponder_start",
      ponder_id: ponderId,
      model_id: modelId,
      state: st.toBackend(),
      max_visits: maxVisits,
      score_utility_weight: 0.15,
    });
  }

  function stopPondering() {
    studio.activePonderId = null;
    wsSend({ type: "ponder_stop" });
  }

  function handleWsMessage(msg) {
    if (msg.type === "engine_status") {
      studio.engineBackend = msg.backend || "wasm";
      if (msg.adapter_info !== undefined) studio.adapterInfo = msg.adapter_info;
      if (msg.self_test_diff !== undefined) studio.selfTestDiff = msg.self_test_diff;
      if (msg.fallback_reason) {
        studio.fallbackReason = msg.fallback_reason;
        const prefix = msg.backend === "wasm" ? "WebGPU 自检未通过，已切换 WASM" : "WebGPU 兼容提示";
        showToast(`${prefix}: ${msg.fallback_reason}`, "warn", 6000);
      }
      if (studio.engineReady) setEnginePill();
      return;
    } else if (msg.type === "engine_ready") {
      studio.engineReady = true;
      studio.engineBackend = msg.backend || studio.engineBackend;
      if (msg.adapter_info !== undefined) studio.adapterInfo = msg.adapter_info;
      setEnginePill();
      if (studio.ponderEnabled) startPondering();
      return;
    } else if (msg.type === "model_loading") {
      const pill = $("ws-pill");
      if (pill) {
        if (msg.cached) {
          pill.textContent = `加载 ${modelShortName(msg.model_id)}...`;
        } else {
          const pct = msg.total > 0 ? Math.round((msg.loaded / msg.total) * 100) : 0;
          pill.textContent = `加载 ${modelShortName(msg.model_id)} ${pct}%`;
        }
        pill.className = "pill pill-warn";
      }
      return;
    } else if (msg.type === "ponder_update") {
      if (msg.ponder_id !== undefined && msg.ponder_id !== null && msg.ponder_id !== studio.activePonderId) {
        return;
      }
      if (msg.model_id !== $("engine-select").value) return;
      if (CFG.mode === "static" && studio.engineReady) setEnginePill();
      const node = studio.currentNode;
      if (node) {
        if (msg.n !== node.state.n || msg.to_play !== node.state.to_play || msg.phase !== node.state.phase) return;
        node.analysis = msg;
      }
      renderAnalysisPanel(msg);
      drawBoard();
      drawChart();
    } else if (msg.type === "ai_move_result") {
      if (msg.req_id !== studio.pendingAiReqId) return;
      const aiModelId = studio.pendingAiModelId || $("engine-select").value;
      studio.pendingAiReqId = null;
      studio.pendingAiModelId = null;
      studio.aiBusy = false;
      if (CFG.mode === "static" && studio.engineReady) setEnginePill();
      const res = msg.result || {};
      if (res.error || res.action === undefined || res.action < 0) {
        if (res.error) showToast(`AI 走子失败: ${res.error}`, "err");
        renderAnalysisPanel(studio.currentNode && studio.currentNode.analysis);
        if (studio.ponderEnabled && !studio.autoPlay && !studio.setupMode && !studio.batchBusy && studio.currentNode && !studio.currentNode.state.done) {
          startPondering();
        }
        return;
      }
      // Attach parent's top candidates to parent node if parent lacks analysis (do NOT pollute child node!)
      const prevNode = studio.currentNode;
      if (prevNode && res.top_candidates && res.top_candidates.length > 0 && !prevNode.analysis) {
        prevNode.analysis = {
          model_id: aiModelId,
          to_play: prevNode.state.to_play,
          n: prevNode.state.n,
          phase: prevNode.state.phase,
          done: prevNode.state.done,
          visits: res.visits || 0,
          raw_win_black: res.winrate_black ?? 0.5,
          mcts_win_black: res.winrate_black ?? 0.5,
          pred_diff_black: res.score_diff_black ?? 0,
          pred_rem: 0,
          evals_per_sec: 0,
          candidates: res.top_candidates,
          main_pv: res.top_candidates[0].pv || [],
          main_pv_labels: res.top_candidates[0].pv_labels || [],
          raw_policy: null,
          ownership: null,
          opp_policy: null,
          has_ownership: false,
          has_opp_policy: false,
        };
      }
      // Record AI metadata on new node (skip throwaway ponder_start; decide below)
      if (prevNode) {
        studio.aiLog.push({
          ply: prevNode.moveNumber,
          model: aiModelId,
          backend: studio.engineBackend,
          action: res.action,
          label: res.label,
          visits: res.visits || 0,
          top3: (res.top_candidates || []).slice(0, 3).map(c => [c.label, c.visits, c.prior, c.winrate_black]),
        });
        if (studio.aiLog.length > 400) studio.aiLog.shift();
      }
      playMoveOnTree(res.action, {
        triggerAi: false,
        fromUser: false,
        skipPonder: true,
        desc: `${res.label} (${res.visits || 0} visits)`,
      });
      const cur = studio.currentNode;
      // Continue AI automatically for CHOOSE_LINE, REMOVE, and bonus/chain moves in Human vs AI
      const aiContinues =
        cur &&
        !cur.state.done &&
        (studio.autoPlay ||
          (cur.parent &&
            cur.state.to_play === cur.parent.state.to_play &&
            isAiSide(cur.state.to_play)));
      if (aiContinues) {
        scheduleAiIfNeeded();
      } else if (studio.ponderEnabled && !studio.autoPlay && cur && !cur.state.done) {
        startPondering();
      }
    } else if (msg.type === "compare_progress") {
      if (msg.req_id !== studio.compareReqId) return;
      studio.compareRows.push(msg.row);
      $("compare-status").textContent = `已完成 ${msg.done} / ${msg.total}`;
      $("compare-progress-bar").style.width = `${Math.round((msg.done / Math.max(1, msg.total)) * 100)}%`;
      renderCompareTableAndChart();
    } else if (msg.type === "compare_done") {
      if (msg.req_id !== studio.compareReqId) return;
      studio.batchBusy = false;
      studio.compareRows = msg.rows || studio.compareRows;
      if (msg.cancelled) {
        $("compare-status").textContent = `对比已取消 (已完成 ${studio.compareRows.length} 个模型)`;
      } else {
        $("compare-status").textContent = `对比完成 (${studio.compareRows.length} 个模型)`;
        $("compare-progress-bar").style.width = "100%";
      }
      renderCompareTableAndChart();
      if (CFG.mode === "static" && studio.engineReady) setEnginePill();
      if (studio.ponderEnabled && !studio.autoPlay) startPondering();
    } else if (msg.type === "analyze_game_progress") {
      if (msg.req_id !== studio.reviewReqId) return;
      studio.reviewPlies.push(msg.entry);
      const curIdx = studio.reviewPlies.length - 1;
      $("review-status").textContent = `复盘进度 ${msg.done} / ${msg.total} (第 ${msg.done - 1} 手)`;
      $("review-progress-bar").style.width = `${Math.round((msg.done / Math.max(1, msg.total)) * 100)}%`;
      if (curIdx > 0 && msg.entry) {
        // Compute live drop on previous row so streaming table matches final result
        const prev = studio.reviewPlies[curIdx - 1];
        if (prev && Number.isFinite(prev.win_black) && Number.isFinite(msg.entry.win_black)) {
          const prevMoverWr = prev.to_play === BLACK ? prev.win_black : (1.0 - prev.win_black);
          const curMoverWr = prev.to_play === BLACK ? msg.entry.win_black : (1.0 - msg.entry.win_black);
          const drop = Math.max(0.0, prevMoverWr - curMoverWr);
          prev.winrate_drop = Math.round(drop * 10000) / 10000;
          prev.blunder_level = drop >= 0.12 ? "blunder" : (drop >= 0.05 ? "mistake" : (drop >= 0.025 ? "inaccuracy" : "none"));
          const tbody = $("review-tbody");
          if (tbody && tbody.children && tbody.children[curIdx - 1]) {
            updateReviewRowElement(tbody.children[curIdx - 1], prev);
          }
        }
      }
      renderReviewRow(msg.entry, curIdx);
    } else if (msg.type === "analyze_game_done") {
      if (msg.req_id !== studio.reviewReqId) return;
      studio.batchBusy = false;
      studio.reviewPlies = msg.plies || studio.reviewPlies;
      if (msg.cancelled) {
        $("review-status").textContent = `复盘已取消 (已完成 ${studio.reviewPlies.length} 手)`;
      } else {
        $("review-status").textContent = `复盘完成，共 ${Math.max(0, studio.reviewPlies.length - 1)} 手`;
        $("review-progress-bar").style.width = "100%";
      }
      renderReviewTable();
      renderReviewSummary();
      // Attach review summary separately so full live node.analysis is never overwritten/corrupted
      const mainNodes = studio.reviewNodes;
      for (let i = 0; i < studio.reviewPlies.length && i < mainNodes.length; i++) {
        const entry = studio.reviewPlies[i];
        if (!studio.nodeById.has(mainNodes[i].id)) continue;
        mainNodes[i].review = {
          model_id: $("review-model").value,
          win_black: entry.win_black,
          raw_win_black: entry.raw_win_black,
          pred_diff_black: entry.pred_diff_black,
          best_label: entry.best_label,
          blunder_level: entry.blunder_level,
          winrate_drop: entry.winrate_drop,
        };
      }
      studio.lastTreeKey = "";
      drawChart();
      drawTree();
      if (CFG.mode === "static" && studio.engineReady) setEnginePill();
      if (studio.ponderEnabled && !studio.autoPlay && !studio.setupMode) startPondering();
    } else if (msg.type === "error") {
      invalidatePendingAi(false);
      studio.batchBusy = false;
      if (CFG.mode === "static" && studio.engineReady) setEnginePill();
      if (msg.scope === "ponder") {
        const metaEl = $("eval-meta");
        if (metaEl) metaEl.textContent = "分析出错，按 Space 重试";
      }
      showToast(`引擎错误: ${msg.message || "未知错误"}`, "err", 5000);
      console.error("Server error:", msg.message);
    }
  }

  // ==================== Position Change Orchestration ====================
  function onPositionChanged({ triggerAi = true, fromUser = true, skipPonder = false } = {}) {
    const node = studio.currentNode;
    if (!node) return;
    studio.pendingTap = null;
    const pvTagEl = $("pv-hover-tag");
    if (pvTagEl && !studio.hoverCandidate) pvTagEl.textContent = "";
    // Update UI immediately
    renderStatus();
    renderAnalysisPanel(node.analysis);
    drawBoard();
    drawTree();
    drawChart();
    if (studio.setupMode) return;

    const willTriggerAi =
      triggerAi &&
      !node.state.done &&
      isAiId(getSideSpec(node.state.to_play).id) &&
      (studio.autoPlay || fromUser);

    if (willTriggerAi) {
      scheduleAiIfNeeded();
      renderAnalysisPanel(node.analysis);
    } else if (!skipPonder && studio.ponderEnabled) {
      if (!studio.autoPlay || !isAiSide(node.state.to_play)) {
        startPondering();
      }
    }
  }

  function isAiId(id) {
    return id && id !== "human";
  }

  function getSideSpec(side) {
    if (side === BLACK) {
      return { id: $("black-select").value, time_ms: Number($("black-sims").value || 460) };
    }
    return { id: $("white-select").value, time_ms: Number($("white-sims").value || 460) };
  }

  function isAiSide(side) {
    return isAiId(getSideSpec(side).id);
  }

  function scheduleAiIfNeeded() {
    clearTimeout(studio.aiTimer);
    if (studio.setupMode || studio.batchBusy || studio.aiBusy) return;
    const node = studio.currentNode;
    if (!node || node.state.done) return;
    const side = node.state.to_play;
    const spec = getSideSpec(side);
    if (!isAiId(spec.id)) return;
    studio.aiTimer = setTimeout(() => {
      studio.aiTimer = null;
      requestAiMove(spec);
    }, studio.autoPlay ? 180 : 60);
  }

  function requestAiMove(spec) {
    if (!studio.wsConnected || studio.setupMode || studio.batchBusy || studio.aiBusy) return;
    const node = studio.currentNode;
    if (!node || node.state.done) return;
    studio.aiBusy = true;
    studio.pendingAiReqId = studio.reqSeq++;
    studio.pendingAiModelId = spec.id;
    stopPondering();
    renderAnalysisPanel(node.analysis);
    wsSend({
      type: "ai_move",
      req_id: studio.pendingAiReqId,
      model_id: spec.id,
      state: node.state.toBackend(),
      time_limit_ms: spec.time_ms,
      num_sims: 0,
      temperature: 0.0,
      score_utility_weight: 0.15,
      seed: 42 + node.moveNumber * 17,
    });
  }

  // ==================== UI Rendering ====================
  function renderStatus() {
    const node = studio.currentNode;
    if (!node) return;
    const st = node.state;
    const turnTxt = st.done
      ? (st.winner === BLACK ? "终局 · 黑方获胜！" : st.winner === WHITE ? "终局 · 白方获胜！" : "终局 · 和局")
      : (st.to_play === BLACK ? "黑方行棋" : "白方行棋");
    const bonusTxt = st.is_bonus_move ? ` · 奖励再落子 (连击×${st.chain_length})` : "";
    $("turn-banner").textContent = `${turnTxt}${bonusTxt}`;
    $("black-res").textContent = st.reserve_black;
    $("black-on").textContent = st.on_board_black;
    $("white-res").textContent = st.reserve_white;
    $("white-on").textContent = st.on_board_white;
    $("black-role-tag").textContent = modelShortName($("black-select").value);
    $("white-role-tag").textContent = modelShortName($("white-select").value);

    const phaseName = st.phase === PHASE_PLACE ? "落子阶段 (PHASE_PLACE)" :
      st.phase === PHASE_CHOOSE_LINE ? "选择成五连线 (PHASE_CHOOSE_LINE)" :
      "移除敌方一子 (PHASE_REMOVE)";
    $("phase-hint").textContent = phaseName;
    $("board-pos-tag").textContent = `${st.n}×${st.n} · ${st.init_rb}v${st.init_rw} · 第 ${node.moveNumber} 手`;
    const liveEl = $("board-live-status");
    if (liveEl) {
      const shortTurn = st.done
        ? (st.winner === BLACK ? "黑胜" : st.winner === WHITE ? "白胜" : "和局")
        : (st.to_play === BLACK ? "黑行" : "白行") + (st.phase === PHASE_REMOVE ? "·移除" : st.phase === PHASE_CHOOSE_LINE ? "·选线" : st.is_bonus_move ? "·连击" : "");
      liveEl.textContent = `${shortTurn} · 黑 ${st.reserve_black}(${st.on_board_black}) / 白 ${st.reserve_white}(${st.on_board_white})`;
    }
    $("eval-engine-tag").textContent = modelShortName($("engine-select").value);

    // Sync disabled states for navigation / branch buttons
    const dis = (id, flag) => { const el = $(id); if (el) el.disabled = Boolean(flag); };
    const noParent = !node.parent;
    const noChild = node.children.length === 0;
    dis("nav-first", noParent || studio.setupMode);
    dis("nav-prev", noParent || studio.setupMode);
    dis("btn-undo", noParent || studio.setupMode);
    dis("nav-next", noChild || studio.setupMode);
    dis("nav-last", noChild || studio.setupMode);
    dis("btn-promote-main", noParent || studio.setupMode || node.parent.children.indexOf(node) <= 0);
    dis("btn-del-branch", noParent || studio.setupMode);
    dis("btn-ai-step", st.done || studio.setupMode || studio.batchBusy || studio.aiBusy);
  }

  function modelShortName(id) {
    if (id === "human") return "人类";
    if (id === "heuristic") return "启发式";
    const m = studio.modelById[id];
    return m ? m.short_name : id;
  }

  function lizzieColor(winrateLoss, isBest) {
    if (isBest) return { fill: "rgba(14,165,233,0.92)", stroke: "#fde047", text: "#ffffff" };
    if (winrateLoss < 0.015) return { fill: "rgba(16,185,129,0.88)", stroke: "#a7f3d0", text: "#ffffff" };
    if (winrateLoss < 0.05) return { fill: "rgba(132,204,22,0.88)", stroke: "#d9f99d", text: "#0f172a" };
    if (winrateLoss < 0.12) return { fill: "rgba(245,158,11,0.90)", stroke: "#fde68a", text: "#0f172a" };
    return { fill: "rgba(239,68,68,0.88)", stroke: "#fecaca", text: "#ffffff" };
  }

  function formatVisits(v) {
    if (v >= 1000) return `${(v / 1000).toFixed(1)}k`;
    return String(v);
  }

  function renderAnalysisPanel(snap) {
    const node = studio.currentNode;
    const st = node ? node.state : null;
    if (!st) return;

    if (st.done) {
      const wb = st.winner === BLACK ? 1.0 : (st.winner === WHITE ? 0.0 : 0.5);
      $("eval-black-pct").textContent = `${(wb * 100).toFixed(1)}%`;
      $("eval-white-pct").textContent = `${((1 - wb) * 100).toFixed(1)}%`;
      $("winrate-bar-black").style.width = `${wb * 100}%`;
      $("eval-mcts-wr").textContent = `${(wb * 100).toFixed(1)}%`;
      $("eval-diff").textContent = `${(st.reserve_black - st.reserve_white >= 0 ? "+" : "")}${st.reserve_black - st.reserve_white}`;
      $("eval-visits").textContent = "终局";
      $("eval-meta").textContent = st.winner === BLACK ? "终局 · 黑胜" : st.winner === WHITE ? "终局 · 白胜" : "终局 · 和局";
      $("eval-main-pv").textContent = st.winner === BLACK ? "黑方获胜" : st.winner === WHITE ? "白方获胜" : "和局";
      $("cand-tbody").innerHTML = `<tr><td colspan="7" style="color:#8fa3bf;text-align:center;padding:10px;">对局已结束</td></tr>`;
      return;
    }

    if (!snap || !snap.model_id) {
      const aiThinking = studio.aiBusy || studio.aiTimer !== null;
      const rev = node ? node.review : null;
      if (rev && Number.isFinite(rev.win_black) && !aiThinking) {
        const wb = rev.win_black;
        $("eval-black-pct").textContent = `${(wb * 100).toFixed(1)}%`;
        $("eval-white-pct").textContent = `${((1 - wb) * 100).toFixed(1)}%`;
        $("winrate-bar-black").style.width = `${Math.max(0, Math.min(100, wb * 100))}%`;
        $("eval-mcts-wr").textContent = `${(wb * 100).toFixed(1)}% (复盘)`;
        const d = rev.pred_diff_black ?? 0;
        $("eval-diff").textContent = `${d >= 0 ? "+" : ""}${d.toFixed(2)}`;
        $("eval-visits").textContent = "复盘";
        $("eval-meta").textContent = `${modelShortName(rev.model_id)} · 复盘快照`;
        $("eval-main-pv").textContent = rev.best_label ? `复盘推荐: ${rev.best_label}` : "主变化: --";
        $("cand-tbody").innerHTML = `<tr><td colspan="7" class="empty-cell">复盘快照（按 Space 继续实时分析）</td></tr>`;
        return;
      }
      $("eval-black-pct").textContent = "50.0%";
      $("eval-white-pct").textContent = "50.0%";
      $("winrate-bar-black").style.width = "50%";
      $("eval-mcts-wr").textContent = "--";
      $("eval-diff").textContent = "--";
      $("eval-visits").textContent = "0";
      if (aiThinking) {
        const aiLbl = modelShortName(studio.pendingAiModelId || getSideSpec(st.to_play).id);
        $("eval-meta").textContent = `AI 落子思考中 (${aiLbl})...`;
        $("eval-main-pv").textContent = "等待 AI 落子后自动恢复实时分析";
        $("cand-tbody").innerHTML = `<tr><td colspan="7" class="empty-cell">AI (${aiLbl}) 思考落子中...</td></tr>`;
      } else {
        $("eval-meta").textContent = studio.ponderEnabled ? "等待分析..." : "已暂停分析 (Space 继续)";
        $("eval-main-pv").textContent = "主变化: --";
        $("cand-tbody").innerHTML = `<tr><td colspan="7" class="empty-cell">${studio.ponderEnabled ? "等待分析..." : "已暂停分析"}</td></tr>`;
      }
      return;
    }

    const wr = snap.mcts_win_black ?? snap.raw_win_black ?? 0.5;
    const rawWr = snap.raw_win_black ?? wr;
    const visits = snap.visits || 0;
    const isRawOnly = visits <= 1;
    $("eval-black-pct").textContent = `${(wr * 100).toFixed(1)}%`;
    $("eval-white-pct").textContent = `${((1 - wr) * 100).toFixed(1)}%`;
    $("winrate-bar-black").style.width = `${Math.max(0, Math.min(100, wr * 100))}%`;
    $("eval-mcts-wr").textContent = isRawOnly ? `${(rawWr * 100).toFixed(1)}% (裸网)` : `${(wr * 100).toFixed(1)}%`;
    const diff = snap.pred_diff_black ?? 0;
    $("eval-diff").textContent = `${diff >= 0 ? "+" : ""}${diff.toFixed(2)}`;
    $("eval-visits").textContent = visits.toLocaleString();
    $("eval-meta").textContent = `${modelShortName(snap.model_id)} · ${visits.toLocaleString()} 模拟`;
    $("eval-main-pv").textContent = `主变化: ${(snap.main_pv_labels || []).join(" → ") || "--"}`;
    if (snap.evals_per_sec) {
      $("eval-speed-pill").textContent = `${snap.evals_per_sec} evals/s`;
    }

    // Candidate table (never display unvisited 0-visit nodes once MCTS has started)
    const tbody = $("cand-tbody");
    const rawCands = snap.candidates || [];
    const cands = visits > 0 ? rawCands.filter(c => (c.visits || 0) > 0) : rawCands;
    if (!cands.length) {
      tbody.innerHTML = `<tr><td colspan="7" class="empty-cell">思考中...</td></tr>`;
      return;
    }
    tbody.innerHTML = "";
    cands.slice(0, 12).forEach((c, i) => {
      const isBest = i === 0;
      const hasVisits = (c.visits || 0) > 0;
      const col = lizzieColor(hasVisits ? c.winrate_loss : 0, isBest);
      const tr = document.createElement("tr");
      tr.className = "cand-row" + (isBest ? " best-row" : "");
      const lossPct = (c.winrate_loss * 100);
      const wrTxt = hasVisits ? `<b>${(c.winrate_black * 100).toFixed(1)}%</b>` : `<span style="color:#8fa3bf">--</span>`;
      const lossTxt = hasVisits ? `${lossPct < 0.05 ? "0.0%" : "-" + lossPct.toFixed(1) + "%"}` : "--";
      const lossCol = !hasVisits ? "#8fa3bf" : (lossPct > 5 ? "#f87171" : lossPct > 1.5 ? "#fbbf24" : "#34d399");
      const diffStr = hasVisits ? `${c.score_diff_black >= 0 ? "+" : ""}${c.score_diff_black.toFixed(1)}` : "--";
      tr.innerHTML = `
        <td>${i + 1}</td>
        <td><span class="cand-badge" style="background:${col.fill};color:${col.text}">${c.label}</span></td>
        <td>${wrTxt}</td>
        <td style="color:${lossCol}">${lossTxt}</td>
        <td>${hasVisits ? c.visits : "先验"}</td>
        <td>${(c.prior * 100).toFixed(1)}%</td>
        <td>${diffStr}</td>
      `;
      tr.addEventListener("mouseenter", () => {
        studio.hoverCandidate = c;
        $("pv-hover-tag").textContent = `预览 ${c.label}: ${c.pv_labels.join(" → ")}`;
        drawBoard();
      });
      tr.addEventListener("mouseleave", () => {
        studio.hoverCandidate = null;
        $("pv-hover-tag").textContent = "";
        drawBoard();
      });
      tr.addEventListener("click", () => {
        if (!checkUserMoveAllowed(studio.currentNode, true)) return;
        studio.hoverCandidate = null;
        studio.lastHoverKey = "";
        $("pv-hover-tag").textContent = "";
        playMoveOnTree(c.action, { fromUser: true, triggerAi: true });
      });
      tbody.appendChild(tr);
    });
  }

  // ==================== Board Geometry & Rendering ====================
  function computeGeometry(n) {
    const size = canvas.width;
    const pad = Math.max(28, Math.round(size * 0.058));
    const inner = size - pad * 2;
    const cell = inner / (n - 1);
    studio.pad = pad;
    studio.cell = cell;
    return { size, pad, inner, cell };
  }

  function boardToPixel(r, c, n) {
    const { pad, cell } = studio;
    return [pad + c * cell, pad + r * cell];
  }

  function pixelToCell(x, y, n) {
    const { pad, cell } = studio;
    const c = Math.round((x - pad) / cell);
    const r = Math.round((y - pad) / cell);
    if (r < 0 || r >= n || c < 0 || c >= n) return -1;
    const [px, py] = boardToPixel(r, c, n);
    const dist = Math.hypot(x - px, y - py);
    return dist <= cell * 0.55 ? r * n + c : -1;
  }

  function drawStone(x, y, rad, color, alpha = 1.0, label = "", highlightColor = null) {
    ctx.save();
    ctx.globalAlpha = alpha;
    if (highlightColor) {
      ctx.beginPath();
      ctx.arc(x, y, rad * 1.12, 0, Math.PI * 2);
      ctx.strokeStyle = highlightColor;
      ctx.lineWidth = 2.5;
      ctx.stroke();
    }
    const grad = ctx.createRadialGradient(x - rad * 0.32, y - rad * 0.32, rad * 0.12, x, y, rad);
    if (color === BLACK) {
      grad.addColorStop(0, "#6b7280");
      grad.addColorStop(0.45, "#1f2937");
      grad.addColorStop(1, "#030712");
    } else {
      grad.addColorStop(0, "#ffffff");
      grad.addColorStop(0.65, "#e5e7eb");
      grad.addColorStop(1, "#94a3b8");
    }
    ctx.beginPath();
    ctx.arc(x, y, rad, 0, Math.PI * 2);
    ctx.fillStyle = grad;
    ctx.fill();
    ctx.strokeStyle = color === BLACK ? "#000000" : "#64748b";
    ctx.lineWidth = 1;
    ctx.stroke();
    if (label) {
      ctx.fillStyle = color === BLACK ? "#f8fafc" : "#0f172a";
      ctx.font = `bold ${Math.max(9, Math.round(rad * 0.86))}px Segoe UI, sans-serif`;
      ctx.textAlign = "center";
      ctx.textBaseline = "middle";
      ctx.fillText(label, x, y + 0.5);
    }
    ctx.restore();
  }

  function drawBoard() {
    const node = studio.currentNode;
    if (!node) return;
    const st = node.state;
    const n = st.n;
    const { size, pad, cell } = computeGeometry(n);
    const stoneR = cell * 0.44;
    const compact = window.innerWidth <= 760;

    // Background
    if (studio.darkBoard) {
      const g = ctx.createLinearGradient(0, 0, size, size);
      g.addColorStop(0, "#1e293b");
      g.addColorStop(1, "#0f172a");
      ctx.fillStyle = g;
    } else {
      const g = ctx.createLinearGradient(0, 0, size, size);
      g.addColorStop(0, "#e1bd80");
      g.addColorStop(0.5, "#d4a762");
      g.addColorStop(1, "#c28e47");
      ctx.fillStyle = g;
    }
    ctx.fillRect(0, 0, size, size);

    // Grid lines
    ctx.strokeStyle = studio.darkBoard ? "#64748b" : "#3d2810";
    ctx.lineWidth = compact ? 2.2 : 1.4;
    for (let i = 0; i < n; i++) {
      const p = pad + i * cell;
      ctx.beginPath(); ctx.moveTo(pad, p); ctx.lineTo(size - pad, p); ctx.stroke();
      ctx.beginPath(); ctx.moveTo(p, pad); ctx.lineTo(p, size - pad); ctx.stroke();
    }
    ctx.lineWidth = compact ? 3.2 : 2.2;
    ctx.strokeRect(pad, pad, (n - 1) * cell, (n - 1) * cell);

    // Star points
    const starPts = n === 15 ? [[3, 3], [3, 11], [7, 7], [11, 3], [11, 11]] :
      n === 13 ? [[3, 3], [3, 9], [6, 6], [9, 3], [9, 9]] :
      n === 11 ? [[2, 2], [2, 8], [5, 5], [8, 2], [8, 8]] :
      n === 9 ? [[2, 2], [2, 6], [4, 4], [6, 2], [6, 6]] :
      n === 7 ? [[3, 3]] : [];
    ctx.fillStyle = studio.darkBoard ? "#94a3b8" : "#3d2810";
    const starR = compact ? 5.2 : 3.8;
    for (const [sr, sc] of starPts) {
      const [sx, sy] = boardToPixel(sr, sc, n);
      ctx.beginPath(); ctx.arc(sx, sy, starR, 0, Math.PI * 2); ctx.fill();
    }

    // Coordinates
    if (studio.showCoords) {
      ctx.fillStyle = studio.darkBoard ? "#94a3b8" : "#3d2810";
      const coordFont = compact ? 20 : 14;
      ctx.font = `bold ${coordFont}px Segoe UI, sans-serif`;
      ctx.textAlign = "center";
      ctx.textBaseline = "middle";
      for (let i = 0; i < n; i++) {
        const x = pad + i * cell;
        const y = pad + i * cell;
        ctx.fillText(COLS[i], x, 18);
        ctx.fillText(COLS[i], x, size - 16);
        ctx.fillText(String(i + 1), 16, y);
        ctx.fillText(String(i + 1), size - 16, y);
      }
    }

    // Ownership heatmap (only show overlays matching currently selected engine)
    const rawSnap = node.analysis;
    const snap = rawSnap && rawSnap.model_id === $("engine-select").value ? rawSnap : null;
    if (studio.showOwnership && snap && snap.ownership) {
      const own = snap.ownership;
      for (let r = 0; r < n; r++) {
        for (let c = 0; c < n; c++) {
          const v = own[r][c];
          const mag = Math.abs(v);
          if (mag < 0.06) continue;
          const [x, y] = boardToPixel(r, c, n);
          const sq = cell * 0.72 * mag;
          ctx.fillStyle = v > 0 ? `rgba(15, 23, 42, ${0.18 + 0.55 * mag})` : `rgba(248, 250, 252, ${0.22 + 0.65 * mag})`;
          ctx.fillRect(x - sq / 2, y - sq / 2, sq, sq);
        }
      }
    }

    // Raw policy heatmap
    if (studio.showRawPolicy && snap && snap.raw_policy) {
      const rp = snap.raw_policy;
      let mx = 0;
      for (let r = 0; r < n; r++) for (let c = 0; c < n; c++) mx = Math.max(mx, rp[r][c]);
      if (mx > 0) {
        for (let r = 0; r < n; r++) {
          for (let c = 0; c < n; c++) {
            const p = rp[r][c] / mx;
            if (p < 0.08) continue;
            const [x, y] = boardToPixel(r, c, n);
            const sq = cell * 0.65 * Math.sqrt(p);
            ctx.fillStyle = `rgba(56, 189, 248, ${0.15 + 0.55 * p})`;
            ctx.fillRect(x - sq / 2, y - sq / 2, sq, sq);
          }
        }
      }
    }

    // Opponent reply prediction heatmap
    if (studio.showOppPolicy && snap && snap.opp_policy) {
      const op = snap.opp_policy;
      let mx = 0;
      for (let r = 0; r < n; r++) for (let c = 0; c < n; c++) mx = Math.max(mx, op[r][c]);
      if (mx > 0) {
        for (let r = 0; r < n; r++) {
          for (let c = 0; c < n; c++) {
            const p = op[r][c] / mx;
            if (p < 0.08) continue;
            const [x, y] = boardToPixel(r, c, n);
            const sq = cell * 0.65 * Math.sqrt(p);
            ctx.fillStyle = `rgba(244, 114, 182, ${0.15 + 0.58 * p})`;
            ctx.fillRect(x - sq / 2, y - sq / 2, sq, sq);
          }
        }
      }
    }

    // Stones
    const path = getCurrentPath();
    const pathByCell = new Map();
    for (let i = 0; i < path.length; i++) {
      const nd = path[i];
      if (nd.parent && nd.action >= 0 && nd.action < n * n) {
        // Only record moves that placed stones (in current path, check prior board)
        const prevB = nd.parent.state.board[nd.action];
        const curB = nd.state.board[nd.action];
        if (prevB === EMPTY && curB !== EMPTY) {
          pathByCell.set(nd.action, { moveNum: nd.moveNumber, color: curB });
        }
      }
    }
    const totalMoves = node.moveNumber;
    let lastMoveHasLabel = false;
    for (let idx = 0; idx < n * n; idx++) {
      const v = st.board[idx];
      if (v === EMPTY) continue;
      const r = Math.floor(idx / n), c = idx % n;
      const [x, y] = boardToPixel(r, c, n);
      const info = pathByCell.get(idx);
      let label = "";
      if (info) {
        if (studio.moveNumMode === "all" || (studio.moveNumMode === "last5" && totalMoves - info.moveNum < 5) || (studio.moveNumMode === "last1" && info.moveNum === totalMoves)) {
          label = String(info.moveNum);
        }
      }
      if (idx === st.last_place_idx && label) lastMoveHasLabel = true;
      drawStone(x, y, stoneR, v, 1.0, label);
    }

    // Last move marker (outer rim ring when move number is shown so digit stays readable)
    if (studio.showLastMove && !studio.setupMode && st.last_place_idx >= 0 && st.last_place_idx < n * n && st.board[st.last_place_idx] !== EMPTY) {
      const lr = Math.floor(st.last_place_idx / n), lc = st.last_place_idx % n;
      const [lx, ly] = boardToPixel(lr, lc, n);
      ctx.beginPath();
      ctx.arc(lx, ly, lastMoveHasLabel ? stoneR * 1.02 : stoneR * 0.42, 0, Math.PI * 2);
      ctx.strokeStyle = "#ef4444";
      ctx.lineWidth = lastMoveHasLabel ? 2.8 : 2.6;
      ctx.stroke();
    }

    // Removable stone pulse rings (PHASE_REMOVE)
    if (!st.done && st.phase === PHASE_REMOVE && !studio.setupMode) {
      const opp = -st.to_play;
      ctx.strokeStyle = "#f97316";
      ctx.lineWidth = 2.2;
      for (let idx = 0; idx < n * n; idx++) {
        if (st.board[idx] === opp) {
          const [x, y] = boardToPixel(Math.floor(idx / n), idx % n, n);
          ctx.beginPath();
          ctx.arc(x, y, stoneR * 1.05, 0, Math.PI * 2);
          ctx.setLineDash([4, 3]);
          ctx.stroke();
          ctx.setLineDash([]);
        }
      }
    }

    // Candidate choose-line overlays (ALWAYS show legal lines from mask even before analysis arrives)
    studio.lineHit = [];
    if (!st.done && st.phase === PHASE_CHOOSE_LINE && !studio.setupMode && st.last_place_idx >= 0) {
      const nn = n * n;
      const candByAct = new Map();
      if (snap && snap.candidates) {
        for (const c of snap.candidates) {
          if (c.action >= nn) candByAct.set(c.action, c);
        }
      }
      const lineItems = [];
      for (let li = 0; li < NUM_LINE_ACTIONS; li++) {
        if (!((st.candidate_lines_mask >> li) & 1)) continue;
        const act = nn + li;
        const coords = lineCoordsFor(act, n, PHASE_CHOOSE_LINE, st.last_place_idx);
        if (!coords) continue;
        lineItems.push({ action: act, coords, cand: candByAct.get(act) || null });
      }
      lineItems.sort((a, b) => ((b.cand ? b.cand.visits : 0) - (a.cand ? a.cand.visits : 0)));
      const palette = ["#38bdf8", "#fbbf24", "#f472b6", "#34d399", "#a78bfa"];
      const badgeR = compact ? 16 : 13;
      lineItems.forEach((item, i) => {
        const coords = item.coords;
        const [x0, y0] = boardToPixel(coords[0][0], coords[0][1], n);
        const [x1, y1] = boardToPixel(coords[4][0], coords[4][1], n);
        const isPending = studio.pendingTap && studio.pendingTap.nodeId === node.id && studio.pendingTap.idx === item.action;
        ctx.save();
        ctx.strokeStyle = isPending ? "#fde047" : palette[i % palette.length];
        ctx.lineWidth = isPending ? 8 : 6;
        ctx.lineCap = "round";
        ctx.beginPath(); ctx.moveTo(x0, y0); ctx.lineTo(x1, y1); ctx.stroke();
        // Slight offset when multiple lines share the same midpoint
        const frac = lineItems.length > 1 ? (0.35 + 0.3 * (i / Math.max(1, lineItems.length - 1))) : 0.5;
        const mx = x0 + (x1 - x0) * frac, my = y0 + (y1 - y0) * frac;
        ctx.fillStyle = "#0f172a";
        ctx.strokeStyle = isPending ? "#fde047" : palette[i % palette.length];
        ctx.lineWidth = 2;
        ctx.beginPath(); ctx.arc(mx, my, badgeR, 0, Math.PI * 2); ctx.fill(); ctx.stroke();
        ctx.fillStyle = "#fff";
        ctx.font = `bold ${compact ? 11 : 10.5}px Segoe UI`;
        ctx.textAlign = "center"; ctx.textBaseline = "middle";
        const badgeTxt = (item.cand && item.cand.visits > 0) ? `${(item.cand.winrate_black * 100).toFixed(0)}%` : `#${i + 1}`;
        ctx.fillText(badgeTxt, mx, my);
        ctx.restore();
        studio.lineHit.push({ action: item.action, coords, mx, my, rad: badgeR, candidate: item.cand });
      });
    }

    // Hover PV preview
    if (studio.showPvPreview && studio.hoverCandidate && studio.hoverCandidate.pv && studio.hoverCandidate.pv.length > 0 && !studio.setupMode) {
      const pv = studio.hoverCandidate.pv;
      const sim = st.clone();
      const pvStones = [];
      const pvLines = [];
      for (let step = 0; step < pv.length; step++) {
        const act = pv[step];
        if (sim.done) break;
        const legal = sim.legalActions();
        if (!legal.includes(act)) break;
        const mover = sim.to_play;
        const phaseBefore = sim.phase;
        const lastPlaceBefore = sim.last_place_idx;
        sim.step(act);
        if (phaseBefore === PHASE_PLACE && act < n * n) {
          pvStones.push({ idx: act, color: mover, num: step + 1 });
        } else if (phaseBefore === PHASE_REMOVE && act < n * n) {
          pvStones.push({ idx: act, color: -mover, num: step + 1, remove: true });
        } else if (phaseBefore === PHASE_CHOOSE_LINE) {
          const lc = lineCoordsFor(act, n, phaseBefore, lastPlaceBefore);
          if (lc) pvLines.push(lc);
        }
      }
      for (const lc of pvLines) {
        const [x0, y0] = boardToPixel(lc[0][0], lc[0][1], n);
        const [x1, y1] = boardToPixel(lc[4][0], lc[4][1], n);
        ctx.save();
        ctx.strokeStyle = "rgba(253, 224, 71, 0.72)";
        ctx.lineWidth = 7;
        ctx.lineCap = "round";
        ctx.beginPath(); ctx.moveTo(x0, y0); ctx.lineTo(x1, y1); ctx.stroke();
        ctx.restore();
      }
      for (const ps of pvStones) {
        const [x, y] = boardToPixel(Math.floor(ps.idx / n), ps.idx % n, n);
        if (ps.remove) {
          ctx.strokeStyle = "#f87171"; ctx.lineWidth = 3;
          ctx.beginPath();
          ctx.moveTo(x - stoneR * 0.5, y - stoneR * 0.5); ctx.lineTo(x + stoneR * 0.5, y + stoneR * 0.5);
          ctx.moveTo(x + stoneR * 0.5, y - stoneR * 0.5); ctx.lineTo(x - stoneR * 0.5, y + stoneR * 0.5);
          ctx.stroke();
        } else {
          drawStone(x, y, stoneR, ps.color, 0.58, String(ps.num), ps.num === 1 ? "#fde047" : null);
        }
      }
    }

    // Pending tap marker (touch two-tap confirmation)
    if (studio.pendingTap && studio.pendingTap.nodeId === node.id && !studio.setupMode) {
      const pIdx = studio.pendingTap.idx;
      if (pIdx >= 0 && pIdx < n * n) {
        const [px, py] = boardToPixel(Math.floor(pIdx / n), pIdx % n, n);
        if (st.phase === PHASE_REMOVE) {
          ctx.save();
          ctx.beginPath();
          ctx.arc(px, py, stoneR * 1.12, 0, Math.PI * 2);
          ctx.strokeStyle = "#fbbf24";
          ctx.lineWidth = 2.5;
          ctx.stroke();
          ctx.restore();
        } else if (st.board[pIdx] === EMPTY) {
          drawStone(px, py, stoneR, st.to_play, 0.55, "");
          ctx.save();
          ctx.beginPath();
          ctx.arc(px, py, stoneR * 1.1, 0, Math.PI * 2);
          ctx.strokeStyle = "#fbbf24";
          ctx.lineWidth = 2;
          ctx.stroke();
          ctx.restore();
        }
      }
    }

    // Candidate Bubbles (LizzieYzy style — skip unvisited 0-visit nodes so no fake 50.0/0 bubbles appear)
    studio.bubbleHit = [];
    if (studio.showCandidates && snap && snap.candidates && !st.done && !studio.setupMode && st.phase !== PHASE_CHOOSE_LINE) {
      const shown = snap.candidates.filter(c => (c.visits || 0) > 0).slice(0, 10);
      shown.forEach((c, i) => {
        if (c.action < 0 || c.action >= n * n) return;
        if (st.phase === PHASE_REMOVE && st.board[c.action] !== -st.to_play) return;
        if (st.phase === PHASE_PLACE && st.board[c.action] !== EMPTY) return;
        const r = Math.floor(c.action / n), col = c.action % n;
        const [x, y] = boardToPixel(r, col, n);
        const isBest = i === 0;
        const colorSet = lizzieColor(c.winrate_loss, isBest);
        const wrPct = (c.winrate_black * 100).toFixed(1);
        const visTxt = formatVisits(c.visits);
        const rad = isBest ? stoneR * 1.0 : stoneR * 0.86;

        ctx.save();
        ctx.beginPath();
        ctx.arc(x, y, rad, 0, Math.PI * 2);
        ctx.fillStyle = colorSet.fill;
        ctx.fill();
        ctx.lineWidth = isBest ? 2.4 : 1.4;
        ctx.strokeStyle = colorSet.stroke;
        ctx.stroke();
        ctx.fillStyle = colorSet.text;
        ctx.textAlign = "center";
        ctx.textBaseline = "middle";
        const fMain = Math.max(9.0, Math.min(12.0, rad * 0.54));
        const fSub = Math.max(7.5, Math.min(9.5, rad * 0.42));
        ctx.font = `bold ${fMain.toFixed(1)}px Segoe UI, sans-serif`;
        ctx.fillText(wrPct, x, y - rad * 0.22);
        ctx.font = `${fSub.toFixed(1)}px Segoe UI, sans-serif`;
        ctx.fillText(visTxt, x, y + rad * 0.34);
        ctx.restore();

        studio.bubbleHit.push({ idx: c.action, x, y, rad, candidate: c });
      });
    }
  }

  // ==================== Winrate / Diff Chart ====================
  function drawChart() {
    const W = chartCanvas.width, H = chartCanvas.height;
    cctx.clearRect(0, 0, W, H);
    cctx.fillStyle = "#101725";
    cctx.fillRect(0, 0, W, H);

    const mainLine = getMainLineNodes();
    if (mainLine.length < 1) return;
    const onMainLine = mainLine.includes(studio.currentNode);
    const branchTag = $("chart-branch-tag");
    if (branchTag) branchTag.classList.toggle("hidden", onMainLine);
    const padL = 34, padR = 34, padT = 12, padB = 20;
    const plotW = W - padL - padR, plotH = H - padT - padB;
    const maxPly = Math.max(1, mainLine.length - 1);
    const xOf = p => padL + (p / maxPly) * plotW;
    const yWr = v => padT + (1 - v) * plotH;
    const maxDiff = Math.max(10, ...mainLine.map(nd => Math.abs((nd.state.reserve_black + nd.state.on_board_black) - (nd.state.reserve_white + nd.state.on_board_white))));
    const yDiff = v => padT + (0.5 - (v / (maxDiff * 2.2))) * plotH;

    // Grid
    cctx.strokeStyle = "rgba(148,163,184,0.18)";
    cctx.lineWidth = 1;
    for (const frac of [0, 0.5, 1]) {
      const y = padT + frac * plotH;
      cctx.beginPath(); cctx.moveTo(padL, y); cctx.lineTo(W - padR, y); cctx.stroke();
    }
    cctx.fillStyle = "#8fa3bf";
    cctx.font = "10px Segoe UI";
    cctx.textAlign = "left";
    cctx.fillText("100%", 4, padT + 9);
    cctx.fillText("50%", 8, padT + plotH / 2 + 3);
    cctx.fillText("0%", 12, padT + plotH);

    // Winrate line
    const wrPts = [];
    const diffPts = [];
    mainLine.forEach((nd, ply) => {
      const an = nd.analysis;
      const rev = nd.review;
      if (an && Number.isFinite(an.mcts_win_black)) {
        wrPts.push([xOf(ply), yWr(an.mcts_win_black)]);
      } else if (an && Number.isFinite(an.raw_win_black)) {
        wrPts.push([xOf(ply), yWr(an.raw_win_black)]);
      } else if (rev && Number.isFinite(rev.win_black)) {
        wrPts.push([xOf(ply), yWr(rev.win_black)]);
      }
      const d = (nd.state.reserve_black + nd.state.on_board_black) - (nd.state.reserve_white + nd.state.on_board_white);
      diffPts.push([xOf(ply), yDiff(d), d]);
    });

    if (studio.showChartDiff && diffPts.length > 1) {
      cctx.beginPath();
      diffPts.forEach(([x, y], i) => i === 0 ? cctx.moveTo(x, y) : cctx.lineTo(x, y));
      cctx.strokeStyle = "#fbbf24";
      cctx.lineWidth = 1.5;
      cctx.stroke();
    }
    if (studio.showChartWr && wrPts.length > 0) {
      cctx.beginPath();
      wrPts.forEach(([x, y], i) => i === 0 ? cctx.moveTo(x, y) : cctx.lineTo(x, y));
      cctx.strokeStyle = "#38bdf8";
      cctx.lineWidth = 2.2;
      cctx.stroke();
      cctx.fillStyle = "#38bdf8";
      for (const [x, y] of wrPts) {
        cctx.beginPath(); cctx.arc(x, y, 2.3, 0, Math.PI * 2); cctx.fill();
      }
    }

    // Blunder markers from review (only when review matches current main line)
    const reviewMatchesMain =
      studio.reviewNodes.length > 0 &&
      studio.reviewNodes.length === mainLine.length &&
      studio.reviewNodes.every((rn, i) => rn === mainLine[i]);
    if (reviewMatchesMain) {
      for (let ply = 0; ply < studio.reviewPlies.length && ply < mainLine.length; ply++) {
        const rp = studio.reviewPlies[ply];
        if (rp && rp.blunder_level && rp.blunder_level !== "none") {
          const markPly = Math.min(mainLine.length - 1, ply + 1);
          const x = xOf(markPly);
          cctx.fillStyle = rp.blunder_level === "blunder" ? "#ef4444" : rp.blunder_level === "mistake" ? "#f97316" : "#fbbf24";
          cctx.beginPath(); cctx.arc(x, padT + plotH - 4, 3.5, 0, Math.PI * 2); cctx.fill();
        }
      }
    }

    // Current ply line
    const curNode = studio.currentNode;
    if (curNode) {
      const curPly = curNode.moveNumber;
      const cx = xOf(Math.min(maxPly, curPly));
      cctx.strokeStyle = "#f472b6";
      cctx.lineWidth = 1.6;
      cctx.beginPath(); cctx.moveTo(cx, padT); cctx.lineTo(cx, padT + plotH); cctx.stroke();
    }
  }

  // ==================== Variation Tree Renderer (Virtualized LizzieYzy horizontal layout) ====================
  const TREE_STEP_X = 20;
  const TREE_STEP_Y = 20;
  const TREE_PAD_X = 16;
  const TREE_PAD_Y = 26;

  function computeTreeLayout() {
    const pos = new Map();
    const mainIds = new Set();
    let maxRow = 0;
    let maxDepth = 0;
    function walk(node, depth, row, isMain) {
      pos.set(node.id, { depth, row });
      if (isMain) mainIds.add(node.id);
      if (row > maxRow) maxRow = row;
      if (depth > maxDepth) maxDepth = depth;
      if (node.children.length > 0) {
        // Main continuation (children[0]) stays on the same horizontal row
        walk(node.children[0], depth + 1, row, isMain);
        for (let i = 1; i < node.children.length; i++) {
          maxRow++;
          walk(node.children[i], depth + 1, maxRow, false);
        }
      }
    }
    if (studio.nodes.length > 0) walk(studio.nodes[0], 0, 0, true);
    return { pos, mainIds, rows: maxRow + 1, maxDepth };
  }

  function drawTree(scrollOnly = false) {
    const tag = $("tree-count-tag");
    if (tag) tag.textContent = `${studio.nodes.length} 节点`;
    if (studio.treeCollapsed) return;

    const wrap = $("tree-wrap") || treeCanvas.parentElement;
    const sizer = $("tree-sizer");
    const curNode = studio.currentNode;
    const viewW = wrap && wrap.clientWidth > 20 ? Math.max(180, wrap.clientWidth - 2) : 340;
    const viewH = wrap && wrap.clientHeight > 20 ? Math.max(80, wrap.clientHeight - 2) : 120;

    const layoutKey = `${studio.nodes.length}:${studio.reviewPlies.length}`;
    let layout = studio.lastTreeLayout;
    if (!scrollOnly || !layout || layout.key !== layoutKey) {
      layout = computeTreeLayout();
      layout.key = layoutKey;
      studio.lastTreeLayout = layout;
    }
    const { pos, mainIds, rows, maxDepth } = layout;
    const totalW = Math.max(viewW, TREE_PAD_X * 2 + (maxDepth + 1) * TREE_STEP_X);
    const totalH = Math.max(viewH, TREE_PAD_Y + 14 + rows * TREE_STEP_Y);

    if (sizer && sizer.style) {
      sizer.style.width = `${totalW}px`;
      sizer.style.height = `${totalH}px`;
    }

    const usingSizer = Boolean(sizer && sizer.style && wrap && wrap.clientWidth > 20);
    const canvasW = usingSizer ? viewW : totalW;
    const canvasH = usingSizer ? viewH : totalH;
    if (treeCanvas.width !== canvasW) treeCanvas.width = canvasW;
    if (treeCanvas.height !== canvasH) treeCanvas.height = canvasH;

    // Auto-scroll to active node only when node/tree changed (never fight user scrolling)
    const curKey = `${layoutKey}:${curNode ? curNode.id : -1}`;
    if (!scrollOnly && curNode && wrap && usingSizer && curKey !== studio.lastTreeKey) {
      const cp = pos.get(curNode.id);
      if (cp) {
        const cx = TREE_PAD_X + cp.depth * TREE_STEP_X;
        const cy = TREE_PAD_Y + cp.row * TREE_STEP_Y;
        const pad = 28;
        if (cx > wrap.scrollLeft + viewW - pad || cx < wrap.scrollLeft + pad) {
          wrap.scrollLeft = Math.max(0, Math.min(totalW - viewW, cx - viewW * 0.65));
        }
        if (cy > wrap.scrollTop + viewH - pad || cy < wrap.scrollTop + TREE_PAD_Y) {
          wrap.scrollTop = Math.max(0, Math.min(totalH - viewH, cy - viewH * 0.55));
        }
      }
    }
    studio.lastTreeKey = curKey;

    const sl = usingSizer ? (wrap.scrollLeft || 0) : 0;
    const st = usingSizer ? (wrap.scrollTop || 0) : 0;

    tctx.clearRect(0, 0, canvasW, canvasH);
    tctx.fillStyle = "#101725";
    tctx.fillRect(0, 0, canvasW, canvasH);

    // Subtle sticky top move-number tick rail (opaque strip prevents overlap when scrolled)
    tctx.save();
    tctx.translate(-sl, -st);
    const minDepthVis = Math.max(0, Math.floor((sl - TREE_PAD_X) / TREE_STEP_X) - 1);
    const maxDepthVis = Math.min(maxDepth, Math.ceil((sl + canvasW - TREE_PAD_X) / TREE_STEP_X) + 1);
    const minRowVis = Math.max(0, Math.floor((st - TREE_PAD_Y) / TREE_STEP_Y) - 1);
    const maxRowVis = Math.min(rows - 1, Math.ceil((st + canvasH - TREE_PAD_Y) / TREE_STEP_Y) + 1);

    // Elbow / horizontal edges (culled to viewport)
    for (const nd of studio.nodes) {
      const p = pos.get(nd.id);
      if (!p) continue;
      if (p.depth > maxDepthVis + 1) continue;
      const x = TREE_PAD_X + p.depth * TREE_STEP_X;
      const y = TREE_PAD_Y + p.row * TREE_STEP_Y;
      for (const ch of nd.children) {
        const cp = pos.get(ch.id);
        if (!cp) continue;
        if (cp.depth < minDepthVis || p.depth > maxDepthVis) continue;
        if (Math.max(p.row, cp.row) < minRowVis || Math.min(p.row, cp.row) > maxRowVis) continue;
        const cx = TREE_PAD_X + cp.depth * TREE_STEP_X;
        const cy = TREE_PAD_Y + cp.row * TREE_STEP_Y;
        const onMain = mainIds.has(ch.id);
        tctx.strokeStyle = onMain ? "#64748b" : "#3f5068";
        tctx.lineWidth = onMain ? 1.8 : 1.2;
        tctx.beginPath();
        tctx.moveTo(x, y);
        if (cy !== y) tctx.lineTo(x, cy);
        tctx.lineTo(cx, cy);
        tctx.stroke();
      }
    }

    // Nodes (culled to viewport)
    for (const nd of studio.nodes) {
      const p = pos.get(nd.id);
      if (!p) continue;
      if (p.depth < minDepthVis || p.depth > maxDepthVis || p.row < minRowVis || p.row > maxRowVis) continue;
      const x = TREE_PAD_X + p.depth * TREE_STEP_X;
      const y = TREE_PAD_Y + p.row * TREE_STEP_Y;
      const isCur = nd === curNode;
      const isRoot = nd.id === 0;
      const mover = nd.parent ? nd.parent.state.to_play : BLACK;
      const isReviewNode = nd.id > 0 && studio.reviewNodes[nd.moveNumber] === nd;
      const rp = isReviewNode ? studio.reviewPlies[nd.moveNumber - 1] : null;
      const rad = isCur ? 8 : 5.5;
      tctx.beginPath();
      tctx.arc(x, y, rad, 0, Math.PI * 2);
      if (isRoot) tctx.fillStyle = "#64748b";
      else tctx.fillStyle = mover === BLACK ? "#1e293b" : "#f8fafc";
      tctx.fill();
      tctx.lineWidth = isCur ? 2.4 : 1;
      tctx.strokeStyle = isCur ? "#38bdf8" : (mover === BLACK ? "#94a3b8" : "#475569");
      tctx.stroke();

      if (isCur && nd.moveNumber > 0) {
        tctx.fillStyle = mover === BLACK ? "#f8fafc" : "#0f172a";
        tctx.font = `bold ${nd.moveNumber >= 100 ? 6.8 : 8}px Segoe UI, sans-serif`;
        tctx.textAlign = "center";
        tctx.textBaseline = "middle";
        tctx.fillText(String(nd.moveNumber), x, y + 0.5);
      }

      if (rp && rp.blunder_level && rp.blunder_level !== "none") {
        tctx.beginPath();
        tctx.arc(x, y, isCur ? 10 : 8, 0, Math.PI * 2);
        tctx.strokeStyle = rp.blunder_level === "blunder" ? "#ef4444" : rp.blunder_level === "mistake" ? "#f97316" : "#fbbf24";
        tctx.lineWidth = 1.8;
        tctx.stroke();
      }
    }

    // Draw opaque sticky ruler strip on top so scrolled nodes never collide with labels
    tctx.fillStyle = "rgba(16, 23, 37, 0.94)";
    tctx.fillRect(sl, st, canvasW, 15);
    tctx.fillStyle = "#64748b";
    tctx.font = "9.5px Consolas, Segoe UI, sans-serif";
    tctx.textAlign = "center";
    tctx.textBaseline = "top";
    for (let d = minDepthVis; d <= maxDepthVis; d++) {
      if (d % 5 === 0 || d === maxDepth) {
        const tx = TREE_PAD_X + d * TREE_STEP_X;
        if (tx >= sl + 10 && tx <= sl + canvasW - 14) {
          tctx.fillText(String(d), tx, st + 3);
        }
      }
    }
    tctx.restore();
  }

  // ==================== 10-Model Comparison Modal ====================
  function renderCompareTableAndChart() {
    const tbody = $("compare-tbody");
    tbody.innerHTML = "";
    for (const r of studio.compareRows) {
      const tr = document.createElement("tr");
      const wr = (r.mcts_win_black * 100).toFixed(1);
      const raw = (r.raw_win_black * 100).toFixed(1);
      const d = `${r.pred_diff_black >= 0 ? "+" : ""}${r.pred_diff_black.toFixed(2)}`;
      tr.innerHTML = `
        <td><b>${r.short_name}</b> <span style="color:#8fa3bf">${r.name.split(" ")[1] || ""}</span></td>
        <td>${r.elo}</td>
        <td><b style="color:#38bdf8">${wr}%</b></td>
        <td>${raw}%</td>
        <td>${d}</td>
        <td><span class="cand-badge" style="background:#0ea5e9;color:#fff">${r.top_move}</span></td>
      `;
      tbody.appendChild(tr);
    }
    const cc = $("compare-chart");
    const g = cc.getContext("2d");
    const W = cc.width, H = cc.height;
    g.clearRect(0, 0, W, H);
    g.fillStyle = "#101725";
    g.fillRect(0, 0, W, H);
    const rows = studio.compareRows;
    if (!rows.length) return;
    const padL = 42, padR = 16, padT = 22, padB = 34;
    const plotW = W - padL - padR, plotH = H - padT - padB;
    // Grid
    g.strokeStyle = "rgba(148,163,184,0.2)";
    for (const v of [0, 0.25, 0.5, 0.75, 1.0]) {
      const y = padT + (1 - v) * plotH;
      g.beginPath(); g.moveTo(padL, y); g.lineTo(W - padR, y); g.stroke();
      g.fillStyle = "#8fa3bf";
      g.font = "10px Segoe UI";
      g.textAlign = "right";
      g.fillText(`${Math.round(v * 100)}%`, padL - 4, y + 3);
    }
    const barW = plotW / Math.max(1, rows.length);
    rows.forEach((r, i) => {
      const cx = padL + (i + 0.5) * barW;
      const bw = Math.max(10, barW * 0.56);
      const h = r.mcts_win_black * plotH;
      const grad = g.createLinearGradient(0, padT + plotH - h, 0, padT + plotH);
      grad.addColorStop(0, "#38bdf8");
      grad.addColorStop(1, "#1d4ed8");
      g.fillStyle = grad;
      g.fillRect(cx - bw / 2, padT + plotH - h, bw, h);
      g.fillStyle = "#e6edf7";
      g.font = "bold 10px Segoe UI";
      g.textAlign = "center";
      g.fillText(`${(r.mcts_win_black * 100).toFixed(1)}`, cx, padT + plotH - h - 4);
      g.fillStyle = "#93c5fd";
      g.fillText(r.short_name, cx, H - 12);
    });
  }

  function startCompare() {
    if (!studio.wsConnected) {
      showToast("引擎尚未连接，请稍候", "warn");
      return;
    }
    if (CFG.mode === "static" && !studio.engineReady) {
      showToast("浏览器引擎初始化中，请稍候", "warn");
      return;
    }
    if (studio.batchBusy) {
      showToast("当前已有批量任务正在运行，请先取消或等待完成", "warn");
      return;
    }
    invalidatePendingAi(true);
    studio.batchBusy = true;
    studio.compareRows = [];
    studio.compareReqId = studio.reqSeq++;
    $("compare-tbody").innerHTML = "";
    $("compare-status").textContent = "正在依次评估 10 个模型...";
    $("compare-progress-bar").style.width = "0%";
    stopPondering();
    wsSend({
      type: "compare_models",
      req_id: studio.compareReqId,
      state: studio.currentNode.state.toBackend(),
      sims_per_model: Number($("compare-sims").value || 24),
    });
  }

  // ==================== Full Game Review Modal ====================
  function updateReviewRowElement(tr, entry) {
    const lvl = entry.blunder_level || "none";
    const lvlTxt = lvl === "blunder" ? '<span style="color:#ef4444;font-weight:700">严重恶手</span>' :
      lvl === "mistake" ? '<span style="color:#f97316;font-weight:700">失误</span>' :
      lvl === "inaccuracy" ? '<span style="color:#fbbf24">小损</span>' : '<span style="color:#34d399">正常</span>';
    tr.innerHTML = `
      <td>${entry.ply}</td>
      <td>${entry.to_play === BLACK ? "黑" : "白"}</td>
      <td><b>${entry.played_label || "-"}</b></td>
      <td>${entry.best_label || "-"}</td>
      <td>${(entry.win_black * 100).toFixed(1)}%</td>
      <td style="color:${(entry.winrate_drop || 0) >= 0.05 ? "#f87171" : "#e6edf7"}">${((entry.winrate_drop || 0) * 100).toFixed(1)}%</td>
      <td>${lvlTxt}</td>
    `;
  }

  function renderReviewRow(entry, idx) {
    const tbody = $("review-tbody");
    const tr = document.createElement("tr");
    tr.className = "cand-row";
    updateReviewRowElement(tr, entry);
    tr.addEventListener("click", () => {
      if (idx < studio.reviewNodes.length) {
        closeModals();
        jumpToNode(studio.reviewNodes[idx]);
      }
    });
    tbody.appendChild(tr);
  }

  function renderReviewTable() {
    const tbody = $("review-tbody");
    tbody.innerHTML = "";
    studio.reviewPlies.forEach((entry, idx) => renderReviewRow(entry, idx));
  }

  function renderReviewSummary() {
    let b = 0, m = 0, inc = 0;
    for (const p of studio.reviewPlies) {
      if (p.blunder_level === "blunder") b++;
      else if (p.blunder_level === "mistake") m++;
      else if (p.blunder_level === "inaccuracy") inc++;
    }
    $("review-summary").innerHTML = `
      <span class="rev-pill">总手数: <b>${Math.max(0, studio.reviewPlies.length - 1)}</b></span>
      <span class="rev-pill" style="border-color:#ef4444">严重恶手: <b style="color:#ef4444">${b}</b></span>
      <span class="rev-pill" style="border-color:#f97316">失误: <b style="color:#f97316">${m}</b></span>
      <span class="rev-pill" style="border-color:#fbbf24">小损: <b style="color:#fbbf24">${inc}</b></span>
    `;
  }

  function startReview() {
    if (!studio.wsConnected) {
      showToast("引擎尚未连接，请稍候", "warn");
      return;
    }
    if (CFG.mode === "static" && !studio.engineReady) {
      showToast("浏览器引擎初始化中，请稍候", "warn");
      return;
    }
    if (studio.batchBusy) {
      showToast("当前已有批量任务正在运行，请先取消或等待完成", "warn");
      return;
    }
    const mainLine = getMainLineNodes();
    studio.reviewNodes = mainLine;
    studio.reviewPlies = [];
    $("review-tbody").innerHTML = "";
    $("review-summary").innerHTML = "";
    $("review-progress-bar").style.width = "0%";
    if (mainLine.length <= 1) {
      $("review-status").textContent = "当前主分支没有可复盘的手数";
      return;
    }
    invalidatePendingAi(true);
    studio.batchBusy = true;
    studio.reviewReqId = studio.reqSeq++;
    $("review-status").textContent = "开始整盘复盘...";
    stopPondering();
    const root = mainLine[0];
    const moves = mainLine.slice(1).map(nd => nd.action);
    wsSend({
      type: "analyze_game",
      req_id: studio.reviewReqId,
      model_id: $("review-model").value || "lv10",
      n: root.state.n,
      rb: root.state.init_rb,
      rw: root.state.init_rw,
      moves,
      sims_per_move: Number($("review-sims").value || 64),
    });
  }

  // ==================== Board Setup Mode ====================
  function updateSetupHint() {
    const el = $("setup-hint");
    if (!el || !studio.currentNode) return;
    const st = studio.currentNode.state;
    const ob = st.board.filter(v => v === BLACK).length;
    const ow = st.board.filter(v => v === WHITE).length;
    const rbInit = clampInt($("setup-rb").value, 1, 225, st.init_rb);
    const rwInit = clampInt($("setup-rw").value, 1, 225, st.init_rw);
    const rbRem = rbInit - ob;
    const rwRem = rwInit - ow;
    const warn = (rbRem < 1 || rwRem < 1) ? " · ⚠ 某方剩余储备不足 1，应用时将自动补足到可落子" : "";
    el.textContent = `黑: 盘面 ${ob} / 剩余 ${Math.max(0, rbRem)} (初始 ${rbInit})  |  白: 盘面 ${ow} / 剩余 ${Math.max(0, rwRem)} (初始 ${rwInit})${warn}`;
  }

  function enterSetupMode() {
    if (studio.setupMode) {
      exitSetupMode();
      return;
    }
    invalidatePendingAi(true);
    clearReviewState();
    clearCompareState();
    setAutoPlayState(false);
    studio.setupMode = true;
    studio.pendingTap = null;
    studio.setupBackupState = studio.currentNode.state.clone();
    $("setup-bar").classList.remove("hidden");
    $("btn-setup-mode").classList.add("active");
    const st = studio.currentNode.state;
    $("setup-size").value = String(st.n);
    $("setup-rb").value = String(st.init_rb);
    $("setup-rw").value = String(st.init_rw);
    $("setup-toplay").value = String(st.to_play);
    stopPondering();
    updateSetupHint();
    drawBoard();
  }

  function exitSetupMode() {
    if (studio.setupBackupState && studio.currentNode) {
      studio.currentNode.state = studio.setupBackupState;
    }
    studio.setupBackupState = null;
    studio.setupMode = false;
    studio.pendingTap = null;
    $("setup-bar").classList.add("hidden");
    $("btn-setup-mode").classList.remove("active");
    renderStatus();
    drawBoard();
    if (studio.ponderEnabled && !studio.autoPlay) startPondering();
  }

  function applySetupMode() {
    const n = clampInt($("setup-size").value, 5, 19, 15);
    let rbInit = clampInt($("setup-rb").value, 1, 225, 40);
    let rwInit = clampInt($("setup-rw").value, 1, 225, 40);
    const toPlay = Number($("setup-toplay").value) === WHITE ? WHITE : BLACK;
    const oldSt = studio.currentNode.state;
    let board = oldSt.board.slice();
    if (oldSt.n !== n) {
      board = new Array(n * n).fill(EMPTY);
    }
    const ob = board.filter(v => v === BLACK).length;
    const ow = board.filter(v => v === WHITE).length;
    if (rbInit < ob + (toPlay === BLACK ? 1 : 0)) {
      rbInit = Math.min(225, Math.max(ob + (toPlay === BLACK ? 1 : 0), 1));
      showToast(`黑初始储备已自动提高至 ${rbInit}（需大于盘面黑子数）`, "warn");
    }
    if (rwInit < ow + (toPlay === WHITE ? 1 : 0)) {
      rwInit = Math.min(225, Math.max(ow + (toPlay === WHITE ? 1 : 0), 1));
      showToast(`白初始储备已自动提高至 ${rwInit}（需大于盘面白子数）`, "warn");
    }
    const ns = new GameState(n, rbInit, rwInit);
    ns.board = board;
    ns.on_board_black = ob;
    ns.on_board_white = ow;
    ns.empty_count = n * n - ob - ow;
    ns.reserve_black = Math.max(0, rbInit - ob);
    ns.reserve_white = Math.max(0, rwInit - ow);
    ns.to_play = toPlay;
    ns.phase = PHASE_PLACE;
    const lp = oldSt.n === n ? oldSt.last_place_idx : -1;
    ns.last_place_idx = (lp >= 0 && lp < n * n && board[lp] !== EMPTY) ? lp : -1;
    studio.setupBackupState = null;
    studio.setupMode = false;
    $("setup-bar").classList.add("hidden");
    $("btn-setup-mode").classList.remove("active");
    initTree(ns, "摆子局面");
    onPositionChanged({ triggerAi: false, fromUser: false });
  }

  // ==================== Loading Replays & Import/Export ====================
  // The theory reader passes only a position's move history, in the fragment.
  // Validate the entire line before changing the current tree, including actions
  // during CHOOSE_LINE, REMOVE and bonus turns.
  function loadTheoryPosition() {
    if (CFG.mode !== "static" || !location.hash.startsWith("#study=")) return;
    const invalid = () => showToast("棋理链接中的棋谱无效，已保留开局", "warn");
    if (location.hash.length > 4096) return invalid();
    const params = new URLSearchParams(location.hash.slice(1));
    const value = params.get("study");
    if (!/^\d{1,3}(?:\.\d{1,3}){2,514}$/.test(value)) return invalid();
    const [n, rb, rw, ...moves] = value.split(".").map(Number);
    if (![7, 9, 11, 13, 15].includes(n) || rb < 1 || rw < 1 || rb > 225 || rw > 225) return invalid();
    const state = new GameState(n, rb, rw);
    for (const act of moves) {
      if (state.done || !state.legalActions().includes(act)) return invalid();
      state.step(act);
    }
    loadReplayObject({ n, rb, rw, moves });
    const at = params.get("at") || "";
    const link = $("btn-theory-link");
    if (link && /^(?:lesson\/[a-z0-9]+\/\d+\/(?:all\/)?\d+|drill\/\d+)$/.test(at)) {
      link.hash = at;
      link.textContent = at.startsWith("lesson/") ? "返回棋例" : "返回练习";
    }
  }

  function loadReplayObject(g) {
    if (!g || typeof g !== "object") {
      showToast("棋谱格式无效", "err");
      return;
    }
    const n = clampInt(g.n, 5, 19, 15);
    const rb = clampInt(g.rb, 1, 225, 40);
    const rw = clampInt(g.rw, 1, 225, rb);
    setAutoPlayState(false);
    if (studio.setupMode) {
      studio.setupBackupState = null;
      studio.setupMode = false;
      $("setup-bar").classList.add("hidden");
      $("btn-setup-mode").classList.remove("active");
    }
    const st = new GameState(n, rb, rw);
    initTree(st, "载入棋谱");
    const moves = Array.isArray(g.moves) ? g.moves : [];
    const rawAnalysis = Array.isArray(g.analysis) ? g.analysis : [];
    let truncatedAt = -1;
    for (let i = 0; i < moves.length; i++) {
      const cur = studio.currentNode;
      if (cur.state.done) break;
      try {
        const act = Number(moves[i]);
        const child = addNodeChild(cur, act);
        if (i < rawAnalysis.length && Array.isArray(rawAnalysis[i]) && Number.isInteger(rawAnalysis[i][0])) {
          const rate = rawAnalysis[i][0] / 1000;
          child.analysis = {
            model_id: "replay",
            to_play: cur.state.to_play,
            n: cur.state.n,
            phase: cur.state.phase,
            done: false,
            visits: 1,
            raw_win_black: rate,
            mcts_win_black: rate,
            pred_diff_black: 0,
            pred_rem: 0,
            evals_per_sec: 0,
            candidates: [],
            main_pv: [],
            main_pv_labels: [],
            raw_policy: null,
            ownership: null,
            opp_policy: null,
            has_ownership: false,
            has_opp_policy: false,
          };
        }
        studio.currentNode = child;
      } catch (e) {
        truncatedAt = i;
        break;
      }
    }
    if (truncatedAt >= 0) {
      showToast(`棋谱在第 ${truncatedAt + 1} 手包含非法着法，已载入前 ${truncatedAt} 手`, "warn", 4500);
    } else {
      showToast(`已载入棋谱：${n}×${n} · ${rb}v${rw} · ${studio.currentNode.moveNumber} 手`, "ok", 2600);
    }
    onPositionChanged({ triggerAi: false, fromUser: false });
  }

  function exportGame() {
    const mainLine = getMainLineNodes();
    const root = mainLine[0];
    const payload = {
      n: root.state.n,
      rb: root.state.init_rb,
      rw: root.state.init_rw,
      moves: mainLine.slice(1).map(nd => nd.action),
      winner: mainLine[mainLine.length - 1].state.winner,
      meta: {
        mode: CFG.mode,
        build: CFG.build || "local",
        black: $("black-select").value,
        white: $("white-select").value,
        black_time_ms: Number($("black-sims").value || 460),
        white_time_ms: Number($("white-sims").value || 460),
        engine: $("engine-select").value,
        backend: studio.engineBackend,
        adapter: studio.adapterInfo,
        self_test_diff: studio.selfTestDiff,
        fallback_reason: studio.fallbackReason,
        ai_log: studio.aiLog.slice(-40),
      },
    };
    const blob = new Blob([JSON.stringify(payload, null, 2)], { type: "application/json" });
    const url = URL.createObjectURL(blob);
    const a = document.createElement("a");
    a.href = url;
    a.download = `capture_gomoku_game_${Date.now()}.json`;
    a.click();
    setTimeout(() => URL.revokeObjectURL(url), 1000);
  }

  // ==================== Modals & Event Wiring ====================
  function openModal(id) {
    $("modal-backdrop").classList.remove("hidden");
    document.querySelectorAll(".modal").forEach(m => m.classList.add("hidden"));
    $(id).classList.remove("hidden");
  }

  function closeModals() {
    $("modal-backdrop").classList.add("hidden");
    document.querySelectorAll(".modal").forEach(m => m.classList.add("hidden"));
  }

  function populateSelectors() {
    const bSel = $("black-select");
    const wSel = $("white-select");
    const eSel = $("engine-select");
    const rSel = $("review-model");
    const fill = (sel, defaultVal) => {
      sel.innerHTML = "";
      for (const p of studio.presets) {
        const opt = document.createElement("option");
        opt.value = p.id;
        opt.textContent = p.elo !== undefined ? `${p.name} (Elo ${Math.round(p.elo)})` : p.name;
        sel.appendChild(opt);
      }
      sel.value = defaultVal;
    };
    fill(bSel, "human");
    fill(wSel, "lv10");
    // Engine selector only neural models
    eSel.innerHTML = "";
    rSel.innerHTML = "";
    for (const m of studio.models) {
      const opt = document.createElement("option");
      opt.value = m.id;
      opt.textContent = `${m.name} · Elo ${Math.round(m.elo)}`;
      eSel.appendChild(opt);
      rSel.appendChild(opt.cloneNode(true));
    }
    eSel.value = "lv10";
    rSel.value = "lv10";
  }

  function bindEvents() {
    function startNewGameFromInputs(sizeEl, rbEl, rwEl) {
      const n = clampInt(sizeEl.value, 5, 19, 15);
      const rb = clampInt(rbEl.value, 1, 225, 40);
      const rw = clampInt(rwEl.value, 1, 225, 40);
      if (studio.setupMode) {
        studio.setupBackupState = null;
        studio.setupMode = false;
        $("setup-bar").classList.add("hidden");
        $("btn-setup-mode").classList.remove("active");
      }
      if (!isAiSide(BLACK) || !isAiSide(WHITE)) {
        setAutoPlayState(false);
      }
      initTree(new GameState(n, rb, rw), "新对局");
      closeModals();
      showToast(`已开新局：${n}×${n} · 黑 ${rb} 子 vs 白 ${rw} 子`, "ok", 2200);
      onPositionChanged({ triggerAi: true, fromUser: true });
    }

    function pickLineAt(x, y) {
      if (!studio.lineHit.length) return null;
      // Check winrate badge circles first (handles overlapping lines accurately)
      let bestBadge = null, bestBadgeD = 1e9;
      for (const lh of studio.lineHit) {
        const d = Math.hypot(x - lh.mx, y - lh.my);
        if (d <= lh.rad * 1.45 && d < bestBadgeD) {
          bestBadgeD = d;
          bestBadge = lh;
        }
      }
      if (bestBadge) return bestBadge;
      // Fall back to closest stone along any candidate line
      let bestStone = null, bestStoneD = studio.cell * 0.48;
      for (const lh of studio.lineHit) {
        for (const [rr, cc] of lh.coords) {
          const [px, py] = boardToPixel(rr, cc, studio.currentNode.state.n);
          const d = Math.hypot(x - px, y - py);
          if (d < bestStoneD) {
            bestStoneD = d;
            bestStone = lh;
          }
        }
      }
      return bestStone;
    }

    // Board mouse handling
    canvas.addEventListener("mousemove", ev => {
      const rect = canvas.getBoundingClientRect();
      const scaleX = canvas.width / rect.width, scaleY = canvas.height / rect.height;
      const x = (ev.clientX - rect.left) * scaleX;
      const y = (ev.clientY - rect.top) * scaleY;
      const node = studio.currentNode;
      if (node && !node.state.done && node.state.phase === PHASE_CHOOSE_LINE && !studio.setupMode) {
        const lh = pickLineAt(x, y);
        const key = lh && lh.candidate ? `line:${lh.action}` : "";
        if (key === studio.lastHoverKey) return;
        studio.lastHoverKey = key;
        if (lh && lh.candidate) {
          studio.hoverCandidate = lh.candidate;
          $("pv-hover-tag").textContent = `预览 ${lh.candidate.label}: ${lh.candidate.pv_labels.join(" → ")}`;
        } else {
          studio.hoverCandidate = null;
          $("pv-hover-tag").textContent = "";
        }
        drawBoard();
        return;
      }
      let found = null;
      for (const b of studio.bubbleHit) {
        if (Math.hypot(x - b.x, y - b.y) <= b.rad) { found = b; break; }
      }
      const key = found ? `bub:${found.idx}` : "";
      if (key === studio.lastHoverKey) return;
      studio.lastHoverKey = key;
      if (found) {
        studio.hoverCandidate = found.candidate;
        $("pv-hover-tag").textContent = `预览 ${found.candidate.label}: ${found.candidate.pv_labels.join(" → ")}`;
      } else {
        studio.hoverCandidate = null;
        $("pv-hover-tag").textContent = "";
      }
      drawBoard();
    });

    canvas.addEventListener("mouseleave", () => {
      if ((studio.hoverCandidate || studio.lastHoverKey) && !studio.pendingTap) {
        studio.hoverCandidate = null;
        studio.lastHoverKey = "";
        $("pv-hover-tag").textContent = "";
        drawBoard();
      }
    });

    canvas.addEventListener("click", ev => {
      const rect = canvas.getBoundingClientRect();
      const scaleX = canvas.width / rect.width, scaleY = canvas.height / rect.height;
      const x = (ev.clientX - rect.left) * scaleX;
      const y = (ev.clientY - rect.top) * scaleY;
      const node = studio.currentNode;
      const st = node.state;
      const n = st.n;

      if (studio.setupMode) {
        const idx = pixelToCell(x, y, n);
        if (idx < 0) return;
        if (studio.setupTool === "black") st.board[idx] = BLACK;
        else if (studio.setupTool === "white") st.board[idx] = WHITE;
        else st.board[idx] = EMPTY;
        st.on_board_black = st.board.filter(v => v === BLACK).length;
        st.on_board_white = st.board.filter(v => v === WHITE).length;
        st.empty_count = n * n - st.on_board_black - st.on_board_white;
        updateSetupHint();
        drawBoard();
        return;
      }

      if (!checkUserMoveAllowed(node, true)) return;

      // On touch devices / phone widths require a second tap to confirm (prevents mis-taps)
      const tapMode = IS_TOUCH || window.innerWidth <= 760;
      const samePending = id => !!(studio.pendingTap && studio.pendingTap.nodeId === node.id && studio.pendingTap.idx === id);
      const tapVerb = st.phase === PHASE_REMOVE ? "移除" : (st.phase === PHASE_CHOOSE_LINE ? "选线" : "落子");

      // Check bubble click first
      for (const b of studio.bubbleHit) {
        if (Math.hypot(x - b.x, y - b.y) <= b.rad) {
          if (tapMode) {
            if (samePending(b.idx)) {
              studio.pendingTap = null;
              studio.hoverCandidate = null;
              $("pv-hover-tag").textContent = "";
              playMoveOnTree(b.idx, { fromUser: true, triggerAi: true });
            } else {
              studio.pendingTap = { idx: b.idx, nodeId: node.id };
              studio.hoverCandidate = b.candidate;
              const pvTxt = b.candidate.pv_labels && b.candidate.pv_labels.length ? `: ${b.candidate.pv_labels.join(" → ")}` : "";
              $("pv-hover-tag").textContent = `预览 ${b.candidate.label}${pvTxt} · 再点一次${tapVerb}`;
              drawBoard();
            }
            return;
          }
          studio.hoverCandidate = null;
          $("pv-hover-tag").textContent = "";
          playMoveOnTree(b.idx, { fromUser: true, triggerAi: true });
          return;
        }
      }

      // Choose-line click (badge hit first, supports touch two-tap)
      if (!st.done && st.phase === PHASE_CHOOSE_LINE && st.last_place_idx >= 0) {
        const lh = pickLineAt(x, y);
        if (lh) {
          if (tapMode) {
            if (samePending(lh.action)) {
              studio.pendingTap = null;
              studio.hoverCandidate = null;
              $("pv-hover-tag").textContent = "";
              playMoveOnTree(lh.action, { fromUser: true, triggerAi: true });
            } else {
              studio.pendingTap = { idx: lh.action, nodeId: node.id };
              studio.hoverCandidate = lh.candidate || null;
              const lbl = actionLabel(lh.action, n, PHASE_CHOOSE_LINE, st.last_place_idx);
              $("pv-hover-tag").textContent = `已选 ${lbl} · 再点一次选线`;
              drawBoard();
            }
          } else {
            studio.hoverCandidate = null;
            $("pv-hover-tag").textContent = "";
            playMoveOnTree(lh.action, { fromUser: true, triggerAi: true });
          }
        }
        return;
      }

      // Normal cell click
      const idx = pixelToCell(x, y, n);
      if (idx >= 0) {
        if (tapMode) {
          if (samePending(idx)) {
            studio.pendingTap = null;
            studio.hoverCandidate = null;
            $("pv-hover-tag").textContent = "";
            playMoveOnTree(idx, { fromUser: true, triggerAi: true });
          } else if (!st.legalActions().includes(idx)) {
            studio.pendingTap = null;
            studio.hoverCandidate = null;
            $("pv-hover-tag").textContent = st.phase === PHASE_REMOVE ? "此处不可移除" : "此处不可落子";
            drawBoard();
          } else {
            studio.pendingTap = { idx, nodeId: node.id };
            studio.hoverCandidate = null;
            const label = actionLabel(idx, n, st.phase, st.last_place_idx);
            $("pv-hover-tag").textContent = `已选 ${label} · 再点一次${tapVerb}`;
            drawBoard();
          }
          return;
        }
        playMoveOnTree(idx, { fromUser: true, triggerAi: true });
      }
    });

    // Chart click-to-jump
    chartCanvas.addEventListener("click", ev => {
      const rect = chartCanvas.getBoundingClientRect();
      const x = (ev.clientX - rect.left) * (chartCanvas.width / rect.width);
      const mainLine = getMainLineNodes();
      if (mainLine.length <= 1) return;
      const padL = 34, padR = 34;
      const plotW = chartCanvas.width - padL - padR;
      const frac = Math.max(0, Math.min(1, (x - padL) / plotW));
      const ply = Math.round(frac * (mainLine.length - 1));
      jumpToNode(mainLine[ply]);
    });

    // Tree click-to-jump (viewport-aware virtual coords)
    function pickTreeNode(ev) {
      const rect = treeCanvas.getBoundingClientRect();
      const wrap = $("tree-wrap") || treeCanvas.parentElement;
      const sl = wrap ? (wrap.scrollLeft || 0) : 0;
      const st = wrap ? (wrap.scrollTop || 0) : 0;
      const x = (ev.clientX - rect.left) + sl;
      const y = (ev.clientY - rect.top) + st;
      const layout = studio.lastTreeLayout || computeTreeLayout();
      let best = null, bestD = 14;
      for (const nd of studio.nodes) {
        const p = layout.pos.get(nd.id);
        if (!p) continue;
        const nx = TREE_PAD_X + p.depth * TREE_STEP_X;
        const ny = TREE_PAD_Y + p.row * TREE_STEP_Y;
        const d = Math.hypot(x - nx, y - ny);
        if (d < bestD) { bestD = d; best = nd; }
      }
      return best;
    }

    treeCanvas.addEventListener("click", ev => {
      if (!guardNotSetupMode()) return;
      const best = pickTreeNode(ev);
      if (best) jumpToNode(best);
    });
    treeCanvas.addEventListener("mousemove", ev => {
      const best = pickTreeNode(ev);
      if (best) {
        treeCanvas.title = best.id === 0 ? "开局 (第 0 手)" : `第 ${best.moveNumber} 手 · ${best.desc}`;
      } else {
        treeCanvas.title = "";
      }
    });

    const treeWrapEl = $("tree-wrap");
    if (treeWrapEl && typeof treeWrapEl.addEventListener === "function") {
      treeWrapEl.addEventListener("scroll", () => {
        if (studio.treeRaf) return;
        const raf = typeof requestAnimationFrame === "function" ? requestAnimationFrame : (fn => setTimeout(fn, 16));
        studio.treeRaf = raf(() => {
          studio.treeRaf = 0;
          drawTree(true);
        });
      });
    }

    const btnTreeToggle = $("btn-tree-toggle");
    if (btnTreeToggle) {
      btnTreeToggle.onclick = () => {
        studio.treeCollapsed = !studio.treeCollapsed;
        const card = $("tree-card");
        if (card) card.classList.toggle("tree-collapsed", studio.treeCollapsed);
        btnTreeToggle.textContent = studio.treeCollapsed ? "显示" : "收起";
        if (!studio.treeCollapsed) {
          studio.lastTreeKey = "";
          drawTree();
        }
      };
    }
    const btnTreeExpand = $("btn-tree-expand");
    if (btnTreeExpand) {
      btnTreeExpand.onclick = () => {
        studio.treeExpanded = !studio.treeExpanded;
        if (studio.treeCollapsed) {
          studio.treeCollapsed = false;
          const card0 = $("tree-card");
          if (card0) card0.classList.remove("tree-collapsed");
          if (btnTreeToggle) btnTreeToggle.textContent = "收起";
        }
        const card = $("tree-card");
        if (card) card.classList.toggle("tree-expanded", studio.treeExpanded);
        btnTreeExpand.textContent = studio.treeExpanded ? "紧凑" : "展开";
        studio.lastTreeKey = "";
        drawTree();
      };
    }

    // Navigation buttons
    $("nav-first").onclick = () => jumpToNode(studio.nodes[0]);
    $("nav-prev").onclick = () => navigateStep(-1);
    $("nav-next").onclick = () => navigateStep(1);
    $("nav-last").onclick = () => {
      let cur = studio.nodes[0];
      while (cur.children.length > 0) cur = cur.children[0];
      jumpToNode(cur);
    };
    $("btn-undo").onclick = undoMove;
    $("btn-swap").onclick = () => {
      if (!guardNotSetupMode()) return;
      invalidatePendingAi(true);
      studio.pendingTap = null;
      studio.hoverCandidate = null;
      studio.lastHoverKey = "";
      const b = $("black-select").value, w = $("white-select").value;
      $("black-select").value = w;
      $("white-select").value = b;
      const bs = $("black-sims").value, ws = $("white-sims").value;
      $("black-sims").value = ws;
      $("white-sims").value = bs;
      renderStatus();
      if (studio.autoPlay) {
        scheduleAiIfNeeded();
      } else {
        if (studio.currentNode && !studio.currentNode.state.done && isAiSide(studio.currentNode.state.to_play) && !isAiSide(-studio.currentNode.state.to_play)) {
          showToast("已交换黑白 · 现在轮到 AI，点「走一步」触发", "info", 2600);
        }
        if (studio.ponderEnabled) startPondering();
      }
    };

    $("btn-auto-play").onclick = () => {
      if (!guardNotSetupMode()) return;
      studio.pendingTap = null;
      setAutoPlayState(!studio.autoPlay);
      if (studio.autoPlay) scheduleAiIfNeeded();
      else {
        invalidatePendingAi(true);
        if (studio.ponderEnabled) startPondering();
      }
    };

    $("btn-ai-step").onclick = () => {
      if (!guardNotSetupMode()) return;
      const node = studio.currentNode;
      if (!node || node.state.done || studio.batchBusy || studio.aiBusy) return;
      if (!studio.wsConnected || (CFG.mode === "static" && !studio.engineReady)) {
        showToast("引擎尚未就绪，请稍候", "warn");
        return;
      }
      clearTimeout(studio.aiTimer);
      studio.aiTimer = null;
      studio.pendingTap = null;
      studio.hoverCandidate = null;
      studio.lastHoverKey = "";
      const spec = getSideSpec(node.state.to_play);
      if (spec.id === "human") {
        spec.id = $("engine-select").value || "lv10";
      }
      requestAiMove(spec);
    };

    $("btn-ponder-toggle").onclick = () => {
      studio.ponderEnabled = !studio.ponderEnabled;
      $("btn-ponder-toggle").textContent = studio.ponderEnabled ? "思考中 (Space 暂停)" : "已暂停 (Space 继续)";
      $("btn-ponder-toggle").classList.toggle("active", studio.ponderEnabled);
      if (studio.ponderEnabled) startPondering();
      else stopPondering();
    };

    $("engine-select").onchange = () => {
      renderStatus();
      const cur = studio.currentNode;
      const curAn = cur && cur.analysis && cur.analysis.model_id === $("engine-select").value ? cur.analysis : null;
      renderAnalysisPanel(curAn);
      drawBoard();
      if (studio.ponderEnabled && !studio.autoPlay) startPondering();
    };
    $("engine-max-visits").onchange = () => { if (studio.ponderEnabled && !studio.autoPlay) startPondering(); };
    const backendSel = $("engine-backend");
    if (backendSel) {
      if (CFG.mode !== "static") {
        backendSel.disabled = true;
        backendSel.title = "本地 Python 服务模式固定使用 PyTorch CPU";
      } else {
        backendSel.onchange = () => {
          invalidatePendingAi(true);
          clearReviewState();
          clearCompareState();
          stopPondering();
          studio.pendingTap = null;
          studio.engineReady = false;
          const pill = $("ws-pill");
          if (pill) { pill.textContent = "切换后端..."; pill.className = "pill pill-warn"; }
          wsSend({ type: "set_backend", backend: backendSel.value || "auto" });
        };
      }
    }
    const onRoleChange = () => {
      invalidatePendingAi(true);
      renderStatus();
      if (studio.autoPlay) scheduleAiIfNeeded();
      else if (studio.ponderEnabled && !studio.setupMode) startPondering();
    };
    $("black-select").onchange = onRoleChange;
    $("white-select").onchange = onRoleChange;

    // Overlay toggles
    $("chk-candidates").onchange = e => { studio.showCandidates = e.target.checked; drawBoard(); };
    $("chk-pv-preview").onchange = e => { studio.showPvPreview = e.target.checked; drawBoard(); };
    $("chk-ownership").onchange = e => { studio.showOwnership = e.target.checked; drawBoard(); };
    $("chk-raw-policy").onchange = e => { studio.showRawPolicy = e.target.checked; drawBoard(); };
    $("chk-opp-policy").onchange = e => { studio.showOppPolicy = e.target.checked; drawBoard(); };
    $("chk-coords").onchange = e => { studio.showCoords = e.target.checked; drawBoard(); };
    $("chk-last-move").onchange = e => { studio.showLastMove = e.target.checked; drawBoard(); };
    $("chk-dark-board").onchange = e => { studio.darkBoard = e.target.checked; drawBoard(); };
    $("move-num-mode").onchange = e => { studio.moveNumMode = e.target.value; drawBoard(); };
    $("chk-chart-wr").onchange = e => { studio.showChartWr = e.target.checked; drawChart(); };
    $("chk-chart-diff").onchange = e => { studio.showChartDiff = e.target.checked; drawChart(); };

    // Tree branch operations
    $("btn-promote-main").onclick = () => {
      if (!guardNotSetupMode()) return;
      const cur = studio.currentNode;
      if (!cur || !cur.parent) return;
      const sibs = cur.parent.children;
      const idx = sibs.indexOf(cur);
      if (idx > 0) {
        sibs.splice(idx, 1);
        sibs.unshift(cur);
        clearReviewState();
        studio.lastTreeKey = "";
        renderStatus();
        drawTree();
        drawChart();
      }
    };
    $("btn-del-branch").onclick = () => {
      if (!guardNotSetupMode()) return;
      const cur = studio.currentNode;
      if (!cur || !cur.parent) return;
      const p = cur.parent;
      p.children = p.children.filter(ch => ch !== cur);
      // prune subtree from studio.nodes
      const toRemove = new Set();
      const stack = [cur];
      while (stack.length) {
        const x = stack.pop();
        toRemove.add(x.id);
        for (const ch of x.children) stack.push(ch);
      }
      studio.nodes = studio.nodes.filter(nd => !toRemove.has(nd.id));
      studio.nodeById = new Map(studio.nodes.map(nd => [nd.id, nd]));
      clearReviewState();
      studio.lastTreeKey = "";
      jumpToNode(p);
    };

    // Quick inline new-game / initial-stone-count config
    $("btn-quick-new").onclick = () => startNewGameFromInputs($("quick-size"), $("quick-rb"), $("quick-rw"));
    [$("quick-rb"), $("quick-rw")].forEach(inp => {
      inp.addEventListener("keydown", ev => {
        if (ev.key === "Enter") startNewGameFromInputs($("quick-size"), $("quick-rb"), $("quick-rw"));
      });
    });
    [$("new-rb"), $("new-rw")].forEach(inp => {
      inp.addEventListener("keydown", ev => {
        if (ev.key === "Enter") startNewGameFromInputs($("new-size"), $("new-rb"), $("new-rw"));
      });
    });
    document.querySelectorAll(".btn-preset").forEach(btn => {
      btn.addEventListener("click", () => {
        const [n, rb, rw] = btn.dataset.preset.split(",").map(Number);
        syncNewGameInputs(n, rb, rw);
      });
    });
    document.querySelectorAll(".btn-modal-preset").forEach(btn => {
      btn.addEventListener("click", () => {
        const [n, rb, rw] = btn.dataset.preset.split(",").map(Number);
        $("new-size").value = String(n);
        $("new-rb").value = String(rb);
        $("new-rw").value = String(rw);
      });
    });

    // Setup mode
    $("btn-setup-mode").onclick = enterSetupMode;
    $("setup-tool-black").onclick = () => setSetupTool("black");
    $("setup-tool-white").onclick = () => setSetupTool("white");
    $("setup-tool-erase").onclick = () => setSetupTool("erase");
    $("setup-size").onchange = () => {
      if (!studio.setupMode || !studio.currentNode) return;
      const n = clampInt($("setup-size").value, 5, 19, 15);
      const st = studio.currentNode.state;
      if (st.n !== n) {
        const rb = clampInt($("setup-rb").value, 1, 225, st.init_rb);
        const rw = clampInt($("setup-rw").value, 1, 225, st.init_rw);
        studio.currentNode.state = new GameState(n, rb, rw);
      }
      updateSetupHint();
      drawBoard();
    };
    $("setup-rb").oninput = updateSetupHint;
    $("setup-rw").oninput = updateSetupHint;
    $("setup-apply").onclick = applySetupMode;
    $("setup-cancel").onclick = exitSetupMode;

    // Modals
    $("btn-new-game").onclick = () => {
      const rootSt = studio.nodes[0] ? studio.nodes[0].state : studio.currentNode.state;
      $("new-size").value = String(rootSt.n);
      $("new-rb").value = String(rootSt.init_rb);
      $("new-rw").value = String(rootSt.init_rw);
      openModal("modal-new");
    };
    $("new-start-btn").onclick = () => startNewGameFromInputs($("new-size"), $("new-rb"), $("new-rw"));

    $("btn-compare").onclick = () => {
      if (!guardNotSetupMode()) return;
      openModal("modal-compare");
      renderCompareTableAndChart();
    };
    $("compare-run-btn").onclick = startCompare;
    $("compare-cancel-btn").onclick = () => {
      if (studio.compareReqId && studio.batchBusy) {
        $("compare-status").textContent = "正在取消...";
        wsSend({ type: "cancel_job" });
      }
    };

    $("btn-review").onclick = () => {
      if (!guardNotSetupMode()) return;
      openModal("modal-review");
    };
    $("review-run-btn").onclick = startReview;
    $("review-cancel-btn").onclick = () => {
      if (studio.reviewReqId && studio.batchBusy) {
        $("review-status").textContent = "正在取消...";
        wsSend({ type: "cancel_job" });
      }
    };

    $("btn-replays").onclick = async () => {
      openModal("modal-replays");
      const sel = $("replay-select");
      sel.innerHTML = `<option value="">加载棋谱列表中...</option>`;
      try {
        const resp = await fetch(CFG.replaysUrl);
        if (!resp.ok) throw new Error(`HTTP ${resp.status}`);
        const data = await resp.json();
        sel.innerHTML = "";
        let list = [];
        if (Array.isArray(data)) {
          list = data.map((g, idx) => {
            const n = g.n || 15;
            const rb = g.rb || 40;
            const rw = g.rw || 40;
            const w = g.winner || 0;
            const wLbl = w === 1 ? "黑胜" : (w === -1 ? "白胜" : "和局");
            const moves = Array.isArray(g.moves) ? g.moves : [];
            return Object.assign({}, g, {
              index: idx,
              label: `#${idx + 1} · ${n}×${n} · ${rb}v${rw} · ${wLbl} · ${moves.length}手`,
            });
          });
        } else {
          list = data.replays || [];
        }
        studio.replays = list;
        studio.replays.forEach((r, idx) => {
          const opt = document.createElement("option");
          opt.value = String(idx);
          opt.textContent = r.label;
          sel.appendChild(opt);
        });
        if (!list.length) {
          sel.innerHTML = `<option value="">无可用棋谱</option>`;
        }
      } catch (e) {
        sel.innerHTML = `<option value="">棋谱加载失败</option>`;
        showToast(`棋谱列表加载失败: ${e && e.message ? e.message : String(e)}`, "err");
      }
    };
    $("replay-load-btn").onclick = () => {
      const idx = Number($("replay-select").value);
      if (Number.isInteger(idx) && studio.replays[idx]) {
        loadReplayObject(studio.replays[idx]);
        closeModals();
      }
    };

    $("btn-shortcuts").onclick = () => openModal("modal-shortcuts");
    $("btn-export").onclick = exportGame;
    $("btn-import").onclick = () => $("import-file").click();
    $("import-file").onchange = ev => {
      const f = ev.target.files[0];
      if (!f) return;
      const reader = new FileReader();
      reader.onload = () => {
        try {
          const g = JSON.parse(String(reader.result));
          if (g && Array.isArray(g.moves)) {
            loadReplayObject(g);
          } else {
            showToast("导入失败：JSON 缺少 moves 数组", "err");
          }
        } catch (err) {
          showToast(`导入失败：无法解析 JSON (${err.message})`, "err");
          console.error(err);
        }
      };
      reader.readAsText(f);
      ev.target.value = "";
    };

    document.querySelectorAll("[data-close]").forEach(btn => { btn.onclick = closeModals; });
    $("modal-backdrop").onclick = ev => { if (ev.target === $("modal-backdrop")) closeModals(); };

    window.addEventListener("resize", () => {
      if (!studio.currentNode || studio.resizeRaf) return;
      const raf = typeof requestAnimationFrame === "function" ? requestAnimationFrame : (fn => setTimeout(fn, 16));
      studio.resizeRaf = raf(() => {
        studio.resizeRaf = 0;
        drawBoard();
        drawChart();
        drawTree();
      });
    });

    // Keyboard shortcuts (LizzieYzy style)
    window.addEventListener("keydown", ev => {
      if (ev.target && ["INPUT", "SELECT", "TEXTAREA"].includes(ev.target.tagName)) return;
      const modalOpen = !$("modal-backdrop").classList.contains("hidden");
      if (ev.key === "Escape") {
        if (modalOpen) closeModals();
        else if (studio.setupMode) exitSetupMode();
        return;
      }
      if (modalOpen) return;
      if (ev.key === "ArrowLeft") { ev.preventDefault(); navigateStep(-1); }
      else if (ev.key === "ArrowRight") { ev.preventDefault(); navigateStep(1); }
      else if (ev.key === "ArrowUp") { ev.preventDefault(); navigateSibling(-1); }
      else if (ev.key === "ArrowDown") { ev.preventDefault(); navigateSibling(1); }
      else if (ev.key === "Home") { ev.preventDefault(); jumpToNode(studio.nodes[0]); }
      else if (ev.key === "End") {
        ev.preventDefault();
        let cur = studio.nodes[0];
        while (cur.children.length > 0) cur = cur.children[0];
        jumpToNode(cur);
      } else if (ev.key === " ") {
        ev.preventDefault();
        $("btn-ponder-toggle").click();
      } else if (ev.key.toLowerCase() === "a") { $("btn-auto-play").click(); }
      else if (ev.key.toLowerCase() === "v") { $("chk-candidates").click(); }
      else if (ev.key.toLowerCase() === "o") { $("chk-ownership").click(); }
      else if (ev.key.toLowerCase() === "r") { $("btn-review").click(); }
    });
  }

  function setSetupTool(tool) {
    studio.setupTool = tool;
    $("setup-tool-black").classList.toggle("active", tool === "black");
    $("setup-tool-white").classList.toggle("active", tool === "white");
    $("setup-tool-erase").classList.toggle("active", tool === "erase");
  }

  async function boot() {
    if (CFG.mode === "static") {
      // Snappier defaults for browser ONNX play + dashboard link
      const mv = $("engine-max-visits");
      if (mv) mv.value = "800";
      const bs = $("black-sims");
      if (bs) bs.value = "460";
      const ws = $("white-sims");
      if (ws) ws.value = "460";
      const pillsBox = document.querySelector(".topbar-pills");
      if (pillsBox && !document.getElementById("btn-dashboard-link")) {
        const a = document.createElement("a");
        a.id = "btn-dashboard-link";
        a.href = CFG.dashboardUrl;
        a.className = "btn btn-sm";
        a.style.textDecoration = "none";
        a.textContent = "← 看板";
        pillsBox.insertBefore(a, pillsBox.firstChild);
        const theory = document.createElement("a");
        theory.id = "btn-theory-link";
        theory.href = new URL("theory/", a.href).href;
        theory.className = "btn btn-sm";
        theory.target = "_blank";
        theory.rel = "noopener";
        theory.textContent = "棋理研究";
        a.after(theory);
      }
    }
    const resp = await fetch(CFG.modelsUrl);
    const data = await resp.json();
    if (Array.isArray(data)) {
      studio.models = data;
      studio.presets = [
        { id: "human", name: "人类 (Human)" },
        { id: "heuristic", name: "启发式规则 (Heuristic)" },
        ...data.map(m => ({ id: m.id, name: m.name, level: m.level, elo: m.elo })),
      ];
    } else {
      studio.models = data.models || [];
      studio.presets = data.presets || [];
    }
    studio.modelById = Object.fromEntries(studio.models.map(m => [m.id, m]));
    populateSelectors();
    bindEvents();
    initTree(new GameState(15, 40, 40), "开局");
    renderStatus();
    drawBoard();
    drawTree();
    drawChart();
    loadTheoryPosition();
    connectWs();
  }

  boot().catch(err => console.error("Boot failed:", err));
})();
