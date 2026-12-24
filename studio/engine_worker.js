/* CaptureGomoku Studio Browser Engine Worker (ONNX Runtime Web: WebGPU + WASM fallback)
 * 1:1 JS port of capture_gomoku/game_py.py + capture_gomoku/analyzer.py.
 */
(function (globalScope) {
  "use strict";

  const BLACK = 1;
  const WHITE = -1;
  const EMPTY = 0;
  const PHASE_PLACE = 0;
  const PHASE_CHOOSE_LINE = 1;
  const PHASE_REMOVE = 2;
  const TERM_NONE = 0;
  const TERM_WIPED_OUT = 1;
  const TERM_RESERVE_EXHAUSTED = 2;
  const TERM_BOARD_FULL = 3;
  const TERM_MAX_PLIES = 4;
  const NUM_SPATIAL_CHANNELS = 14;
  const NUM_GLOBAL_FEATURES = 24;
  const NUM_LINE_ACTIONS = 20;
  const AXES = [
    [0, 1],
    [1, 0],
    [1, 1],
    [1, -1],
  ];
  const COLS = "ABCDEFGHIJKLMNOPQRS";

  function coordLabel(r, c) {
    return `${COLS[c]}${r + 1}`;
  }

  function lineCoordsFor(action, n, phase, lastPlaceIdx) {
    if (phase !== PHASE_CHOOSE_LINE) return null;
    const nn = n * n;
    const lineIdx = action - nn;
    if (lineIdx < 0 || lineIdx >= NUM_LINE_ACTIONS || lastPlaceIdx < 0) return null;
    const axis = Math.floor(lineIdx / 5);
    const offset = lineIdx % 5;
    const [dr, dc] = AXES[axis];
    const r0 = Math.floor(lastPlaceIdx / n);
    const c0 = lastPlaceIdx % n;
    const coords = [];
    for (let k = 0; k < 5; k++) {
      coords.push([r0 + (k - offset) * dr, c0 + (k - offset) * dc]);
    }
    return coords;
  }

  function actionLabel(action, n, phase, lastPlaceIdx) {
    const nn = n * n;
    if (phase === PHASE_CHOOSE_LINE && action >= nn) {
      const coords = lineCoordsFor(action, n, phase, lastPlaceIdx);
      if (coords) {
        return `选线 ${coordLabel(coords[0][0], coords[0][1])}-${coordLabel(coords[4][0], coords[4][1])}`;
      }
      return `选线#${action - nn}`;
    }
    const r = Math.floor(action / n);
    const c = action % n;
    const base = coordLabel(r, c);
    return phase === PHASE_REMOVE ? `移除 ${base}` : base;
  }

  function sigmoid(x) {
    if (x >= 0) {
      const z = Math.exp(-x);
      return 1.0 / (1.0 + z);
    }
    const z = Math.exp(x);
    return z / (1.0 + z);
  }

  function clamp(v, lo, hi) {
    return v < lo ? lo : v > hi ? hi : v;
  }

  // ==================== GameState (1:1 port of game_py.py) ====================
  class GameState {
    constructor(n = 15, initRb = 40, initRw = null) {
      if (initRw === null || initRw === undefined) initRw = initRb;
      this.n = n | 0;
      this.init_rb = initRb | 0;
      this.init_rw = initRw | 0;
      this.board = new Array(this.n * this.n).fill(EMPTY);
      this.to_play = BLACK;
      this.phase = PHASE_PLACE;
      this.reserve_black = this.init_rb;
      this.reserve_white = this.init_rw;
      this.on_board_black = 0;
      this.on_board_white = 0;
      this.empty_count = this.n * this.n;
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

    static fromDict(d) {
      const n = Math.max(5, Math.min(19, Math.round(Number(d.n !== undefined ? d.n : 15))));
      const rb = Math.max(1, Math.min(225, Math.round(Number(d.init_rb !== undefined ? d.init_rb : 40))));
      const rw = Math.max(1, Math.min(225, Math.round(Number(d.init_rw !== undefined ? d.init_rw : rb))));
      const s = new GameState(n, rb, rw);
      s.board = Array.from(d.board, x => Number(x));
      if (s.board.length !== n * n) {
        throw new Error(`Invalid board length ${s.board.length} for size ${n}`);
      }
      s.to_play = d.to_play !== undefined ? Number(d.to_play) : BLACK;
      s.phase = d.phase !== undefined ? Number(d.phase) : PHASE_PLACE;
      s.reserve_black = d.reserve_black !== undefined ? Number(d.reserve_black) : s.init_rb;
      s.reserve_white = d.reserve_white !== undefined ? Number(d.reserve_white) : s.init_rw;
      s.on_board_black = d.on_board_black !== undefined && d.on_board_black !== null
        ? Number(d.on_board_black) : s.board.filter(v => v === BLACK).length;
      s.on_board_white = d.on_board_white !== undefined && d.on_board_white !== null
        ? Number(d.on_board_white) : s.board.filter(v => v === WHITE).length;
      s.empty_count = d.empty_count !== undefined && d.empty_count !== null
        ? Number(d.empty_count) : s.board.filter(v => v === EMPTY).length;
      s.last_place_idx = d.last_place_idx !== undefined ? Number(d.last_place_idx) : -1;
      s.candidate_lines_mask = d.candidate_lines_mask !== undefined ? Number(d.candidate_lines_mask) : 0;
      s.is_bonus_move = Boolean(d.is_bonus_move);
      s.chain_length = d.chain_length !== undefined ? Number(d.chain_length) : 0;
      s.total_captures = d.total_captures !== undefined ? Number(d.total_captures) : 0;
      s.max_chain = d.max_chain !== undefined ? Number(d.max_chain) : 0;
      s.ply = d.ply !== undefined ? Number(d.ply) : 0;
      s.done = Boolean(d.done);
      s.winner = d.winner !== undefined ? Number(d.winner) : EMPTY;
      s.term_reason = d.term_reason !== undefined ? Number(d.term_reason) : TERM_NONE;
      return s;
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

    getReserve(player) {
      return player === BLACK ? this.reserve_black : this.reserve_white;
    }

    setReserve(player, val) {
      if (player === BLACK) this.reserve_black = val;
      else this.reserve_white = val;
    }

    getOnBoard(player) {
      return player === BLACK ? this.on_board_black : this.on_board_white;
    }

    setOnBoard(player, val) {
      if (player === BLACK) this.on_board_black = val;
      else this.on_board_white = val;
    }

    countDir(r, c, dr, dc, color) {
      const n = this.n;
      const board = this.board;
      let cnt = 0;
      let rr = r + dr;
      let cc = c + dc;
      while (rr >= 0 && rr < n && cc >= 0 && cc < n && board[rr * n + cc] === color) {
        cnt++;
        rr += dr;
        cc += dc;
      }
      return cnt;
    }

    resolveLine(lineIdx) {
      const n = this.n;
      const me = this.to_play;
      const opp = -me;
      const axis = Math.floor(lineIdx / 5);
      const offset = lineIdx % 5;
      const [dr, dc] = AXES[axis];
      const r0 = Math.floor(this.last_place_idx / n);
      const c0 = this.last_place_idx % n;

      for (let k = 0; k < 5; k++) {
        const rr = r0 + (k - offset) * dr;
        const cc = c0 + (k - offset) * dc;
        const pos = rr * n + cc;
        this.board[pos] = EMPTY;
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
      const n = this.n;
      const nn = n * n;
      if (this.phase === PHASE_PLACE) {
        if (this.getReserve(this.to_play) <= 0) return [];
        const out = [];
        for (let i = 0; i < nn; i++) {
          if (this.board[i] === EMPTY) out.push(i);
        }
        return out;
      }
      if (this.phase === PHASE_CHOOSE_LINE) {
        const mask = this.candidate_lines_mask;
        const out = [];
        for (let idx = 0; idx < NUM_LINE_ACTIONS; idx++) {
          if ((mask >> idx) & 1) out.push(nn + idx);
        }
        return out;
      }
      if (this.phase === PHASE_REMOVE) {
        const opp = -this.to_play;
        const out = [];
        for (let i = 0; i < nn; i++) {
          if (this.board[i] === opp) out.push(i);
        }
        return out;
      }
      return [];
    }

    step(action) {
      if (this.done) throw new Error("Cannot step a finished game");
      const n = this.n;
      const nn = n * n;
      const me = this.to_play;
      const opp = -me;
      this.ply += 1;

      if (this.phase === PHASE_PLACE) {
        if (action < 0 || action >= nn) throw new Error(`Invalid PLACE action ${action}`);
        if (this.board[action] !== EMPTY) throw new Error(`Cell ${action} is not empty`);
        if (this.getReserve(me) <= 0) throw new Error("No reserve stones left to place");

        this.board[action] = me;
        this.setReserve(me, this.getReserve(me) - 1);
        this.setOnBoard(me, this.getOnBoard(me) + 1);
        this.empty_count -= 1;
        this.last_place_idx = action;

        const r = Math.floor(action / n);
        const c = action % n;
        let cmask = 0;
        for (let axis = 0; axis < 4; axis++) {
          const [dr, dc] = AXES[axis];
          const neg = this.countDir(r, c, -dr, -dc, me);
          const pos = this.countDir(r, c, dr, dc, me);
          if (neg + 1 + pos >= 5) {
            const lo = Math.max(0, 4 - pos);
            const hi = Math.min(4, neg);
            for (let offset = lo; offset <= hi; offset++) {
              cmask |= 1 << (axis * 5 + offset);
            }
          }
        }

        if (cmask === 0) {
          this.candidate_lines_mask = 0;
          this.to_play = opp;
          this.phase = PHASE_PLACE;
          this.is_bonus_move = false;
          this.chain_length = 0;
          if (this.getReserve(opp) + this.getOnBoard(opp) === 0) {
            this.done = true;
            this.winner = me;
            this.term_reason = TERM_WIPED_OUT;
          } else if (this.empty_count === 0) {
            this.done = true;
            this.term_reason = TERM_BOARD_FULL;
            if (this.reserve_black > this.reserve_white) this.winner = BLACK;
            else if (this.reserve_white > this.reserve_black) this.winner = WHITE;
            else this.winner = EMPTY;
          } else if (this.getReserve(opp) === 0) {
            this.done = true;
            this.winner = me;
            this.term_reason = TERM_RESERVE_EXHAUSTED;
          }
        } else {
          this.candidate_lines_mask = cmask;
          if (popcount32(cmask) === 1) {
            const lineIdx = 31 - Math.clz32(cmask);
            this.resolveLine(lineIdx);
          } else {
            this.phase = PHASE_CHOOSE_LINE;
          }
        }
        return;
      }

      if (this.phase === PHASE_CHOOSE_LINE) {
        const lineIdx = action - nn;
        if (lineIdx < 0 || lineIdx >= NUM_LINE_ACTIONS) {
          throw new Error(`Invalid CHOOSE_LINE action ${action}`);
        }
        if (!((this.candidate_lines_mask >> lineIdx) & 1)) {
          throw new Error(`Line ${lineIdx} is not a candidate`);
        }
        this.resolveLine(lineIdx);
        return;
      }

      if (this.phase === PHASE_REMOVE) {
        if (action < 0 || action >= nn) throw new Error(`Invalid REMOVE action ${action}`);
        if (this.board[action] !== opp) throw new Error(`Cell ${action} does not contain an opponent stone`);
        this.board[action] = EMPTY;
        this.setOnBoard(opp, this.getOnBoard(opp) - 1);
        this.empty_count += 1;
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
        return;
      }

      throw new Error(`Unknown phase ${this.phase}`);
    }

    encodeFeatures() {
      const n = this.n;
      const nn = n * n;
      const me = this.to_play;
      const opp = -me;
      const spatial = new Float32Array(NUM_SPATIAL_CHANNELS * nn);
      const board = this.board;

      for (let r = 0; r < n; r++) {
        const rowOff = r * n;
        for (let c = 0; c < n; c++) {
          const idx = rowOff + c;
          const v = board[idx];
          if (v === me) spatial[idx] = 1.0;
          else if (v === opp) spatial[nn + idx] = 1.0;
          else spatial[2 * nn + idx] = 1.0;

          spatial[13 * nn + idx] = 1.0;

          if (v === EMPTY) {
            let myMaxAdd = 0;
            let oppMaxAdd = 0;
            let myForks = 0;
            let oppForks = 0;
            for (let a = 0; a < 4; a++) {
              const dr = AXES[a][0];
              const dc = AXES[a][1];
              const mAdd = this.countDir(r, c, -dr, -dc, me) + this.countDir(r, c, dr, dc, me);
              if (mAdd > myMaxAdd) myMaxAdd = mAdd;
              if (mAdd >= 3) myForks += 1;

              const oAdd = this.countDir(r, c, -dr, -dc, opp) + this.countDir(r, c, dr, dc, opp);
              if (oAdd > oppMaxAdd) oppMaxAdd = oAdd;
              if (oAdd >= 3) oppForks += 1;
            }
            if (myMaxAdd >= 4) spatial[5 * nn + idx] = 1.0;
            if (oppMaxAdd >= 4) spatial[6 * nn + idx] = 1.0;
            spatial[9 * nn + idx] = Math.min(4, myMaxAdd) / 4.0;
            spatial[10 * nn + idx] = Math.min(4, oppMaxAdd) / 4.0;
            spatial[11 * nn + idx] = myForks / 4.0;
            spatial[12 * nn + idx] = oppForks / 4.0;
          } else {
            let maxRun = 1;
            for (let a = 0; a < 4; a++) {
              const dr = AXES[a][0];
              const dc = AXES[a][1];
              const run = 1 + this.countDir(r, c, -dr, -dc, v) + this.countDir(r, c, dr, dc, v);
              if (run > maxRun) maxRun = run;
            }
            const normRun = Math.min(5, maxRun) / 5.0;
            if (v === me) spatial[7 * nn + idx] = normRun;
            else spatial[8 * nn + idx] = normRun;
          }
        }
      }

      if (this.last_place_idx >= 0) {
        const lr = Math.floor(this.last_place_idx / n);
        const lc = this.last_place_idx % n;
        spatial[3 * nn + lr * n + lc] = 1.0;
      }

      if (!this.done) {
        if (this.phase === PHASE_PLACE) {
          if (this.getReserve(me) > 0) {
            spatial.set(spatial.subarray(2 * nn, 3 * nn), 4 * nn);
          }
        } else if (this.phase === PHASE_REMOVE) {
          spatial.set(spatial.subarray(nn, 2 * nn), 4 * nn);
        } else if (this.phase === PHASE_CHOOSE_LINE && this.last_place_idx >= 0) {
          const r0 = Math.floor(this.last_place_idx / n);
          const c0 = this.last_place_idx % n;
          const cmask = this.candidate_lines_mask;
          for (let lineIdx = 0; lineIdx < NUM_LINE_ACTIONS; lineIdx++) {
            if ((cmask >> lineIdx) & 1) {
              const axis = Math.floor(lineIdx / 5);
              const offset = lineIdx % 5;
              const [dr, dc] = AXES[axis];
              for (let k = 0; k < 5; k++) {
                const rr = r0 + (k - offset) * dr;
                const cc = c0 + (k - offset) * dc;
                spatial[4 * nn + rr * n + cc] = 1.0;
              }
            }
          }
        }
      }

      const myRes = this.getReserve(me);
      const oppRes = this.getReserve(opp);
      const myOn = this.getOnBoard(me);
      const oppOn = this.getOnBoard(opp);
      const myTot = myRes + myOn;
      const oppTot = oppRes + oppOn;

      const gf = new Float32Array(NUM_GLOBAL_FEATURES);
      gf[0] = myRes / 60.0;
      gf[1] = oppRes / 60.0;
      gf[2] = myOn / 60.0;
      gf[3] = oppOn / 60.0;
      gf[4] = myTot / 60.0;
      gf[5] = oppTot / 60.0;
      gf[6] = (myTot - oppTot) / 60.0;
      gf[7] = (myRes - oppRes) / 60.0;
      gf[8] = this.empty_count / nn;
      gf[9] = n / 19.0;
      gf[10] = this.phase === PHASE_PLACE ? 1.0 : 0.0;
      gf[11] = this.phase === PHASE_CHOOSE_LINE ? 1.0 : 0.0;
      gf[12] = this.phase === PHASE_REMOVE ? 1.0 : 0.0;
      gf[13] = this.is_bonus_move ? 1.0 : 0.0;
      gf[14] = Math.min(10, this.chain_length) / 10.0;
      gf[15] = me === BLACK ? 1.0 : 0.0;
      gf[16] = myRes <= 1 ? 1.0 : 0.0;
      gf[17] = myRes <= 5 ? 1.0 : 0.0;
      gf[18] = oppRes <= 1 ? 1.0 : 0.0;
      gf[19] = oppRes <= 5 ? 1.0 : 0.0;
      gf[20] = oppOn === 0 ? 1.0 : 0.0;
      gf[21] = (this.init_rb + this.init_rw) / 120.0;
      gf[22] = Math.max(-2.0, Math.min(2.0, (myRes - oppRes) / 5.0));
      gf[23] = Math.max(-2.0, Math.min(2.0, (myTot - oppTot) / 5.0));
      return { spatial, globalFeats: gf };
    }
  }

  function popcount32(x) {
    x = x - ((x >>> 1) & 0x55555555);
    x = (x & 0x33333333) + ((x >>> 2) & 0x33333333);
    return (((x + (x >>> 4)) & 0x0f0f0f0f) * 0x01010101) >>> 24;
  }

  // ==================== HeuristicPlayer ====================
  function makeRng(seed) {
    let a = (seed >>> 0) || 1;
    return function () {
      a = (a + 0x6d2b79f5) | 0;
      let t = Math.imul(a ^ (a >>> 15), 1 | a);
      t = (t + Math.imul(t ^ (t >>> 7), 61 | t)) ^ t;
      return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
    };
  }

  class HeuristicPlayer {
    constructor(seed = 0) {
      this.rng = makeRng(seed + 12345);
    }

    selectAction(state) {
      const legal = state.legalActions();
      if (!legal.length) throw new Error("No legal actions");
      if (legal.length === 1) return legal[0];

      const n = state.n;
      const me = state.to_play;
      const opp = -me;

      if (state.phase === PHASE_CHOOSE_LINE) {
        let bestA = legal[0];
        let bestScore = -1e9;
        for (const a of legal) {
          const sim = state.clone();
          sim.step(a);
          let sc = 0.0;
          if (sim.done && sim.winner === me) return a;
          for (let r = 0; r < n; r++) {
            for (let c = 0; c < n; c++) {
              if (sim.board[r * n + c] === me) {
                for (let ai = 0; ai < 4; ai++) {
                  const dr = AXES[ai][0];
                  const dc = AXES[ai][1];
                  const run = 1 + sim.countDir(r, c, -dr, -dc, me) + sim.countDir(r, c, dr, dc, me);
                  sc += run * run;
                }
              }
            }
          }
          sc += this.rng() * 1e-3;
          if (sc > bestScore) {
            bestScore = sc;
            bestA = a;
          }
        }
        return bestA;
      }

      if (state.phase === PHASE_REMOVE) {
        let bestA = legal[0];
        let bestScore = -1e9;
        const mid = 0.5 * (n - 1);
        for (const a of legal) {
          const r = Math.floor(a / n);
          const c = a % n;
          let score = 0.0;
          for (let ai = 0; ai < 4; ai++) {
            const dr = AXES[ai][0];
            const dc = AXES[ai][1];
            const neg = state.countDir(r, c, -dr, -dc, opp);
            const pos = state.countDir(r, c, dr, dc, opp);
            const run = 1 + neg + pos;
            const r1 = r - (neg + 1) * dr;
            const c1 = c - (neg + 1) * dc;
            const r2 = r + (pos + 1) * dr;
            const c2 = c + (pos + 1) * dc;
            let openEnds = 0;
            if (r1 >= 0 && r1 < n && c1 >= 0 && c1 < n && state.board[r1 * n + c1] === EMPTY) openEnds++;
            if (r2 >= 0 && r2 < n && c2 >= 0 && c2 < n && state.board[r2 * n + c2] === EMPTY) openEnds++;
            score += Math.pow(run, 3) * (1.0 + 0.6 * openEnds);
          }
          score -= 0.05 * (Math.abs(r - mid) + Math.abs(c - mid));
          score += this.rng() * 1e-3;
          if (score > bestScore) {
            bestScore = score;
            bestA = a;
          }
        }
        return bestA;
      }

      let bestA = legal[0];
      let bestScore = -1e9;
      const mid = 0.5 * (n - 1);
      const oppRes = state.getReserve(opp);
      const myRes = state.getReserve(me);

      for (const a of legal) {
        const r = Math.floor(a / n);
        const c = a % n;
        let myScore = 0.0;
        let oppScore = 0.0;

        for (let ai = 0; ai < 4; ai++) {
          const dr = AXES[ai][0];
          const dc = AXES[ai][1];
          const mNeg = state.countDir(r, c, -dr, -dc, me);
          const mPos = state.countDir(r, c, dr, dc, me);
          const mRun = 1 + mNeg + mPos;
          const mr1 = r - (mNeg + 1) * dr;
          const mc1 = c - (mNeg + 1) * dc;
          const mr2 = r + (mPos + 1) * dr;
          const mc2 = c + (mPos + 1) * dc;
          let mOpen = 0;
          if (mr1 >= 0 && mr1 < n && mc1 >= 0 && mc1 < n && state.board[mr1 * n + mc1] === EMPTY) mOpen++;
          if (mr2 >= 0 && mr2 < n && mc2 >= 0 && mc2 < n && state.board[mr2 * n + mc2] === EMPTY) mOpen++;
          if (mRun >= 5) myScore += 10000.0;
          else if (mOpen > 0) myScore += Math.pow(mRun, 3) * (0.5 + 0.5 * mOpen);

          const oNeg = state.countDir(r, c, -dr, -dc, opp);
          const oPos = state.countDir(r, c, dr, dc, opp);
          const oRun = 1 + oNeg + oPos;
          if (oRun >= 5 && oppRes > 0) {
            oppScore += 4000.0;
          } else {
            const or1 = r - (oNeg + 1) * dr;
            const oc1 = c - (oNeg + 1) * dc;
            const or2 = r + (oPos + 1) * dr;
            const oc2 = c + (oPos + 1) * dc;
            let oOpen = 0;
            if (or1 >= 0 && or1 < n && oc1 >= 0 && oc1 < n && state.board[or1 * n + oc1] === EMPTY) oOpen++;
            if (or2 >= 0 && or2 < n && oc2 >= 0 && oc2 < n && state.board[or2 * n + oc2] === EMPTY) oOpen++;
            if (oOpen > 0) oppScore += Math.pow(oRun, 2.8) * (0.4 + 0.5 * oOpen);
          }
        }

        const urgency = myRes <= 3 ? 1.5 : 1.0;
        let total = urgency * myScore + 0.9 * oppScore;
        total -= 0.2 * (Math.abs(r - mid) + Math.abs(c - mid));
        for (let dr = -1; dr <= 1; dr++) {
          for (let dc = -1; dc <= 1; dc++) {
            if (dr === 0 && dc === 0) continue;
            const rr = r + dr;
            const cc = c + dc;
            if (rr >= 0 && rr < n && cc >= 0 && cc < n && state.board[rr * n + cc] !== EMPTY) total += 0.5;
          }
        }
        total += this.rng() * 1e-3;
        if (total > bestScore) {
          bestScore = total;
          bestA = a;
        }
      }
      return bestA;
    }
  }

  // ==================== Node & Live MCTS Engine ====================

  // ==================== Pure C++17 Zero-NN WASM Engine Runner ====================
  function isTradModel(modelId) {
    return typeof modelId === "string" && modelId.startsWith("trad_");
  }

  class WasmTradRunner {
    constructor(postFn) {
      this.post = postFn || (() => {});
      this.mod = null;
      this.loading = null;
      this.modelsBase = "./models/";
    }

    async ensureLoaded(modelsBase) {
      if (modelsBase) {
        this.modelsBase = modelsBase.endsWith("/") ? modelsBase : (modelsBase + "/");
      }
      if (this.mod) return this.mod;
      if (this.loading) return this.loading;
      this.loading = (async () => {
        this.post({ type: "model_loading", model_id: "trad_v10", stage: "wasm", pct: 30 });
        let factory = null;
        if (typeof importScripts === "function") {
          importScripts(this.modelsBase + "cg_trad_wasm.js");
          factory = globalScope.createCGTradWasm;
        } else if (typeof require === "function") {
          factory = require("./models/cg_trad_wasm.js");
        }
        if (typeof factory !== "function") {
          throw new Error("Failed to load cg_trad_wasm.js");
        }
        this.mod = await factory();
        this.post({ type: "model_loading", model_id: "trad_v10", stage: "ready", pct: 100 });
        return this.mod;
      })();
      try {
        return await this.loading;
      } catch (e) {
        this.loading = null;
        throw e;
      }
    }

    clear() {
      if (this.mod) this.mod._cg_wasm_clear();
    }

    async search(state, timeMs = 460, modelsBase = null) {
      const M = await this.ensureLoaded(modelsBase);
      const ptr = M._cg_wasm_board_ptr();
      const nn = state.n * state.n;
      for (let i = 0; i < nn; i++) {
        M.HEAP8[ptr + i] = state.board[i] | 0;
      }
      const t0 = Date.now();
      const mv = M._cg_wasm_search(
        state.n | 0,
        state.init_rb | 0,
        state.init_rw | 0,
        state.to_play | 0,
        state.phase | 0,
        state.reserve_black | 0,
        state.reserve_white | 0,
        state.last_place_idx | 0,
        (state.candidate_lines_mask >>> 0),
        state.is_bonus_move ? 1 : 0,
        state.chain_length | 0,
        state.ply | 0,
        Math.max(15, Math.min(460, timeMs | 0))
      );
      const elapsedMs = Math.max(1, Date.now() - t0);
      const depth = M._cg_wasm_last_depth();
      const nodes = M._cg_wasm_last_nodes();
      const score = M._cg_wasm_last_score();
      const winCur = score >= 800000 ? 0.999 : (score <= -800000 ? 0.001 : sigmoid(score / 600.0));
      const winBlack = state.to_play === BLACK ? winCur : (1.0 - winCur);
      const diffBlack = clamp((state.to_play === BLACK ? score : -score) / 240.0, -30, 30);
      return { action: mv, depth, nodes, score, winCur, winBlack, diffBlack, elapsedMs };
    }
  }

  class MCTSNode {
    constructor(parent, action, toPlay, prior, state = null) {
      this.parent = parent;
      this.action = action;
      this.to_play = toPlay;
      this.prior = prior;
      this.visits = 0;
      this.value_sum = 0.0;
      this.vloss = 0;
      this.expanded = false;
      this.is_terminal = false;
      this.terminal_val = 0.0;
      this.children = [];
      this.state = state;
      this.raw_win_cur = 0.5;
      this.eval_val_cur = 0.0;
      this.pred_diff_cur = 0.0;
      this.pred_rem = 0.0;
      this.raw_policy = null;
      this.ownership_cur = null;
      this.opp_probs = null;
      this.action_cache = null;
      this.legal_cache = null;
    }

    ensureState() {
      if (this.state !== null) return this.state;
      const st = this.parent.ensureState().clone();
      st.step(this.action);
      this.state = st;
      this.to_play = st.to_play;
      this.is_terminal = st.done;
      if (st.done) {
        this.terminal_val = st.winner === EMPTY ? 0.0 : (st.winner === st.to_play ? 1.0 : -1.0);
      }
      return st;
    }
  }

  function statesEqual(a, b) {
    if (a.n !== b.n || a.init_rb !== b.init_rb || a.init_rw !== b.init_rw) return false;
    if (a.to_play !== b.to_play || a.phase !== b.phase) return false;
    if (a.reserve_black !== b.reserve_black || a.reserve_white !== b.reserve_white) return false;
    if (a.last_place_idx !== b.last_place_idx || a.candidate_lines_mask !== b.candidate_lines_mask) return false;
    if (a.is_bonus_move !== b.is_bonus_move || a.chain_length !== b.chain_length) return false;
    if (a.done !== b.done || a.winner !== b.winner) return false;
    if (a.board.length !== b.board.length) return false;
    for (let i = 0; i < a.board.length; i++) {
      if (a.board[i] !== b.board[i]) return false;
    }
    return true;
  }

  class LiveMCTSEngine {
    constructor(registry, batchSize = 6) {
      this.registry = registry;
      this.batch_size = batchSize;
      this.model_id = null;
      this.score_utility_weight = 0.15;
      this.root = null;
      this._eval_count = 0;
      this._eval_start_time = Date.now();
      this._tradRunner = new WasmTradRunner(registry && registry.post ? registry.post : null);
      this._tradRes = null;
    }

    async setPosition(state, modelId, suw = 0.15) {
      if (
        this.model_id === modelId &&
        Math.abs(this.score_utility_weight - suw) < 1e-6 &&
        this.root !== null &&
        this.root.state !== null
      ) {
        if (statesEqual(this.root.state, state)) return;
        const oldToPlay = this.root.to_play;
        for (const ch of this.root.children) {
          if (
            ch.expanded &&
            ch.visits > 0 &&
            ch.state !== null &&
            statesEqual(ch.state, state)
          ) {
            ch.parent = null;
            ch.prior = 1.0;
            ch.to_play = ch.state.to_play;
            ch.is_terminal = ch.state.done;
            if (ch.state.done) {
              ch.terminal_val = ch.state.winner === EMPTY ? 0.0 : (ch.state.winner === ch.state.to_play ? 1.0 : -1.0);
            }
            if (oldToPlay !== ch.to_play) {
              ch.value_sum = -ch.value_sum;
            }
            const stack = [ch];
            while (stack.length > 0) {
              const x = stack.pop();
              x.vloss = 0;
              for (const c of x.children) stack.push(c);
            }
            this.root = ch;
            return;
          }
        }
      }
      this.model_id = modelId;
      this.score_utility_weight = suw;
      this._eval_count = 0;
      this._eval_start_time = Date.now();
      const root = new MCTSNode(null, -1, state.to_play, 1.0, state.clone());
      this.root = root;
      this._tradRes = null;
      if (isTradModel(modelId)) {
        if (!state.done) {
          const res = await this._tradRunner.search(state, 180, this.registry ? this.registry.modelsBase : "./models/");
          this._tradRes = res;
          root.visits = Math.max(1, res.nodes);
          root.raw_win_cur = res.winCur;
          root.pred_diff_cur = res.diffBlack * state.to_play;
          root.value_sum = (2.0 * res.winCur - 1.0) * root.visits;
          this._eval_count = res.nodes;
        }
        return;
      }
      if (!state.done) {
        try {
          await this.evaluateNodes([root]);
        } catch (err) {
          this.model_id = null;
          this.root = null;
          throw err;
        }
      }
    }

    async evaluateNodes(nodes) {
      if (!nodes.length) return;
      const rootRef = this.root;
      const spList = [];
      const gfList = [];
      const phList = [];
      const lpList = [];
      const active = [];

      for (const nd of nodes) {
        const st = nd.ensureState();
        if (st.done) {
          nd.expanded = true;
          nd.is_terminal = true;
          nd.terminal_val = st.winner === EMPTY ? 0.0 : (st.winner === st.to_play ? 1.0 : -1.0);
          continue;
        }
        const { spatial, globalFeats } = st.encodeFeatures();
        spList.push(spatial);
        gfList.push(globalFeats);
        phList.push(st.phase);
        lpList.push(st.last_place_idx);
        active.push(nd);
      }
      if (!active.length) return;

      const b = active.length;
      const n = active[0].state.n;
      const nn = n * n;
      const spatialBatch = new Float32Array(b * NUM_SPATIAL_CHANNELS * nn);
      const globalBatch = new Float32Array(b * NUM_GLOBAL_FEATURES);
      const phases = new Int32Array(b);
      const lastPlace = new Int32Array(b);
      for (let i = 0; i < b; i++) {
        spatialBatch.set(spList[i], i * NUM_SPATIAL_CHANNELS * nn);
        globalBatch.set(gfList[i], i * NUM_GLOBAL_FEATURES);
        phases[i] = phList[i];
        lastPlace[i] = lpList[i];
      }

      const res = await this.registry.evalBatchFull(
        this.model_id,
        spatialBatch,
        globalBatch,
        phases,
        lastPlace,
        b,
        n,
        this.score_utility_weight
      );
      if (this.root !== rootRef) return;
      this._eval_count += b;

      const hw = nn;
      for (let i = 0; i < b; i++) {
        const nd = active[i];
        const st = nd.state;
        nd.raw_win_cur = res.winProb[i];
        nd.eval_val_cur = res.values[i];
        nd.pred_diff_cur = res.predDiff[i];
        nd.pred_rem = res.predRem[i];

        const logits = new Float32Array(hw + NUM_LINE_ACTIONS);
        logits.fill(-1e4);
        const phase = st.phase;
        const src = phase === PHASE_PLACE ? res.placeLogits
          : (phase === PHASE_REMOVE ? res.removeLogits : null);
        if (src) {
          const off = i * hw;
          for (let j = 0; j < hw; j++) logits[j] = src[off + j];
        }
        if (phase === PHASE_CHOOSE_LINE) {
          const off = i * NUM_LINE_ACTIONS;
          for (let j = 0; j < NUM_LINE_ACTIONS; j++) logits[hw + j] = res.lineLogits[off + j];
        }
        nd.raw_policy = logits;

        if (res.ownership) {
          const own = new Float32Array(hw);
          const off = i * hw;
          for (let j = 0; j < hw; j++) own[j] = res.ownership[off + j];
          nd.ownership_cur = own;
        } else {
          nd.ownership_cur = null;
        }

        if (res.oppLogits) {
          const off = i * hw;
          let mx = -1e9;
          for (let j = 0; j < hw; j++) {
            if (st.board[j] === EMPTY && res.oppLogits[off + j] > mx) mx = res.oppLogits[off + j];
          }
          const oppProbs = new Float32Array(hw);
          if (mx > -1e8) {
            let sum = 0.0;
            for (let j = 0; j < hw; j++) {
              if (st.board[j] === EMPTY) {
                const e = Math.exp(res.oppLogits[off + j] - mx);
                oppProbs[j] = e;
                sum += e;
              }
            }
            if (sum > 0) {
              for (let j = 0; j < hw; j++) oppProbs[j] /= sum;
            }
          }
          nd.opp_probs = oppProbs;
        } else {
          nd.opp_probs = null;
        }

        const legal = st.legalActions();
        nd.legal_cache = legal;
        if (legal.length > 0) {
          let mx = -1e9;
          for (let j = 0; j < legal.length; j++) {
            const v = logits[legal[j]];
            if (v > mx) mx = v;
          }
          let sum = 0.0;
          const probs = new Float32Array(legal.length);
          for (let j = 0; j < legal.length; j++) {
            const e = Math.exp(logits[legal[j]] - mx);
            probs[j] = e;
            sum += e;
          }
          if (sum > 0) {
            for (let j = 0; j < legal.length; j++) probs[j] /= sum;
          } else {
            const u = 1.0 / legal.length;
            probs.fill(u);
          }
          nd.children = legal.map((a, j) => new MCTSNode(nd, a, st.to_play, probs[j]));
        } else {
          nd.children = [];
        }
        nd.expanded = true;
      }
    }

    selectLeaf(cPuct = 1.5, fpuReduction = 0.25) {
      let cur = this.root;
      const path = [cur];
      while (cur.expanded && !cur.is_terminal && cur.children.length > 0) {
        let parentQ = 0.0;
        if (cur.visits > 0) {
          parentQ = cur.value_sum / cur.visits;
          if (cur.parent !== null && cur.to_play !== cur.parent.to_play) {
            parentQ = -parentQ;
          }
        }
        let visitedMass = 0.0;
        let vlossSum = 0;
        for (const ch of cur.children) {
          if (ch.visits + ch.vloss > 0) visitedMass += ch.prior;
          vlossSum += ch.vloss;
        }
        const fpuVal = Math.max(-1.0, parentQ - fpuReduction * Math.sqrt(Math.max(0.0, visitedMass)));
        const effC = cPuct * (1.0 + 0.35 * Math.log((cur.visits + 196.0 + 1.0) / 196.0));
        const sqrtN = Math.sqrt(Math.max(1, cur.visits + vlossSum));
        let bestCh = cur.children[0];
        let bestScore = -1e18;
        for (const ch of cur.children) {
          const vc = ch.visits + ch.vloss;
          const q = vc === 0 ? fpuVal : (ch.value_sum - ch.vloss) / vc;
          const u = (effC * ch.prior * sqrtN) / (1.0 + vc);
          const score = q + u;
          if (score > bestScore) {
            bestScore = score;
            bestCh = ch;
          }
        }
        bestCh.vloss += 1;
        cur = bestCh;
        path.push(cur);
      }
      return path;
    }

    async stepBatch(batchSize = null, cPuct = 1.5, fpuReduction = 0.25) {
      if (isTradModel(this.model_id)) {
        if (this.root && !this.root.state.done && (!this._tradRes || !this._tradRes.deepDone)) {
          const res = await this._tradRunner.search(this.root.state, 460, this.registry ? this.registry.modelsBase : "./models/");
          res.deepDone = true;
          this._tradRes = res;
          this.root.visits = Math.max(100000, res.nodes);
          this.root.raw_win_cur = res.winCur;
          this.root.pred_diff_cur = res.diffBlack * this.root.state.to_play;
          this.root.value_sum = (2.0 * res.winCur - 1.0) * this.root.visits;
          this._eval_count = res.nodes;
        }
        return 0;
      }
      if (this.root === null || this.root.state === null || this.root.state.done) return 0;
      const rootRef = this.root;
      const maxBs = (this.registry && this.registry.currentBackend === "webgpu" && this.registry.webgpuBatchSize === 1) ? 1 : Infinity;
      const bs = Math.min(maxBs, Math.max(1, batchSize || this.batch_size));
      const paths = [];
      const leaves = [];
      const seen = new Set();
      for (let i = 0; i < bs; i++) {
        const path = this.selectLeaf(cPuct, fpuReduction);
        const leaf = path[path.length - 1];
        if (seen.has(leaf) && !leaf.expanded) {
          for (let k = 1; k < path.length; k++) {
            if (path[k].vloss > 0) path[k].vloss -= 1;
          }
          break;
        }
        paths.push(path);
        if (!seen.has(leaf)) {
          seen.add(leaf);
          leaves.push(leaf);
        }
      }

      const unexpanded = leaves.filter(nd => !nd.expanded);
      if (unexpanded.length > 0) {
        await this.evaluateNodes(unexpanded);
        if (this.root !== rootRef) {
          // Position changed while awaiting ONNX; clear virtual loss on abandoned nodes
          for (const path of paths) {
            for (const nd of path) {
              if (nd.vloss > 0) nd.vloss -= 1;
            }
          }
          return 0;
        }
      }

      for (const path of paths) {
        const leaf = path[path.length - 1];
        const leafVal = leaf.is_terminal ? leaf.terminal_val : leaf.eval_val_cur;
        let vNode = leafVal;
        for (let i = path.length - 1; i >= 1; i--) {
          const nid = path[i];
          const pid = path[i - 1];
          if (nid.vloss > 0) nid.vloss -= 1;
          const vForParent = nid.to_play === pid.to_play ? vNode : -vNode;
          nid.visits += 1;
          nid.value_sum += vForParent;
          vNode = vForParent;
        }
        path[0].visits += 1;
        path[0].value_sum += vNode;
      }
      return leaves.length;
    }

    extractPv(node, maxLen = 10) {
      const pv = [];
      const pvLabels = [];
      let cur = node;
      const st = cur.state !== null ? cur.state.clone() : null;
      if (!st) return { pv, pvLabels };
      for (let i = 0; i < maxLen; i++) {
        if (!cur.children.length) break;
        let bestCh = cur.children[0];
        for (const ch of cur.children) {
          if (ch.visits > bestCh.visits || (ch.visits === bestCh.visits && ch.prior > bestCh.prior)) {
            bestCh = ch;
          }
        }
        pv.push(bestCh.action);
        pvLabels.push(actionLabel(bestCh.action, st.n, st.phase, st.last_place_idx));
        if (st.done) break;
        st.step(bestCh.action);
        cur = bestCh;
      }
      return { pv, pvLabels };
    }

    snapshot(topK = 15, pvMaxLen = 10, includeHeatmaps = true) {
      const root = this.root;
      if (isTradModel(this.model_id) && root && root.state) {
        const st = root.state;
        const n = st.n, nn = n * n;
        const res = this._tradRes;
        const winBlack = st.done
          ? (st.winner === BLACK ? 1.0 : (st.winner === WHITE ? 0.0 : 0.5))
          : (res ? res.winBlack : 0.5);
        const winCur = res ? res.winCur : 0.5;
        const diffBlack = res ? res.diffBlack : 0.0;
        const nodes = res ? res.nodes : 0;
        const eps = res ? Math.round((nodes / (res.elapsedMs / 1000.0)) * 10) / 10 : 0.0;
        const candidates = [];
        if (res && res.action >= 0 && !st.done) {
          const act = res.action;
          const lbl = actionLabel(act, n, st.phase, st.last_place_idx);
          const coords = st.phase === PHASE_CHOOSE_LINE ? lineCoordsFor(act, n, st.phase, st.last_place_idx) : null;
          candidates.push({
            action: act,
            label: `${lbl} (d=${res.depth})`,
            r: act < nn ? Math.floor(act / n) : -1,
            c: act < nn ? (act % n) : -1,
            line_coords: coords,
            visits: nodes,
            visit_share: 1.0,
            winrate_cur: Math.round(winCur * 10000) / 10000,
            winrate_black: Math.round(winBlack * 10000) / 10000,
            winrate_loss: 0.0,
            prior: 1.0,
            lcb: 1.0,
            score_diff_black: Math.round(diffBlack * 100) / 100,
            pv: [act],
            pv_labels: [lbl],
          });
        }
        return {
          model_id: this.model_id,
          to_play: st.to_play,
          n: st.n,
          phase: st.phase,
          done: st.done,
          visits: nodes,
          raw_win_black: Math.round(winBlack * 10000) / 10000,
          mcts_win_black: Math.round(winBlack * 10000) / 10000,
          pred_diff_black: Math.round(diffBlack * 100) / 100,
          pred_rem: 0.0,
          evals_per_sec: eps,
          candidates,
          main_pv: candidates.length ? candidates[0].pv : [],
          main_pv_labels: candidates.length ? candidates[0].pv_labels : [],
          raw_policy: null,
          raw_line_policy: null,
          ownership: null,
          opp_policy: null,
          has_ownership: false,
          has_opp_policy: false,
        };
      }
      const st = root.state;
      const n = st.n;
      const nn = n * n;
      const elapsed = Math.max(1e-3, (Date.now() - this._eval_start_time) / 1000.0);
      const evalsPerSec = this._eval_count > 0 ? Math.round((this._eval_count / elapsed) * 10) / 10 : 0.0;

      let rootWinBlack;
      let rootDiffBlack;
      let rootValBlack;
      let rootQCur;
      if (st.done) {
        const termWb = st.winner === BLACK ? 1.0 : (st.winner === WHITE ? 0.0 : 0.5);
        rootWinBlack = termWb;
        rootValBlack = 2.0 * termWb - 1.0;
        rootDiffBlack = st.reserve_black - st.reserve_white;
        rootQCur = st.winner === EMPTY ? 0.0 : (st.winner === st.to_play ? 1.0 : -1.0);
      } else {
        rootWinBlack = st.to_play === BLACK ? root.raw_win_cur : 1.0 - root.raw_win_cur;
        rootDiffBlack = root.pred_diff_cur * st.to_play;
        const rootVal = root.visits > 0 ? (root.value_sum / root.visits) : (2.0 * root.raw_win_cur - 1.0);
        rootValBlack = st.to_play === BLACK ? rootVal : -rootVal;
        rootQCur = rootVal;
      }
      const rootVisits = root.visits;

      let rawPolicyGrid = null;
      let rawLinePolicy = null;
      if (root.raw_policy !== null) {
        const rp = root.raw_policy;
        if (st.phase === PHASE_CHOOSE_LINE && nn < rp.length) {
          rawLinePolicy = [];
          for (let i = 0; i < NUM_LINE_ACTIONS; i++) {
            rawLinePolicy.push(Math.round(rp[nn + i] * 10000) / 10000);
          }
        } else {
          let mx = -1e9;
          for (let i = 0; i < nn; i++) {
            if (rp[i] > mx) mx = rp[i];
          }
          const probs = new Float32Array(nn);
          let sum = 0.0;
          for (let i = 0; i < nn; i++) {
            const e = Math.exp(rp[i] - mx);
            probs[i] = e;
            sum += e;
          }
          rawPolicyGrid = [];
          for (let r = 0; r < n; r++) {
            const row = [];
            for (let c = 0; c < n; c++) {
              row.push(sum > 0 ? Math.round((probs[r * n + c] / sum) * 10000) / 10000 : 0);
            }
            rawPolicyGrid.push(row);
          }
        }
      }

      let ownershipGrid = null;
      if (includeHeatmaps && root.ownership_cur !== null) {
        const own = root.ownership_cur;
        ownershipGrid = [];
        for (let r = 0; r < n; r++) {
          const row = [];
          for (let c = 0; c < n; c++) {
            row.push(Math.round(own[r * n + c] * st.to_play * 1000) / 1000);
          }
          ownershipGrid.push(row);
        }
      }

      let oppGrid = null;
      if (includeHeatmaps && root.opp_probs !== null) {
        const og = root.opp_probs;
        oppGrid = [];
        for (let r = 0; r < n; r++) {
          const row = [];
          for (let c = 0; c < n; c++) {
            row.push(Math.round(og[r * n + c] * 10000) / 10000);
          }
          oppGrid.push(row);
        }
      }

      // When MCTS has visited the root, only expose searched (visits > 0) candidates;
      // before the first simulation (visits === 0, e.g. pure-policy mode), keep prior-ranked moves
      const pool = rootVisits > 0 ? root.children.filter(ch => ch.visits > 0) : root.children.slice();
      const children = pool.sort((a, b) => (b.visits - a.visits) || (b.prior - a.prior));
      const candidates = [];
      for (let i = 0; i < Math.min(children.length, topK); i++) {
        const ch = children[i];
        const vc = ch.visits;
        // ch.value_sum is accumulated in parent (st.to_play) perspective during backprop
        const moverVal = vc > 0 ? (ch.value_sum / vc) : (2.0 * root.raw_win_cur - 1.0);
        const moverWinrate = 0.5 * (moverVal + 1.0);
        const winrateBlack = st.to_play === BLACK ? moverWinrate : (1.0 - moverWinrate);
        const winrateLoss = vc > 0 ? Math.max(0.0, rootQCur - moverVal) * 0.5 : 0.0;
        const prior = ch.prior;
        const visitShare = vc > 0 ? vc / Math.max(1, rootVisits) : 0.0;
        const lcb = 0.5 * prior + 0.5 * visitShare;
        const { pv, pvLabels } = this.extractPv(ch, pvMaxLen);
        const predDiffBlack = ch.pred_diff_cur * ch.to_play;
        const coords = st.phase === PHASE_CHOOSE_LINE ? lineCoordsFor(ch.action, n, st.phase, st.last_place_idx) : null;
        const r = ch.action < nn ? Math.floor(ch.action / n) : -1;
        const c = ch.action < nn ? (ch.action % n) : -1;
        candidates.push({
          action: ch.action,
          label: actionLabel(ch.action, n, st.phase, st.last_place_idx),
          r,
          c,
          line_coords: coords,
          visits: vc,
          visit_share: Math.round(visitShare * 10000) / 10000,
          winrate_cur: Math.round(moverWinrate * 10000) / 10000,
          winrate_black: Math.round(winrateBlack * 10000) / 10000,
          winrate_loss: Math.round(winrateLoss * 10000) / 10000,
          prior: Math.round(prior * 10000) / 10000,
          lcb: Math.round(lcb * 10000) / 10000,
          score_diff_black: Math.round(predDiffBlack * 100) / 100,
          pv,
          pv_labels: pvLabels,
        });
      }

      let { pv: mainPv, pvLabels: mainPvLabels } = this.extractPv(root, pvMaxLen);
      if (!mainPv.length && candidates.length > 0) {
        mainPv = candidates[0].pv;
        mainPvLabels = candidates[0].pv_labels;
      }

      return {
        model_id: this.model_id,
        to_play: st.to_play,
        n: st.n,
        phase: st.phase,
        done: st.done,
        visits: rootVisits,
        raw_win_black: Math.round(rootWinBlack * 10000) / 10000,
        mcts_win_black: Math.round(0.5 * (rootValBlack + 1.0) * 10000) / 10000,
        pred_diff_black: Math.round(rootDiffBlack * 100) / 100,
        pred_rem: Math.round(root.pred_rem * 10) / 10,
        evals_per_sec: evalsPerSec,
        candidates,
        main_pv: mainPv,
        main_pv_labels: mainPvLabels,
        raw_policy: rawPolicyGrid,
        raw_line_policy: rawLinePolicy,
        ownership: ownershipGrid,
        opp_policy: oppGrid,
        has_ownership: ownershipGrid !== null,
        has_opp_policy: oppGrid !== null,
      };
    }

    async chooseMove(state, modelId, numSims = 128, temperature = 0.0, suw = 0.15, seed = 42, isCancelled = null, timeLimitMs = 0) {
      if (state.done) return { error: "Game is already finished" };
      if (isTradModel(modelId)) {
        const budgetMs = Math.max(50, Math.min(15000, Number(timeLimitMs) > 0 ? Number(timeLimitMs) : 460));
        const res = await this._tradRunner.search(state, budgetMs, this.registry ? this.registry.modelsBase : "./models/");
        const act = (res.action >= 0) ? res.action : state.legalActions()[0];
        const lbl = actionLabel(act, state.n, state.phase, state.last_place_idx);
        const nn = state.n * state.n;
        const cand = {
          action: act,
          label: `${lbl} (d=${res.depth})`,
          r: act < nn ? Math.floor(act / state.n) : -1,
          c: act < nn ? (act % state.n) : -1,
          visits: res.nodes,
          visit_share: 1.0,
          winrate_cur: Math.round(res.winCur * 10000) / 10000,
          winrate_black: Math.round(res.winBlack * 10000) / 10000,
          winrate_loss: 0.0,
          prior: 1.0,
          score_diff_black: Math.round(res.diffBlack * 100) / 100,
          pv: [act],
          pv_labels: [lbl],
        };
        return {
          action: act,
          label: lbl,
          winrate_black: Math.round(res.winBlack * 10000) / 10000,
          score_diff_black: Math.round(res.diffBlack * 100) / 100,
          visits: res.nodes,
          top_candidates: [cand],
        };
      }
      if (modelId === "heuristic") {
        const heur = new HeuristicPlayer(seed);
        const act = heur.selectAction(state);
        return {
          action: act,
          label: actionLabel(act, state.n, state.phase, state.last_place_idx),
          winrate_black: 0.5,
          score_diff_black: 0.0,
          visits: 1,
          top_candidates: [],
        };
      }
      const useTimeLimit = Number(timeLimitMs) > 0;
      if (!useTimeLimit && numSims <= 1) {
        await this.setPosition(state, modelId, suw);
        const snap = this.snapshot(5);
        const act = snap.candidates.length ? snap.candidates[0].action : state.legalActions()[0];
        return {
          action: act,
          label: actionLabel(act, state.n, state.phase, state.last_place_idx),
          winrate_black: snap.raw_win_black,
          score_diff_black: snap.pred_diff_black,
          visits: 1,
          top_candidates: snap.candidates,
        };
      }
      const tStart = (typeof performance !== "undefined" ? performance.now() : Date.now());
      await this.setPosition(state, modelId, suw);
      if (useTimeLimit) {
        const deadline = tStart + Math.max(50, Number(timeLimitMs));
        let iters = 0;
        while (!state.done && this.root) {
          if (isCancelled && isCancelled()) break;
          const now = (typeof performance !== "undefined" ? performance.now() : Date.now());
          if (iters > 0 && now >= deadline) break;
          await this.stepBatch(this.batch_size);
          iters++;
          await yieldTick();
        }
      } else {
        while (!state.done && this.root && this.root.visits < numSims) {
          if (isCancelled && isCancelled()) break;
          await this.stepBatch(this.batch_size);
          await yieldTick();
        }
      }
      const snap = this.snapshot(10);
      if (!snap.candidates.length) {
        const act = state.legalActions()[0];
        return {
          action: act,
          label: actionLabel(act, state.n, state.phase, state.last_place_idx),
          winrate_black: snap.raw_win_black,
          score_diff_black: snap.pred_diff_black,
          visits: snap.visits,
          top_candidates: [],
        };
      }
      const cands = snap.candidates;
      let chosen = cands[0];
      if (temperature > 1e-3 && cands.length > 1 && !state.done) {
        const total = cands.reduce((s, c) => s + c.visits, 0);
        if (total > 0) {
          const rng = makeRng(seed);
          let r = rng() * total;
          for (const c of cands) {
            r -= c.visits;
            if (r <= 0) {
              chosen = c;
              break;
            }
          }
        }
      }
      return {
        action: chosen.action,
        label: chosen.label,
        winrate_black: snap.mcts_win_black,
        score_diff_black: snap.pred_diff_black,
        visits: snap.visits,
        top_candidates: cands.slice(0, 5),
      };
    }

    async compareAllModels(state, simsPerModel, onProgress, isCancelled) {
      const rows = [];
      const models = this.registry.manifest;
      const total = models.length;
      for (let idx = 0; idx < models.length; idx++) {
        if (isCancelled && isCancelled()) break;
        const meta = models[idx];
        const mid = meta.id;
        let rawWinBlack = 0.5;
        let mctsWinBlack = 0.5;
        let predDiffBlack = 0.0;
        let top1 = null;
        let top3 = [];
        if (state.done) {
          rawWinBlack = state.winner === BLACK ? 1.0 : (state.winner === WHITE ? 0.0 : 0.5);
          mctsWinBlack = rawWinBlack;
          predDiffBlack = state.reserve_black - state.reserve_white;
        } else {
          this.model_id = null;
          await this.setPosition(state, mid);
          while (this.root && !this.root.state.done && this.root.visits < simsPerModel) {
            if (isCancelled && isCancelled()) break;
            await this.stepBatch(this.batch_size);
            await yieldTick();
          }
          const snap = this.snapshot(3, 10, false);
          top1 = snap.candidates[0] || null;
          rawWinBlack = snap.raw_win_black;
          mctsWinBlack = snap.mcts_win_black;
          predDiffBlack = snap.pred_diff_black;
          top3 = snap.candidates.slice(0, 3).map(c => ({
            label: c.label,
            winrate_black: c.winrate_black,
            visits: c.visits,
          }));
        }
        const row = {
          id: mid,
          level: meta.level,
          name: meta.name,
          short_name: meta.short_name,
          elo: meta.elo,
          run: meta.run,
          iter: meta.iter,
          raw_win_black: rawWinBlack,
          mcts_win_black: mctsWinBlack,
          pred_diff_black: predDiffBlack,
          top_move: top1 ? top1.label : "-",
          top_action: top1 ? top1.action : -1,
          top_visits: top1 ? top1.visits : 0,
          top_winrate: top1 ? top1.winrate_black : null,
          top3,
        };
        rows.push(row);
        if (onProgress) onProgress(idx + 1, total, row);
      }
      return rows;
    }

    async analyzeFullGame(modelId, n, rb, rw, moves, simsPerMove, onProgress, isCancelled) {
      const st = new GameState(n, rb, rw);
      const total = moves.length + 1;
      const plies = [];
      let prevMoverWr = null;
      let prevMover = null;

      for (let ply = 0; ply < total; ply++) {
        if (isCancelled && isCancelled()) break;
        const mover = st.to_play;
        let winBlack = 0.5;
        let rawWinBlack = 0.5;
        let predDiffBlack = 0.0;
        let cands = [];
        let bestCand = null;

        if (!st.done) {
          this.model_id = null;
          await this.setPosition(st, modelId);
          while (this.root && !this.root.state.done && this.root.visits < simsPerMove) {
            if (isCancelled && isCancelled()) break;
            await this.stepBatch(this.batch_size);
            await yieldTick();
          }
          if (isCancelled && isCancelled()) break;
          const snap = this.snapshot(3, 10, false);
          winBlack = snap.mcts_win_black;
          rawWinBlack = snap.raw_win_black;
          predDiffBlack = snap.pred_diff_black;
          cands = snap.candidates.slice(0, 3).map(c => ({
            action: c.action,
            label: c.label,
            visits: c.visits,
            winrate_black: c.winrate_black,
            winrate_loss: c.winrate_loss,
          }));
          bestCand = snap.candidates[0] || null;
        } else {
          const termWb = st.winner === BLACK ? 1.0 : (st.winner === WHITE ? 0.0 : 0.5);
          winBlack = termWb;
          rawWinBlack = termWb;
          predDiffBlack = st.reserve_black - st.reserve_white;
        }

        const playedAction = ply < moves.length ? moves[ply] : null;
        const playedLabel = playedAction !== null ? actionLabel(playedAction, n, st.phase, st.last_place_idx) : null;
        const entry = {
          ply,
          to_play: mover,
          phase: st.phase,
          win_black: Math.round(winBlack * 10000) / 10000,
          raw_win_black: Math.round(rawWinBlack * 10000) / 10000,
          pred_diff_black: Math.round(predDiffBlack * 100) / 100,
          played_action: playedAction,
          played_label: playedLabel,
          best_action: bestCand ? bestCand.action : null,
          best_label: bestCand ? bestCand.label : null,
          best_win_black: bestCand ? bestCand.winrate_black : null,
          candidates: cands,
          winrate_drop: 0.0,
          blunder_level: "none",
        };

        if (prevMoverWr !== null && prevMover !== null) {
          const curMoverWr = prevMover === BLACK ? winBlack : (1.0 - winBlack);
          const drop = Math.max(0.0, prevMoverWr - curMoverWr);
          const dropRounded = Math.round(drop * 10000) / 10000;
          const level = drop >= 0.12 ? "blunder" : (drop >= 0.05 ? "mistake" : (drop >= 0.025 ? "inaccuracy" : "none"));
          if (ply - 1 >= 0 && plies.length > 0) {
            plies[ply - 1].winrate_drop = dropRounded;
            plies[ply - 1].blunder_level = level;
          }
        }
        plies.push(entry);
        prevMoverWr = mover === BLACK ? winBlack : (1.0 - winBlack);
        prevMover = mover;

        if (onProgress) onProgress(ply + 1, total, entry);
        if (ply < moves.length && !st.done) {
          try {
            st.step(moves[ply]);
          } catch (e) {
            break;
          }
        }
      }
      return plies;
    }
  }

  function yieldTick() {
    return new Promise(resolve => setTimeout(resolve, 0));
  }

  // ==================== Browser ONNX Runtime Registry ====================
  const ORT_CDN_BASES = [
    "https://cdn.jsdelivr.net/npm/onnxruntime-web@1.31.1/dist/",
    "https://unpkg.com/onnxruntime-web@1.31.1/dist/",
  ];

  class OnnxModelRegistry {
    constructor(postFn) {
      this.post = postFn;
      this.manifest = [];
      this.byId = {};
      this.modelsBase = "./models/";
      this.ort = null;
      this.ortBase = ORT_CDN_BASES[0];
      this.webgpuDisabled = false;
      this.currentBackend = "wasm";
      this.cacheSize = 3;
      this.sessions = new Map(); // id -> { session, backend, meta }
      this.sessionPromises = new Map(); // id -> Promise<entry>
      this.bufferCache = new Map(); // id -> ArrayBuffer
      this._runChain = Promise.resolve();
      this.ready = false;
      this.preferredBackend = "auto";
      this.adapterInfo = null;
      this.webgpuVerified = false;
      this.webgpuBatchSize = 8;
      this.webgpuFallbackReason = null;
      this.webgpuSelfTestDiff = null;
    }

    _serialized(fn) {
      const next = this._runChain.then(fn, fn);
      this._runChain = next.then(() => {}, () => {});
      return next;
    }

    async init(models, modelsBase, preferredBackend = "auto") {
      this.manifest = models || [];
      this.byId = {};
      for (const m of this.manifest) this.byId[m.id] = m;
      this.modelsBase = modelsBase || "./models/";
      if (!this.modelsBase.endsWith("/")) this.modelsBase += "/";
      this.preferredBackend = (preferredBackend === "wasm" || preferredBackend === "webgpu") ? preferredBackend : "auto";
      if (!this.ort) this._loadOrt();
      await this._probeBackend();
    }

    async setPreferredBackend(preferredBackend) {
      this.preferredBackend = (preferredBackend === "wasm" || preferredBackend === "webgpu") ? preferredBackend : "auto";
      // Clear cached sessions so next inference uses the requested backend
      const oldSessions = Array.from(this.sessions.values());
      this.sessions.clear();
      for (const ent of oldSessions) {
        try {
          if (ent && ent.session && typeof ent.session.release === "function") {
            await this._serialized(() => ent.session.release());
          }
        } catch (_) {}
      }
      if (this.preferredBackend === "wasm") {
        this.webgpuDisabled = true;
        this.webgpuVerified = false;
        this.webgpuBatchSize = 8;
        this.webgpuFallbackReason = null;
        this.webgpuSelfTestDiff = null;
        this.currentBackend = "wasm";
      } else {
        this.webgpuDisabled = false;
        this.webgpuVerified = false;
        this.webgpuBatchSize = 8;
        this.webgpuFallbackReason = null;
        this.webgpuSelfTestDiff = null;
        await this._probeBackend();
      }
      this.post({
        type: "engine_status",
        backend: this.currentBackend,
        webgpu: this.currentBackend === "webgpu",
        adapter_info: this.adapterInfo,
        fallback_reason: this.webgpuFallbackReason,
        self_test_diff: this.webgpuSelfTestDiff,
      });
    }

    _loadOrt() {
      if (typeof importScripts === "function") {
        let lastErr = null;
        for (const base of ORT_CDN_BASES) {
          try {
            importScripts(base + "ort.webgpu.min.js");
            this.ort = globalScope.ort;
            this.ortBase = base;
            break;
          } catch (e) {
            lastErr = e;
          }
        }
        if (!this.ort) throw lastErr || new Error("Failed to load onnxruntime-web");
      } else if (globalScope.ort) {
        this.ort = globalScope.ort;
      }
      if (this.ort) {
        this.ort.env.wasm.numThreads = 1;
        this.ort.env.wasm.proxy = false;
        this.ort.env.wasm.wasmPaths = this.ortBase;
      }
    }

    async _probeBackend() {
      this.currentBackend = "wasm";
      this.adapterInfo = null;
      if (this.preferredBackend === "wasm") {
        this.webgpuDisabled = true;
        this.post({ type: "engine_status", backend: "wasm", webgpu: false, adapter_info: null });
        return;
      }
      if (!this.webgpuDisabled && typeof navigator !== "undefined" && navigator.gpu) {
        try {
          const adapter = await navigator.gpu.requestAdapter();
          if (adapter) {
            this.currentBackend = "webgpu";
            if (adapter.info) {
              this.adapterInfo = {
                vendor: adapter.info.vendor || "",
                architecture: adapter.info.architecture || "",
                device: adapter.info.device || "",
                description: adapter.info.description || "",
              };
            }
          } else {
            this.webgpuDisabled = true;
          }
        } catch (e) {
          this.webgpuDisabled = true;
        }
      } else {
        this.webgpuDisabled = true;
      }
      this.post({
        type: "engine_status",
        backend: this.currentBackend,
        webgpu: this.currentBackend === "webgpu",
        adapter_info: this.adapterInfo,
      });
    }

    async _fetchModelBuffer(meta) {
      const modelId = meta.id;
      if (this.bufferCache.has(modelId)) return this.bufferCache.get(modelId);

      const url = new URL(this.modelsBase + (meta.onnx_file || `${modelId}.onnx`), globalScope.location ? globalScope.location.href : "http://localhost/").href;

      // Try Browser Cache API first
      let cache = null;
      if (typeof caches !== "undefined") {
        try {
          cache = await caches.open("capture-gomoku-onnx-v1");
          const hit = await cache.match(url);
          if (hit) {
            const buf = await hit.arrayBuffer();
            this.bufferCache.set(modelId, buf);
            this.post({ type: "model_loading", model_id: modelId, loaded: buf.byteLength, total: buf.byteLength, cached: true });
            return buf;
          }
        } catch (e) {
          cache = null;
        }
      }

      const resp = await fetch(url);
      if (!resp.ok) throw new Error(`HTTP ${resp.status} loading ${url}`);
      const total = Number(resp.headers.get("content-length") || 0);
      let buf;
      if (resp.body && typeof resp.body.getReader === "function") {
        const reader = resp.body.getReader();
        const chunks = [];
        let loaded = 0;
        let lastPost = 0;
        while (true) {
          const { done, value } = await reader.read();
          if (done) break;
          chunks.push(value);
          loaded += value.byteLength;
          const now = Date.now();
          if (now - lastPost > 120 || (total > 0 && loaded >= total)) {
            lastPost = now;
            this.post({ type: "model_loading", model_id: modelId, loaded, total, cached: false });
          }
        }
        buf = new Uint8Array(loaded);
        let offset = 0;
        for (const ch of chunks) {
          buf.set(ch, offset);
          offset += ch.byteLength;
        }
        buf = buf.buffer;
      } else {
        buf = await resp.arrayBuffer();
        this.post({ type: "model_loading", model_id: modelId, loaded: buf.byteLength, total: buf.byteLength, cached: false });
      }

      if (cache) {
        try {
          await cache.put(url, new Response(buf.slice(0), { headers: { "Content-Type": "application/octet-stream" } }));
        } catch (e) {
          // Ignore quota errors
        }
      }
      this.bufferCache.set(modelId, buf);
      return buf;
    }

    async _createSession(buf, backend) {
      const eps = backend === "webgpu" ? ["webgpu"] : ["wasm"];
      return await this.ort.InferenceSession.create(buf, {
        executionProviders: eps,
      });
    }

    async _selfTestWebGpu(gpuSession, buf) {
      // Compare WebGPU vs WASM CPU on deterministic n=15 inputs (b=2 first, then b=1 fallback)
      const ort = this.ort;
      const n = 15, hw = n * n;
      const keys = ["place_logits", "remove_logits", "line_logits", "value_logit", "aux_pred"];
      const wasmSession = await this._createSession(buf, "wasm");

      const runCheck = async (b) => {
        const rng = makeRng(20261223 + b);
        const sp = new Float32Array(b * NUM_SPATIAL_CHANNELS * hw);
        const gf = new Float32Array(b * NUM_GLOBAL_FEATURES);
        const lp = new Int32Array(b);
        lp[0] = -1;
        if (b > 1) lp[1] = 112;
        for (let i = 0; i < sp.length; i++) sp[i] = rng() < 0.12 ? 1.0 : 0.0;
        for (let i = 0; i < gf.length; i++) gf[i] = (rng() - 0.5) * 1.2;
        const feeds = {
          spatial: new ort.Tensor("float32", sp, [b, NUM_SPATIAL_CHANNELS, n, n]),
          global_feats: new ort.Tensor("float32", gf, [b, NUM_GLOBAL_FEATURES]),
          last_place_idx: new ort.Tensor("int32", lp, [b]),
        };
        const gOut = await this._serialized(() => gpuSession.run(feeds));
        const wOut = await this._serialized(() => wasmSession.run(feeds));
        let maxDiff = 0.0;
        let badKey = null;
        for (const k of keys) {
          const ga = gOut[k] && gOut[k].data;
          const wa = wOut[k] && wOut[k].data;
          if (!ga || !wa || ga.length !== wa.length) {
            return { ok: false, maxDiff: Infinity, badKey: k };
          }
          for (let i = 0; i < ga.length; i++) {
            const gv = ga[i], wv = wa[i];
            if (!Number.isFinite(gv) || !Number.isFinite(wv)) {
              return { ok: false, maxDiff: Infinity, badKey: k };
            }
            const d = Math.abs(gv - wv);
            if (d > maxDiff) { maxDiff = d; badKey = k; }
          }
        }
        return { ok: maxDiff <= 0.05, maxDiff, badKey };
      };

      let res2;
      try {
        res2 = await runCheck(2);
      } catch (e) {
        try { if (wasmSession && typeof wasmSession.release === "function") await this._serialized(() => wasmSession.release()); } catch (_) {}
        return { ok: false, batchSize: 1, reason: `self-test error: ${e && e.message ? e.message : String(e)}`, maxDiff: Infinity, wasmSession: null };
      }
      if (res2.ok) {
        try { if (wasmSession && typeof wasmSession.release === "function") await this._serialized(() => wasmSession.release()); } catch (_) {}
        return { ok: true, batchSize: 8, reason: null, maxDiff: res2.maxDiff, wasmSession: null };
      }

      // b=2 failed: try b=1 in case only batched shaders are broken on this mobile GPU
      try {
        const res1 = await runCheck(1);
        if (res1.ok) {
          try { if (wasmSession && typeof wasmSession.release === "function") await this._serialized(() => wasmSession.release()); } catch (_) {}
          return {
            ok: true,
            batchSize: 1,
            reason: `WebGPU b=2 偏差 (${res2.badKey} maxDiff=${Number.isFinite(res2.maxDiff) ? res2.maxDiff.toFixed(4) : "NaN/Inf"})，已自动降级为 batch=1 WebGPU`,
            maxDiff: res1.maxDiff,
            wasmSession: null,
          };
        }
      } catch (_) {}

      return {
        ok: false,
        batchSize: 1,
        reason: `WebGPU 数值与 CPU 不一致 (${res2.badKey || "logits"} maxDiff=${Number.isFinite(res2.maxDiff) ? res2.maxDiff.toFixed(4) : "NaN/Inf"})`,
        maxDiff: res2.maxDiff,
        wasmSession,
      };
    }

    async getSession(modelId) {
      if (isTradModel(modelId)) return { session: null, backend: 'wasm_trad', meta: this.byId[modelId] || { id: modelId } };
      if (this.sessions.has(modelId)) {
        const entry = this.sessions.get(modelId);
        this.sessions.delete(modelId);
        this.sessions.set(modelId, entry);
        return entry;
      }
      if (this.sessionPromises.has(modelId)) {
        return await this.sessionPromises.get(modelId);
      }
      const promise = (async () => {
        const meta = this.byId[modelId];
        if (!meta) throw new Error(`Unknown model_id: ${modelId}`);
        const buf = await this._fetchModelBuffer(meta);
        let backend = this.webgpuDisabled ? "wasm" : this.currentBackend;
        let session = null;
        try {
          session = await this._createSession(buf, backend);
          if (backend === "webgpu" && !this.webgpuVerified) {
            const st = await this._selfTestWebGpu(session, buf);
            this.webgpuSelfTestDiff = Number.isFinite(st.maxDiff) ? Math.round(st.maxDiff * 100000) / 100000 : -1;
            if (st.ok) {
              this.webgpuVerified = true;
              this.webgpuBatchSize = st.batchSize || 8;
              this.webgpuFallbackReason = st.reason || null;
              this.post({
                type: "engine_status",
                backend: "webgpu",
                webgpu: true,
                adapter_info: this.adapterInfo,
                self_test_diff: this.webgpuSelfTestDiff,
                fallback_reason: st.reason || null,
              });
            } else if (this.preferredBackend !== "webgpu") {
              try { if (session && typeof session.release === "function") await this._serialized(() => session.release()); } catch (_) {}
              this.webgpuDisabled = true;
              this.currentBackend = "wasm";
              this.webgpuFallbackReason = st.reason;
              session = st.wasmSession || await this._createSession(buf, "wasm");
              backend = "wasm";
              this.post({
                type: "engine_status",
                backend: "wasm",
                webgpu: false,
                fallback_reason: st.reason,
                adapter_info: this.adapterInfo,
                self_test_diff: this.webgpuSelfTestDiff,
              });
            } else {
              // User explicitly forced WebGPU: keep it, but warn clearly
              try { if (st.wasmSession && typeof st.wasmSession.release === "function") await this._serialized(() => st.wasmSession.release()); } catch (_) {}
              this.post({
                type: "engine_status",
                backend: "webgpu",
                webgpu: true,
                fallback_reason: `${st.reason}（已按你的选择保留 WebGPU）`,
                adapter_info: this.adapterInfo,
                self_test_diff: this.webgpuSelfTestDiff,
              });
            }
          }
        } catch (e) {
          if (backend === "webgpu") {
            this.webgpuDisabled = true;
            this.currentBackend = "wasm";
            this.webgpuFallbackReason = String(e);
            this.post({ type: "engine_status", backend: "wasm", webgpu: false, fallback_reason: String(e), adapter_info: this.adapterInfo });
            session = await this._createSession(buf, "wasm");
            backend = "wasm";
          } else {
            throw e;
          }
        }
        const entry = { session, backend, meta };
        this.sessions.set(modelId, entry);
        while (this.sessions.size > this.cacheSize) {
          const oldestKey = this.sessions.keys().next().value;
          const oldest = this.sessions.get(oldestKey);
          this.sessions.delete(oldestKey);
          try {
            if (oldest && oldest.session && typeof oldest.session.release === "function") {
              await this._serialized(() => oldest.session.release());
            }
          } catch (e) {
            // ignore
          }
        }
        return entry;
      })();
      this.sessionPromises.set(modelId, promise);
      try {
        return await promise;
      } finally {
        this.sessionPromises.delete(modelId);
      }
    }

    async evalBatchFull(modelId, spatialBatch, globalBatch, phases, lastPlace, b, n, suw = 0.15) {
      const entry = await this.getSession(modelId);
      const ort = this.ort;
      const meta = entry.meta;
      const hw = n * n;

      const runOnce = async (ent) => {
        return await this._serialized(async () => {
          const spTensor = new ort.Tensor("float32", spatialBatch, [b, NUM_SPATIAL_CHANNELS, n, n]);
          const gfTensor = new ort.Tensor("float32", globalBatch, [b, NUM_GLOBAL_FEATURES]);
          const lpTensor = new ort.Tensor("int32", lastPlace, [b]);
          return await ent.session.run({
            spatial: spTensor,
            global_feats: gfTensor,
            last_place_idx: lpTensor,
          });
        });
      };

      let outputs;
      const checkFinite = (outs) => {
        const pl = outs.place_logits && outs.place_logits.data;
        const vl = outs.value_logit && outs.value_logit.data;
        if (!pl || !vl || !pl.length || !vl.length) return false;
        for (let i = 0; i < vl.length; i++) if (!Number.isFinite(vl[i])) return false;
        const step = Math.max(1, Math.floor(pl.length / 64));
        for (let i = 0; i < pl.length; i += step) if (!Number.isFinite(pl[i])) return false;
        return true;
      };
      try {
        outputs = await runOnce(entry);
        if (entry.backend === "webgpu" && !checkFinite(outputs)) {
          throw new Error("WebGPU produced non-finite logits");
        }
      } catch (e) {
        if (entry.backend === "webgpu") {
          this.webgpuDisabled = true;
          this.currentBackend = "wasm";
          this.post({ type: "engine_status", backend: "wasm", webgpu: false, fallback_reason: String(e), adapter_info: this.adapterInfo });
          // Release and recreate on WASM
          try {
            if (entry.session && typeof entry.session.release === "function") {
              await this._serialized(() => entry.session.release());
            }
          } catch (_) {}
          this.sessions.delete(modelId);
          const buf = this.bufferCache.get(modelId);
          const wasmSession = await this._createSession(buf, "wasm");
          const newEntry = { session: wasmSession, backend: "wasm", meta };
          this.sessions.set(modelId, newEntry);
          outputs = await runOnce(newEntry);
        } else {
          throw e;
        }
      }

      const placeLogits = outputs.place_logits.data;
      const removeLogits = outputs.remove_logits.data;
      const lineLogits = outputs.line_logits.data;
      const valueLogit = outputs.value_logit.data;
      const auxPred = outputs.aux_pred.data;
      const oppLogits = outputs.opp_place_logits ? outputs.opp_place_logits.data : null;
      const spatialAux = outputs.spatial_aux ? outputs.spatial_aux.data : null;

      const winProb = new Float32Array(b);
      const predDiff = new Float32Array(b);
      const predRem = new Float32Array(b);
      const values = new Float32Array(b);
      const ownership = (meta.has_ownership && spatialAux) ? new Float32Array(b * hw) : null;

      for (let i = 0; i < b; i++) {
        const wp = sigmoid(valueLogit[i]);
        winProb[i] = wp;
        const winVal = 2.0 * wp - 1.0;
        const pd = auxPred[i * 3 + 0] * 20.0;
        predDiff[i] = pd;
        const remArg = clamp(auxPred[i * 3 + 1], 0.0, 1.5) * 5.0;
        predRem[i] = Math.max(0.0, Math.expm1(remArg));
        if (suw > 0.0) {
          const scoreUtil = Math.tanh(pd / 20.0 / 0.75);
          values[i] = clamp((1.0 - suw) * winVal + suw * scoreUtil, -1.0, 1.0);
        } else {
          values[i] = winVal;
        }
        if (ownership) {
          const off = i * hw;
          for (let j = 0; j < hw; j++) {
            ownership[off + j] = Math.tanh(spatialAux[off + j]);
          }
        }
      }

      return {
        placeLogits,
        removeLogits,
        lineLogits,
        valueLogit,
        auxPred,
        winProb,
        predDiff,
        predRem,
        values,
        ownership,
        oppLogits: meta.has_opp_policy ? oppLogits : null,
      };
    }
  }

  // ==================== Worker Runtime (only when running inside Web Worker) ====================
  const isWorker = typeof importScripts === "function" && typeof globalScope.postMessage === "function";

  if (isWorker) {
    const post = (payload) => {
      try {
        globalScope.postMessage(payload);
      } catch (e) {
        console.error("postMessage failed", e);
      }
    };

    const registry = new OnnxModelRegistry(post);
    const engine = new LiveMCTSEngine(registry, 6);

    let ponderRunning = false;
    let ponderMaxVisits = 2000;
    let ponderToken = 0;
    let ponderId = null;
    let batchToken = 0;
    let aiToken = 0;
    let engineOpChain = Promise.resolve();

    function enqueueEngineOp(fn) {
      const next = engineOpChain.then(fn, fn);
      engineOpChain = next.then(() => {}, () => {});
      return next;
    }

    function getBatchSize() {
      return registry.currentBackend === "webgpu" ? (registry.webgpuBatchSize || 8) : 3;
    }

    function stopPonder() {
      ponderRunning = false;
      ponderToken += 1;
    }

    async function runPonderLoop(token, myPonderId) {
      try {
        while (ponderRunning && token === ponderToken) {
          const root = engine.root;
          if (!root || !root.state || root.state.done) break;
          if (root.visits >= ponderMaxVisits) {
            const snap = engine.snapshot(15);
            snap.type = "ponder_update";
            snap.ponder_id = myPonderId;
            snap.max_visits = ponderMaxVisits;
            post(snap);
            break;
          }
          await engine.stepBatch(getBatchSize());
          if (!ponderRunning || token !== ponderToken) break;
          const now = Date.now();
          if (engine.root.visits <= 2 || now - lastSendTs >= 200) {
            lastSendTs = now;
            const snap = engine.snapshot(15);
            snap.type = "ponder_update";
            snap.ponder_id = myPonderId;
            snap.max_visits = ponderMaxVisits;
            post(snap);
          }
          await yieldTick();
        }
        if (ponderRunning && token === ponderToken && engine.root && engine.root.state) {
          const snap = engine.snapshot(15);
          snap.type = "ponder_update";
          snap.ponder_id = myPonderId;
          snap.max_visits = ponderMaxVisits;
          post(snap);
        }
      } catch (err) {
        if (token === ponderToken) {
          post({ type: "error", scope: "ponder", message: `ponder error: ${err && err.message ? err.message : String(err)}` });
        }
      } finally {
        if (token === ponderToken) {
          ponderRunning = false;
        }
      }
    }

    let lastSendTs = 0;

    globalScope.onmessage = (ev) => {
      const data = ev.data || {};
      const mtype = data.type;

      if (mtype === "init") {
        enqueueEngineOp(async () => {
          try {
            await registry.init(data.models || [], data.modelsBase || "./models/", data.preferredBackend || "auto");
            post({ type: "engine_ready", backend: registry.currentBackend, adapter_info: registry.adapterInfo });
          } catch (err) {
            post({ type: "error", scope: "init", message: `init error: ${err && err.message ? err.message : String(err)}` });
          }
        });
        return;
      }

      if (mtype === "set_backend") {
        const pref = String(data.backend || "auto");
        stopPonder();
        batchToken += 1;
        aiToken += 1;
        enqueueEngineOp(async () => {
          try {
            engine.model_id = null;
            engine.root = null;
            await registry.setPreferredBackend(pref);
            post({ type: "engine_ready", backend: registry.currentBackend, adapter_info: registry.adapterInfo });
          } catch (err) {
            post({ type: "error", scope: "set_backend", message: `set_backend error: ${err && err.message ? err.message : String(err)}` });
          }
        });
        return;
      }

      if (mtype === "ping") {
        post({ type: "pong", ts: Date.now() / 1000 });
        return;
      }

      if (mtype === "cancel_job") {
        batchToken += 1;
        return;
      }

      if (mtype === "cancel_ai") {
        aiToken += 1;
        return;
      }

      if (mtype === "ponder_stop") {
        stopPonder();
        return;
      }

      if (mtype === "ponder_start") {
        const myPonderId = data.ponder_id !== undefined ? data.ponder_id : null;
        stopPonder();
        const token = ++ponderToken;
        ponderId = myPonderId;
        enqueueEngineOp(async () => {
          try {
            if (token !== ponderToken) return;
            const st = GameState.fromDict(data.state);
            const modelId = String(data.model_id || "lv10");
            ponderMaxVisits = Math.max(1, Number(data.max_visits || 2000));
            const suw = Number(data.score_utility_weight !== undefined ? data.score_utility_weight : 0.15);
            await engine.setPosition(st, modelId, suw);
            if (token !== ponderToken) return;
            const initSnap = engine.snapshot(15);
            initSnap.type = "ponder_update";
            initSnap.ponder_id = myPonderId;
            initSnap.max_visits = ponderMaxVisits;
            post(initSnap);
            if (!st.done && ponderMaxVisits > 1 && token === ponderToken) {
              ponderRunning = true;
              lastSendTs = 0;
              await runPonderLoop(token, myPonderId);
            }
          } catch (err) {
            if (token === ponderToken) {
              post({ type: "error", scope: "ponder", message: `ponder_start error: ${err && err.message ? err.message : String(err)}` });
            }
          }
        });
        return;
      }

      if (mtype === "ai_move") {
        const reqId = data.req_id;
        const modelId = String(data.model_id || "lv10");
        const timeLimitMs = Number(data.time_limit_ms || 0);
        const numSims = timeLimitMs > 0 ? 0 : Math.max(1, Number(data.num_sims || 128));
        const temp = Number(data.temperature || 0.0);
        const suw = Number(data.score_utility_weight !== undefined ? data.score_utility_weight : 0.15);
        const seed = Number(data.seed || 42);
        const myAi = ++aiToken;
        stopPonder();
        enqueueEngineOp(async () => {
          try {
            if (aiToken !== myAi) return;
            const st = GameState.fromDict(data.state);
            const res = await engine.chooseMove(st, modelId, numSims, temp, suw, seed, () => aiToken !== myAi, timeLimitMs);
            if (aiToken !== myAi) return;
            post({ type: "ai_move_result", req_id: reqId, result: res });
          } catch (err) {
            if (aiToken !== myAi) return;
            post({ type: "ai_move_result", req_id: reqId, result: { error: String(err && err.message ? err.message : err) } });
          }
        });
        return;
      }

      if (mtype === "compare_models") {
        const reqId = data.req_id;
        const simsPerModel = Math.max(1, Number(data.sims_per_model || 16));
        const myBatch = ++batchToken;
        stopPonder();
        enqueueEngineOp(async () => {
          try {
            if (batchToken !== myBatch) {
              post({ type: "compare_done", req_id: reqId, rows: [], cancelled: true });
              return;
            }
            const st = GameState.fromDict(data.state);
            const rows = await engine.compareAllModels(
              st,
              simsPerModel,
              (done, total, row) => {
                post({ type: "compare_progress", req_id: reqId, done, total, row });
              },
              () => batchToken !== myBatch
            );
            post({ type: "compare_done", req_id: reqId, rows, cancelled: batchToken !== myBatch });
          } catch (err) {
            post({ type: "error", scope: "compare", message: `compare_models error: ${err && err.message ? err.message : String(err)}` });
            post({ type: "compare_done", req_id: reqId, rows: [], cancelled: true });
          }
        });
        return;
      }

      if (mtype === "analyze_game") {
        const reqId = data.req_id;
        const modelId = String(data.model_id || "lv10");
        const n = Math.max(5, Math.min(19, Math.round(Number(data.n || 15))));
        const rb = Math.max(1, Math.min(225, Math.round(Number(data.rb || 40))));
        const rw = Math.max(1, Math.min(225, Math.round(Number(data.rw || 40))));
        const moves = Array.from(data.moves || [], Number);
        const simsPerMove = Math.max(1, Number(data.sims_per_move || 64));
        const myBatch = ++batchToken;
        stopPonder();
        enqueueEngineOp(async () => {
          try {
            if (batchToken !== myBatch) {
              post({ type: "analyze_game_done", req_id: reqId, plies: [], cancelled: true });
              return;
            }
            const plies = await engine.analyzeFullGame(
              modelId,
              n,
              rb,
              rw,
              moves,
              simsPerMove,
              (done, total, entry) => {
                post({ type: "analyze_game_progress", req_id: reqId, done, total, entry });
              },
              () => batchToken !== myBatch
            );
            post({ type: "analyze_game_done", req_id: reqId, plies, cancelled: batchToken !== myBatch });
          } catch (err) {
            post({ type: "error", scope: "review", message: `analyze_game error: ${err && err.message ? err.message : String(err)}` });
            post({ type: "analyze_game_done", req_id: reqId, plies: [], cancelled: true });
          }
        });
        return;
      }
    };
  }

  // Export for Node parity unit testing
  if (typeof module !== "undefined" && module.exports) {
    module.exports = {
      BLACK,
      WHITE,
      EMPTY,
      PHASE_PLACE,
      PHASE_CHOOSE_LINE,
      PHASE_REMOVE,
      GameState,
      HeuristicPlayer,
      actionLabel,
      lineCoordsFor,
      MCTSNode,
      LiveMCTSEngine,
      OnnxModelRegistry,
    };
  }
})(typeof self !== "undefined" ? self : globalThis);
