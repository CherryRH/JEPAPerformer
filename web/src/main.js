import { GrandPianoSynth } from "./audio/pianoSynth.js";
import { PianoRollView } from "./components/pianoRoll.js";
import { MujocoViewport } from "./scene/mujocoViewport.js";

const FINGER_META = [
  { idx: 0, note: "C4", finger: "拇指 Thumb", key: "A" },
  { idx: 1, note: "D4", finger: "食指 Index", key: "S" },
  { idx: 2, note: "E4", finger: "中指 Middle", key: "D" },
  { idx: 3, note: "F4", finger: "无名指 Ring", key: "F" },
  { idx: 4, note: "G4", finger: "小指 Pinky", key: "G" },
];

const KEY_TO_INDEX = { a: 0, s: 1, d: 2, f: 3, g: 4 };

class WorkbenchApp {
  constructor() {
    this.ws = null;
    this.synth = new GrandPianoSynth();
    this.spec = null;
    this.repertoire = [];
    this.currentPiece = null;
    this.isRunning = false;
    this.mode = "demo";
    this.isRecording = false;
    this.manualKeys = [false, false, false, false, false];

    this.viewport = new MujocoViewport(document.getElementById("viewport-mount"), {
      onKeyClick: (activeIdx, down) => this._handlePointerKey(activeIdx, down),
    });
    this.pianoRoll = new PianoRollView(document.getElementById("piano-roll-canvas"));

    this._buildQuickKeys();
    this._buildTelemetryBars();
    this._bindUI();
    this._bindKeyboard();
    this._connectWS();
    this._refreshTrajectories();
  }

  _buildQuickKeys() {
    const container = document.getElementById("quick-key-strip");
    container.innerHTML = "";
    this.quickKeyEls = FINGER_META.map((m) => {
      const btn = document.createElement("button");
      btn.className = "qkey";
      btn.innerHTML = `<span class="qk-note">${m.note}</span><span class="qk-meta">${m.finger.split(" ")[0]} [${m.key}]</span>`;
      btn.addEventListener("pointerdown", (e) => {
        e.preventDefault();
        this._unlockAudioOnGesture();
        this._setManualKey(m.idx, true);
      });
      btn.addEventListener("pointerup", () => this._setManualKey(m.idx, false));
      btn.addEventListener("pointerleave", () => {
        if (this.manualKeys[m.idx]) this._setManualKey(m.idx, false);
      });
      container.appendChild(btn);
      return btn;
    });
  }

  _buildTelemetryBars() {
    const container = document.getElementById("telemetry-bars");
    container.innerHTML = "";
    this.telEls = FINGER_META.map((m) => {
      const row = document.createElement("div");
      row.className = "tel-row";
      row.innerHTML = `
        <div class="tel-top">
          <span class="tel-name">${m.note} · ${m.finger}</span>
          <span class="tel-sub" id="tel-val-${m.idx}">深度 0% · 0.00 N</span>
        </div>
        <div class="tel-track">
          <div class="tel-fill" id="tel-fill-${m.idx}"></div>
          <div class="tel-threshold" title="发声触发深度 56%"></div>
        </div>
      `;
      container.appendChild(row);
      return {
        val: row.querySelector(`#tel-val-${m.idx}`),
        fill: row.querySelector(`#tel-fill-${m.idx}`),
      };
    });
  }

  _bindUI() {
    // Top navigation tabs
    document.querySelectorAll(".nav-tab").forEach((tab) => {
      tab.addEventListener("click", () => {
        document.querySelectorAll(".nav-tab").forEach((t) => t.classList.remove("active"));
        document.querySelectorAll(".tab-pane").forEach((p) => p.classList.remove("active"));
        tab.classList.add("active");
        const target = tab.dataset.tab;
        document.querySelector(`.tab-pane[data-pane="${target}"]`)?.classList.add("active");
        if (target === "dataset") this._refreshTrajectories();
        if (target === "jepa") this._refreshJepaStatus();
      });
    });

    // Audio toggle & volume & reverb
    const audioBtn = document.getElementById("audio-toggle-btn");
    audioBtn.addEventListener("click", () => {
      this.synth.setEnabled(!this.synth.enabled);
      this._updateAudioBadge();
    });

    document.getElementById("volume-slider").addEventListener("input", (e) => {
      this.synth.setVolume(Number(e.target.value) / 100);
    });

    document.getElementById("reverb-toggle").addEventListener("change", (e) => {
      this.synth.setReverb(e.target.checked);
    });

    // Camera presets
    document.querySelectorAll(".cam-btn").forEach((btn) => {
      btn.addEventListener("click", () => {
        document.querySelectorAll(".cam-btn").forEach((b) => b.classList.remove("active"));
        btn.classList.add("active");
        this.viewport.setCameraPreset(btn.dataset.cam);
      });
    });

    // Transport controls
    document.getElementById("btn-play").addEventListener("click", () => {
      this._unlockAudioOnGesture();
      this._send({ cmd: this.isRunning ? "pause" : "play" });
    });

    document.getElementById("btn-reset").addEventListener("click", () => {
      this.synth.allNotesOff();
      this.pianoRoll.resetTrail();
      this._send({ cmd: "reset" });
    });

    // Mode switch
    document.querySelectorAll("#mode-segmented .seg-btn").forEach((btn) => {
      btn.addEventListener("click", () => {
        this._unlockAudioOnGesture();
        this._send({ cmd: "set_mode", mode: btn.dataset.mode });
      });
    });

    // Piece selector
    document.getElementById("piece-select").addEventListener("change", (e) => {
      this._unlockAudioOnGesture();
      this._send({ cmd: "select_piece", piece_id: e.target.value });
    });

    // BPM slider
    const bpmSlider = document.getElementById("bpm-slider");
    bpmSlider.addEventListener("input", (e) => {
      document.getElementById("bpm-val").textContent = e.target.value;
    });
    bpmSlider.addEventListener("change", (e) => {
      this._send({ cmd: "set_bpm", bpm: Number(e.target.value) });
    });

    // Loop toggle
    document.getElementById("loop-toggle").addEventListener("change", (e) => {
      this._send({ cmd: "set_loop", loop: e.target.checked });
    });

    // Instrument selector
    document.getElementById("instrument-select").addEventListener("change", (e) => {
      this._send({ cmd: "select_instrument", instrument_id: e.target.value });
    });

    // Trajectory recorder
    document.getElementById("btn-record").addEventListener("click", () => {
      this._send({ cmd: this.isRecording ? "record_stop" : "record_start" });
    });

    document.getElementById("btn-refresh-traj").addEventListener("click", () => {
      this._refreshTrajectories();
    });

    document.getElementById("btn-refresh-jepa")?.addEventListener("click", () => {
      this._refreshJepaStatus();
    });
  }

  _bindKeyboard() {
    window.addEventListener("keydown", (e) => {
      if (e.repeat || e.target.tagName === "INPUT" || e.target.tagName === "SELECT") return;
      const k = e.key.toLowerCase();
      if (k in KEY_TO_INDEX) {
        e.preventDefault();
        this._unlockAudioOnGesture();
        this._setManualKey(KEY_TO_INDEX[k], true);
      } else if (e.code === "Space") {
        e.preventDefault();
        this._unlockAudioOnGesture();
        this._send({ cmd: this.isRunning ? "pause" : "play" });
      } else if (k === "r") {
        e.preventDefault();
        this.synth.allNotesOff();
        this.pianoRoll.resetTrail();
        this._send({ cmd: "reset" });
      }
    });

    window.addEventListener("keyup", (e) => {
      const k = e.key.toLowerCase();
      if (k in KEY_TO_INDEX) {
        this._setManualKey(KEY_TO_INDEX[k], false);
      }
    });
  }

  _handlePointerKey(activeIdx, down) {
    if (this.spec && this.spec.id === "piano_25key") {
      if (down && activeIdx >= 0) {
        this._unlockAudioOnGesture();
        const midi = 48 + activeIdx;
        if (this.mode !== "manual") this._send({ cmd: "set_mode", mode: "manual" });
        this._send({ cmd: "manual_midi", midi, velocity: 0.82 });
      } else if (!down) {
        this._send({ cmd: "manual_midi", midi: null, velocity: 0.8 });
      }
      return;
    }
    if (down && activeIdx >= 0) {
      this._unlockAudioOnGesture();
      this._setManualKey(activeIdx, true);
    } else if (!down) {
      if (this.manualKeys.some(Boolean)) {
        this.manualKeys = [false, false, false, false, false];
        this._send({ cmd: "manual_keys", pressed: this.manualKeys, velocity: 0.8 });
      }
    }
  }

  _setManualKey(idx, isDown) {
    if (this.mode !== "manual" && isDown) {
      this._send({ cmd: "set_mode", mode: "manual" });
    }
    this.manualKeys[idx] = isDown;
    this._send({ cmd: "manual_keys", pressed: this.manualKeys, velocity: 0.82 });
  }

  _unlockAudioOnGesture() {
    if (!this.synth.enabled) {
      this.synth.setEnabled(true);
      this._updateAudioBadge();
    }
  }

  _updateAudioBadge() {
    const btn = document.getElementById("audio-toggle-btn");
    const lbl = document.getElementById("audio-label");
    if (this.synth.enabled) {
      btn.classList.remove("audio-off");
      btn.classList.add("audio-on");
      lbl.textContent = "音频已开启";
    } else {
      btn.classList.remove("audio-on");
      btn.classList.add("audio-off");
      lbl.textContent = "点击开启音频";
    }
  }

  _connectWS() {
    const proto = window.location.protocol === "https:" ? "wss" : "ws";
    const url = `${proto}://${window.location.host}/ws/sim`;
    this._setConnStatus("connecting", "连接中");

    this.ws = new WebSocket(url);
    this.ws.onopen = () => {
      this._setConnStatus("connected", "MuJoCo 已连接");
    };
    this.ws.onclose = () => {
      this._setConnStatus("disconnected", "已断开 · 重连中");
      setTimeout(() => this._connectWS(), 1800);
    };
    this.ws.onmessage = (ev) => {
      const msg = JSON.parse(ev.data);
      if (msg.type === "init") {
        this._handleInit(msg);
      } else if (msg.type === "piece_changed") {
        this._applyPiece(msg.piece);
        this._handleFrame(msg.frame);
      } else if (msg.type === "recording_saved") {
        this._handleRecordingSaved(msg.result);
        this._handleFrame(msg.frame);
      } else if (msg.type === "frame") {
        this._handleFrame(msg);
      }
    };
  }

  _send(payload) {
    if (this.ws && this.ws.readyState === WebSocket.OPEN) {
      this.ws.send(JSON.stringify(payload));
    }
  }

  _setConnStatus(cls, text) {
    const badge = document.getElementById("conn-badge");
    badge.className = `status-badge ${cls}`;
    document.getElementById("conn-text").textContent = text;
  }

  _handleInit(msg) {
    this.spec = msg.spec;
    this.repertoire = msg.repertoire || [];

    // Populate instrument selector
    const instSel = document.getElementById("instrument-select");
    instSel.innerHTML = "";
    for (const inst of msg.instruments || []) {
      const opt = document.createElement("option");
      opt.value = inst.id;
      opt.textContent = inst.name;
      if (inst.id === this.spec.id) opt.selected = true;
      instSel.appendChild(opt);
    }

    // Populate piece selector
    const pieceSel = document.getElementById("piece-select");
    pieceSel.innerHTML = "";
    for (const p of this.repertoire) {
      const opt = document.createElement("option");
      opt.value = p.id;
      opt.textContent = p.title;
      pieceSel.appendChild(opt);
    }

    document.getElementById("hud-spec").textContent =
      `MuJoCo · ${this.spec.control_hz} Hz · obs ${this.spec.obs_dim}D · act ${this.spec.act_dim}D`;

    this.viewport.loadScene(msg.scene, this.spec);
    this._applyPiece(msg.piece);
    this._handleFrame(msg.frame);
    this._refreshJepaStatus();

    const stripWrap = document.querySelector(".hud-bottom-keys");
    if (stripWrap) {
      stripWrap.style.display = this.spec.id === "piano_5key" ? "flex" : "none";
    }
  }

  _applyPiece(piece) {
    if (!piece) return;
    this.currentPiece = piece;
    document.getElementById("piece-select").value = piece.id;
    document.getElementById("bpm-slider").value = Math.round(piece.bpm);
    document.getElementById("bpm-val").textContent = Math.round(piece.bpm);
    document.getElementById("piece-subtitle-tag").textContent = piece.subtitle || piece.title;
    this.pianoRoll.setPiece(piece);
  }

  _handleFrame(frame) {
    if (!frame) return;

    this.isRunning = Boolean(frame.running);
    this.mode = frame.mode || "demo";
    this.isRecording = Boolean(frame.recording);

    // Update 3D scene & piano roll
    this.viewport.updateFrame(frame);
    this.pianoRoll.update(frame);

    // Process physics-driven audio events
    for (const ev of frame.note_events || []) {
      if (ev.type === "note_on") {
        this.synth.noteOn(ev.midi, ev.velocity);
        this._appendEventLog(ev);
      } else if (ev.type === "note_off") {
        this.synth.noteOff(ev.midi);
        this._appendEventLog(ev);
      } else if (ev.type === "all_notes_off") {
        this.synth.allNotesOff();
      }
    }

    // HUD & transport state
    document.getElementById("hud-clock").textContent =
      `${frame.time.toFixed(2)} s · Beat ${frame.beat.toFixed(1)}`;

    const playBtn = document.getElementById("btn-play");
    playBtn.textContent = this.isRunning ? "⏸ 暂停" : "▶ 演奏";

    document.querySelectorAll("#mode-segmented .seg-btn").forEach((b) => {
      b.classList.toggle("active", b.dataset.mode === this.mode);
    });

    const jepaBtn = document.getElementById("btn-mode-jepa");
    if (jepaBtn) {
      jepaBtn.disabled = !frame.jepa_loaded;
      jepaBtn.title = frame.jepa_loaded
        ? `INTACT 免搜索实时推理 (${(frame.jepa_latency_ms || 0).toFixed(2)} ms)`
        : "尚未检测到训练好的 checkpoints/piano_jepa_latest.pt";
    }

    // Recording indicator
    const recBtn = document.getElementById("btn-record");
    const recLbl = document.getElementById("record-label");
    recBtn.classList.toggle("recording", this.isRecording);
    recLbl.textContent = this.isRecording ? `停止 (${frame.recorded_steps})` : "录制轨迹";

    const recBox = document.getElementById("record-status-box");
    if (this.isRecording) {
      recBox.textContent = `● 正在录制 · 已采样 ${frame.recorded_steps} 帧 (50Hz)`;
    }

    // Quick keys highlight
    const pressed = frame.active_pressed || [];
    const target = frame.target_active || [];
    this.quickKeyEls.forEach((el, i) => {
      el.classList.toggle("pressed", Boolean(pressed[i]));
      el.classList.toggle("target", Boolean(target[i]) && !pressed[i]);
    });

    // Telemetry bars
    const depths = frame.active_depths || [];
    const forces = frame.finger_forces || [];
    const isMulti = this.spec && this.spec.id !== "piano_5key";
    this.telEls.forEach((el, i) => {
      const forceN = forces[i] || 0;
      const pct = isMulti ? Math.min(100, Math.round((forceN / 6.0) * 100)) : Math.round((depths[i] || 0) * 100);
      el.fill.style.width = `${pct}%`;
      el.val.textContent = isMulti
        ? `接触力 ${forceN.toFixed(2)} N`
        : `深度 ${pct}% · ${forceN.toFixed(2)} N`;
    });

    // Metrics
    if (frame.metrics) {
      const m = frame.metrics;
      document.getElementById("m-f1").textContent = m.frame_f1.toFixed(3);
      document.getElementById("m-onsets").textContent = `${m.matched_onsets} / ${m.total_notes}`;
      document.getElementById("m-err").textContent = `${m.mean_onset_err_ms.toFixed(1)} ms`;
      document.getElementById("m-extra").textContent = String(m.extra_onsets);
    }
  }

  _appendEventLog(ev) {
    const log = document.getElementById("event-log");
    const line = document.createElement("div");
    line.className = `ev-line ${ev.type === "note_on" ? "on" : "off"}`;
    const tag = ev.type === "note_on" ? `ON  vel=${Math.round(ev.velocity * 100)}%` : "OFF";
    line.innerHTML = `<span class="ev-note">${ev.name}</span><span>${tag}</span><span>${ev.time.toFixed(2)}s</span>`;
    log.prepend(line);
    while (log.children.length > 40) {
      log.removeChild(log.lastChild);
    }
  }

  _handleRecordingSaved(res) {
    const recBox = document.getElementById("record-status-box");
    if (res && res.saved) {
      recBox.textContent = `已保存 ${res.filename} (${res.steps} 帧)`;
      this._refreshTrajectories();
    } else {
      recBox.textContent = "未采到有效帧（请先点击演奏再录制）";
    }
  }

  async _refreshTrajectories() {
    try {
      const resp = await fetch("/api/trajectories");
      const data = await resp.json();
      const list = document.getElementById("trajectory-list");
      const items = data.trajectories || [];
      if (items.length === 0) {
        list.innerHTML = `<div class="panel-desc">暂无已保存轨迹。运行演奏时点击「录制轨迹」即可生成。</div>`;
        return;
      }
      list.innerHTML = items
        .map(
          (it) => `
          <div class="traj-item">
            <div class="traj-name">${it.filename}</div>
            <div class="traj-meta">${it.steps} 帧 · obs ${it.obs_dim}D · act ${it.act_dim}D · ${it.size_kb} KB</div>
          </div>`
        )
        .join("");
    } catch {
      // Ignore transient fetch errors during startup
    }
  }

  async _refreshJepaStatus() {
    try {
      const instId = this.spec ? this.spec.id : "piano_5key";
      const resp = await fetch(`/api/jepa/status?instrument_id=${encodeURIComponent(instId)}`);
      const data = await resp.json();
      const banner = document.getElementById("jepa-status-banner");
      const paramsEl = document.getElementById("jepa-params");
      const latEl = document.getElementById("jepa-latency");
      const zsEl = document.getElementById("jepa-zs-f1");
      const erankEl = document.getElementById("jepa-erank");
      const tableEl = document.getElementById("jepa-eval-table");

      if (!data.checkpoint_exists) {
        banner.textContent = "尚未训练 · 请先运行 collect + train 脚本";
        return;
      }

      const hist = data.history;
      const ev = data.eval_report;
      banner.textContent = `● 已加载权重 ${data.checkpoint_path}${hist ? ` (${hist.epochs} epochs, ${hist.device})` : ""}`;

      if (hist) {
        paramsEl.textContent = `${(hist.n_params / 1e6).toFixed(2)}M`;
        const last = hist.history?.[hist.history.length - 1];
        erankEl.textContent = last ? `${last.erank.toFixed(1)}` : "--";
      }
      if (ev) {
        latEl.textContent = `${ev.mean_latency_ms.toFixed(2)} ms`;
        zsEl.textContent = `${ev.zero_shot_f1.toFixed(3)}`;
        tableEl.innerHTML = (ev.pieces || [])
          .map(
            (p) => `
            <div class="traj-item">
              <div class="traj-name">${p.title} <span class="tag">${p.split === "in-domain" ? "域内" : "零样本"}</span></div>
              <div class="traj-meta">F1 ${p.frame_f1.toFixed(3)} · 命中 ${p.matched_onsets}/${p.total_notes} · 误触 ${p.extra_onsets} · 误差 ${p.mean_onset_err_ms}ms</div>
            </div>`
          )
          .join("");
      }
    } catch {
      // Ignore transient errors
    }
  }
}

new WorkbenchApp();
