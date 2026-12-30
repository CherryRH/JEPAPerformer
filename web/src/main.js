import { GrandPianoSynth } from "./audio/pianoSynth.js";
import { PianoRollView } from "./components/pianoRoll.js";
import { MujocoViewport } from "./scene/mujocoViewport.js";

const CATEGORY_LABELS = {
  mixed_random: "随机混合 (Mixed)",
  velocity_gradients: "力度梯度 (pp–ff)",
  duration_articulation: "时值控制 (断奏–连奏)",
  chords_polyphony: "和弦与错落复调",
  leaps_transitions: "大跳与换把衔接",
};

const FINGER_LABELS = ["Thumb 拇指", "Index 食指", "Middle 中指", "Ring 无名指", "Pinky 小指"];

const synth = new GrandPianoSynth();
const viewport = new MujocoViewport(document.getElementById("viewport-mount"));
const pianoRoll = new PianoRollView(document.getElementById("piano-roll-canvas"));

const elConnBadge = document.getElementById("conn-badge");
const elConnText = document.getElementById("conn-text");
const elAudioBtn = document.getElementById("audio-toggle-btn");
const elAudioLabel = document.getElementById("audio-label");
const elVolume = document.getElementById("volume-slider");
const elReverb = document.getElementById("reverb-toggle");
const elCkptSelect = document.getElementById("checkpoint-select");
const elCatSelect = document.getElementById("category-select");
const elAutoResample = document.getElementById("auto-resample-toggle");
const elBtnPlay = document.getElementById("btn-play");
const elBtnResample = document.getElementById("btn-resample");
const elBtnReset = document.getElementById("btn-reset");
const elHudSpec = document.getElementById("hud-spec");
const elHudClock = document.getElementById("hud-clock");
const elEpisodeTag = document.getElementById("episode-tag");
const elTelemetry = document.getElementById("telemetry-bars");
const elEventLog = document.getElementById("event-log");

const elMF1 = document.getElementById("m-f1");
const elMOnsets = document.getElementById("m-onsets");
const elMExtra = document.getElementById("m-extra");
const elMVelMae = document.getElementById("m-vel-mae");
const elMTipSep = document.getElementById("m-tip-sep");
const elMLatency = document.getElementById("m-latency");

let ws = null;
let isRunning = false;
let currentEpisode = null;
const eventLogs = [];

function initTelemetryBars() {
  elTelemetry.innerHTML = FINGER_LABELS.map(
    (label, idx) => `
      <div class="tele-row">
        <span class="tele-name">${label}</span>
        <div class="tele-bar-bg"><div class="tele-bar-fill" id="tele-fill-${idx}" style="width:0%"></div></div>
        <span class="tele-val" id="tele-val-${idx}">0.00 N</span>
      </div>
    `
  ).join("");
}

function updateTelemetry(forces) {
  if (!forces) return;
  for (let i = 0; i < 5; i++) {
    const f = Number(forces[i] || 0);
    const pct = Math.min(100, (f / 3.0) * 100);
    const fill = document.getElementById(`tele-fill-${i}`);
    const val = document.getElementById(`tele-val-${i}`);
    if (fill) fill.style.width = `${pct.toFixed(1)}%`;
    if (val) val.textContent = `${f.toFixed(2)} N`;
  }
}

function dynMark(vel) {
  if (vel < 0.35) return "pp";
  if (vel < 0.55) return "mp";
  if (vel < 0.78) return "mf";
  return "ff";
}

function pushEventLog(ev) {
  const tag = ev.type === "note_on" ? "ON " : "OFF";
  const velStr = ev.type === "note_on" ? `${dynMark(ev.velocity)} (${ev.velocity.toFixed(2)} · ${ev.raw_peak_vel} rad/s)` : "release";
  eventLogs.unshift(
    `<div class="log-item ${ev.type === "note_on" ? "on" : "off"}">
       <span>${ev.time.toFixed(2)}s</span>
       <b>${tag} ${ev.name}</b>
       <span>${velStr}</span>
     </div>`
  );
  if (eventLogs.length > 26) eventLogs.pop();
  elEventLog.innerHTML = eventLogs.join("");
}

function setRunningUI(running) {
  isRunning = running;
  elBtnPlay.textContent = running ? "⏸ 暂停推理" : "▶ 开始推理";
}

function applyEpisode(ep) {
  if (!ep) return;
  currentEpisode = ep;
  pianoRoll.setPiece(ep);
  elEpisodeTag.textContent = `${CATEGORY_LABELS[ep.category] || ep.category} · seed ${ep.seed}`;
}

function sendWS(payload) {
  if (ws && ws.readyState === WebSocket.OPEN) {
    ws.send(JSON.stringify(payload));
  }
}

function connectWS() {
  const proto = location.protocol === "https:" ? "wss" : "ws";
  ws = new WebSocket(`${proto}://${location.host}/ws`);

  ws.onopen = () => {
    elConnBadge.className = "status-badge online";
    elConnText.textContent = "已连接";
  };

  ws.onclose = () => {
    elConnBadge.className = "status-badge offline";
    elConnText.textContent = "重连中...";
    setRunningUI(false);
    setTimeout(connectWS, 1500);
  };

  ws.onmessage = (event) => {
    const msg = JSON.parse(event.data);

    if (msg.type === "init") {
      const s = msg.spec;
      elHudSpec.textContent = `MuJoCo · ${s.control_hz} Hz · obs ${s.obs_dim}D · act ${s.act_dim}D · bio22`;
      viewport.loadScene(msg.scene, s);
      viewport.setCameraPreset("pianist");

      elCatSelect.innerHTML = (msg.categories || [])
        .map((c) => `<option value="${c}">${CATEGORY_LABELS[c] || c}</option>`)
        .join("");
      elCatSelect.value = msg.category || "mixed_random";

      const ckpts = msg.checkpoints || [];
      if (ckpts.length > 0) {
        elCkptSelect.innerHTML = ckpts
          .map((c) => `<option value="${c.path}">${c.name}</option>`)
          .join("");
        if (msg.active_checkpoint && msg.active_checkpoint.path) {
          elCkptSelect.value = msg.active_checkpoint.path;
        }
      } else {
        elCkptSelect.innerHTML = `<option value="">未找到控制器检查点</option>`;
      }

      elAutoResample.checked = Boolean(msg.auto_resample);
      setRunningUI(Boolean(msg.running));
      applyEpisode(msg.episode);
      return;
    }

    if (msg.type === "episode") {
      applyEpisode(msg.episode);
      if (msg.frame) viewport.updateFrame(msg.frame);
      pianoRoll.resetTrail();
      return;
    }

    if (msg.type === "frame") {
      if (msg.resampled && msg.episode) {
        applyEpisode(msg.episode);
        pianoRoll.resetTrail();
      }
      viewport.updateFrame(msg);
      pianoRoll.update(msg);
      updateTelemetry(msg.finger_forces);

      const catName = currentEpisode ? currentEpisode.category : "";
      elHudClock.textContent = `${Number(msg.time || 0).toFixed(2)} s · ${catName}`;

      const m = msg.metrics;
      if (m) {
        elMF1.textContent = Number(m.frame_f1 || 0).toFixed(3);
        elMOnsets.textContent = `${m.matched_onsets} / ${m.total_onsets}`;
        elMExtra.textContent = String(m.extra_onsets);
        elMVelMae.textContent = Number(m.vel_mae || 0).toFixed(3);
        elMTipSep.textContent = `${Number(m.min_tip_sep_mm || 0).toFixed(1)} mm`;
        elMLatency.textContent = `${Number(m.latency_ms || 0).toFixed(1)} ms`;
      }

      for (const ev of msg.note_events || []) {
        pushEventLog(ev);
        if (ev.type === "note_on") {
          synth.noteOn(ev.midi, ev.velocity);
        } else if (ev.type === "note_off") {
          synth.noteOff(ev.midi);
        }
      }
    }
  };
}

// UI Bindings
elBtnPlay.addEventListener("click", () => {
  if (!synth.enabled) {
    synth.setEnabled(true);
    elAudioBtn.classList.remove("audio-off");
    elAudioBtn.classList.add("audio-on");
    elAudioLabel.textContent = "音频已开启";
  }
  const next = !isRunning;
  setRunningUI(next);
  sendWS({ cmd: next ? "play" : "pause" });
});

elBtnResample.addEventListener("click", () => {
  synth.allNotesOff();
  sendWS({ cmd: "resample", category: elCatSelect.value });
});

elBtnReset.addEventListener("click", () => {
  synth.allNotesOff();
  sendWS({ cmd: "reset" });
});

elCatSelect.addEventListener("change", () => {
  synth.allNotesOff();
  sendWS({ cmd: "set_category", category: elCatSelect.value });
});

elAutoResample.addEventListener("change", () => {
  sendWS({ cmd: "set_auto_resample", value: elAutoResample.checked });
});

elCkptSelect.addEventListener("change", () => {
  if (elCkptSelect.value) {
    sendWS({ cmd: "set_checkpoint", path: elCkptSelect.value });
  }
});

document.querySelectorAll("#mode-segmented .seg-btn").forEach((btn) => {
  btn.addEventListener("click", () => {
    document.querySelectorAll("#mode-segmented .seg-btn").forEach((b) => b.classList.remove("active"));
    btn.classList.add("active");
    sendWS({ cmd: "set_mode", mode: btn.dataset.mode });
  });
});

document.querySelectorAll(".cam-btn").forEach((btn) => {
  btn.addEventListener("click", () => {
    document.querySelectorAll(".cam-btn").forEach((b) => b.classList.remove("active"));
    btn.classList.add("active");
    viewport.setCameraPreset(btn.dataset.cam);
  });
});

elAudioBtn.addEventListener("click", () => {
  const enable = !synth.enabled;
  synth.setEnabled(enable);
  elAudioBtn.classList.toggle("audio-on", enable);
  elAudioBtn.classList.toggle("audio-off", !enable);
  elAudioLabel.textContent = enable ? "音频已开启" : "音频已静音";
});

elVolume.addEventListener("input", () => {
  synth.setVolume(Number(elVolume.value) / 100);
});

elReverb.addEventListener("change", () => {
  synth.setReverb(elReverb.checked);
});

window.addEventListener("keydown", (e) => {
  if (e.target && ["INPUT", "SELECT", "TEXTAREA"].includes(e.target.tagName)) return;
  if (e.code === "Space") {
    e.preventDefault();
    elBtnPlay.click();
  } else if (e.code === "KeyN") {
    elBtnResample.click();
  } else if (e.code === "KeyR") {
    elBtnReset.click();
  }
});

initTelemetryBars();
connectWS();
