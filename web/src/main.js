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

const COLLECTION_LABELS = {
  hanon: "哈农 (Hanon)",
  beyer_101: "拜厄 Op.101 (Beyer)",
  czerny_599: "车尔尼 Op.599",
  czerny_849: "车尔尼 Op.849",
  czerny_299: "车尔尼 Op.299",
  sonatina: "小奏鸣曲",
  asap: "ASAP 古典名曲",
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
const elSongSelect = document.getElementById("song-select");
const elSongWrap = document.getElementById("song-picker-wrap");
const elCatSelect = document.getElementById("category-select");
const elCatWrap = document.getElementById("category-picker-wrap");
const elAutoResample = document.getElementById("auto-resample-toggle");
const elBtnPlay = document.getElementById("btn-play");
const elBtnResample = document.getElementById("btn-resample");
const elBtnReset = document.getElementById("btn-reset");
const elHudSpec = document.getElementById("hud-spec");
const elHudClock = document.getElementById("hud-clock");
const elEpisodeTag = document.getElementById("episode-tag");
const elTelemetry = document.getElementById("telemetry-bars");
const elEventLog = document.getElementById("event-log");

const elTargetChips = document.getElementById("target-sound-chips");
const elHeardChips = document.getElementById("heard-sound-chips");
const elListenCum = document.getElementById("listen-cum-tag");
const elRwSound = document.getElementById("rw-sound");
const elRwReach = document.getElementById("rw-reach");
const elRwBio = document.getElementById("rw-bio");

const elMF1 = document.getElementById("m-f1");
const elMOnsets = document.getElementById("m-onsets");
const elMExtra = document.getElementById("m-extra");
const elMVelMae = document.getElementById("m-vel-mae");
const elMTipSep = document.getElementById("m-tip-sep");
const elMLatency = document.getElementById("m-latency");

let ws = null;
let isRunning = false;
let currentSource = "song";
let currentEpisode = null;
const eventLogs = [];

function initTelemetryBars() {
  elTelemetry.innerHTML = FINGER_LABELS.map(
    (label, idx) => `
      <div class="tele-row">
        <span class="tele-name">${label}</span>
        <div class="tele-bar-bg"><div class="tele-bar-fill" id="tele-fill-${idx}" style="width:0%"></div></div>
        <span class="tele-share" id="tele-share-${idx}">0%</span>
        <span class="tele-val" id="tele-val-${idx}">0.00 N</span>
      </div>
    `
  ).join("");
}

function updateTelemetry(forces, fingerShares) {
  if (!forces) return;
  for (let i = 0; i < 5; i++) {
    const f = Number(forces[i] || 0);
    const pct = Math.min(100, (f / 3.0) * 100);
    const fill = document.getElementById(`tele-fill-${i}`);
    const val = document.getElementById(`tele-val-${i}`);
    const sh = document.getElementById(`tele-share-${i}`);
    if (fill) fill.style.width = `${pct.toFixed(1)}%`;
    if (val) val.textContent = `${f.toFixed(2)} N`;
    if (sh && fingerShares) {
      sh.textContent = `${Math.round(Number(fingerShares[i] || 0) * 100)}%`;
    }
  }
}

function updateListeningHUD(targetNotes, heardNotes, reward) {
  if (elTargetChips) {
    if (!targetNotes || targetNotes.length === 0) {
      elTargetChips.innerHTML = `<span class="chip muted">休止</span>`;
    } else {
      elTargetChips.innerHTML = targetNotes
        .map(
          (n) =>
            `<span class="chip ${n.matched_now ? "hit" : "target"}">${n.name}</span>`
        )
        .join("");
    }
  }
  if (elHeardChips) {
    if (!heardNotes || heardNotes.length === 0) {
      elHeardChips.innerHTML = `<span class="chip muted">静音</span>`;
    } else {
      elHeardChips.innerHTML = heardNotes
        .map(
          (n) =>
            `<span class="chip ${n.on_target ? "hit" : "extra"}">${n.name}</span>`
        )
        .join("");
    }
  }
  if (reward) {
    const fmt = (v) => (v >= 0 ? `+${v.toFixed(2)}` : v.toFixed(2));
    if (elListenCum) elListenCum.textContent = `ΣR ${fmt(Number(reward.cum_total || 0))}`;
    if (elRwSound) {
      const rs = Number(reward.r_sound || 0);
      elRwSound.textContent = `R_sound ${fmt(rs)}`;
      elRwSound.className = `rw-pill ${rs > 0.01 ? "pos" : rs < -0.01 ? "neg" : ""}`;
    }
    if (elRwReach) elRwReach.textContent = `F_reach ${fmt(Number(reward.f_reach || 0))}`;
    if (elRwBio) elRwBio.textContent = `R_bio ${fmt(Number(reward.r_bio || 0))}`;
  }
}

function populateSongSelect(songs, activeSongId) {
  if (!songs || songs.length === 0) {
    elSongSelect.innerHTML = `<option value="">未加载曲库</option>`;
    return;
  }
  const featured = songs.filter((s) => s.featured);
  const byCol = new Map();
  for (const s of songs.filter((x) => !x.featured)) {
    const k = s.collection || "other";
    if (!byCol.has(k)) byCol.set(k, []);
    byCol.get(k).push(s);
  }
  const optHtml = (s) =>
    `<option value="${s.id}">${s.composer ? s.composer + " · " : ""}${s.title} (${s.rh_notes}音)</option>`;
  let html = "";
  if (featured.length > 0) {
    html += `<optgroup label="★ 评测精选 (${featured.length})">${featured.map(optHtml).join("")}</optgroup>`;
  }
  for (const [col, list] of byCol.entries()) {
    const lbl = COLLECTION_LABELS[col] || col;
    html += `<optgroup label="${lbl} (${list.length})">${list.map(optHtml).join("")}</optgroup>`;
  }
  elSongSelect.innerHTML = html;
  if (activeSongId) {
    elSongSelect.value = activeSongId;
  }
}

function updateSourceUI(source) {
  currentSource = source === "song" ? "song" : "primitive";
  document.querySelectorAll("#source-segmented .seg-btn").forEach((b) => {
    b.classList.toggle("active", b.dataset.source === currentSource);
  });
  elSongWrap.classList.toggle("hidden", currentSource !== "song");
  elCatWrap.classList.toggle("hidden", currentSource === "song");
  elBtnResample.textContent = currentSource === "song" ? "🎲 换一首" : "🎲 新随机原语";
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
  if (eventLogs.length > 22) eventLogs.pop();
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
  if (ep.source === "song") {
    updateSourceUI("song");
    if (ep.song_id) elSongSelect.value = ep.song_id;
    elEpisodeTag.textContent = ep.title || ep.song_id || ep.category;
  } else {
    updateSourceUI("primitive");
    elEpisodeTag.textContent = `${CATEGORY_LABELS[ep.category] || ep.category} · seed ${ep.seed}`;
  }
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
    elConnBadge.className = "status-badge connected";
    elConnText.textContent = "已连接";
  };

  ws.onclose = () => {
    elConnBadge.className = "status-badge disconnected";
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

      populateSongSelect(msg.songs || [], msg.song_id || "");
      updateSourceUI(msg.source || "primitive");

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
      updateListeningHUD([], [], { total: 0, r_sound: 0, f_reach: 0, r_bio: 0, cum_total: 0 });
      return;
    }

    if (msg.type === "frame") {
      if (msg.resampled && msg.episode) {
        applyEpisode(msg.episode);
        pianoRoll.resetTrail();
      }
      viewport.updateFrame(msg);
      pianoRoll.update(msg);
      updateTelemetry(msg.finger_forces, msg.finger_shares);
      updateListeningHUD(msg.target_notes_now, msg.heard_notes_now, msg.listening_reward);

      const label = currentEpisode ? currentEpisode.title || currentEpisode.category : "";
      elHudClock.textContent = `${Number(msg.time || 0).toFixed(2)} s · ${label}`;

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

document.querySelectorAll("#source-segmented .seg-btn").forEach((btn) => {
  btn.addEventListener("click", () => {
    synth.allNotesOff();
    const src = btn.dataset.source;
    updateSourceUI(src);
    sendWS({
      cmd: "set_source",
      source: src,
      song_id: elSongSelect.value,
      category: elCatSelect.value,
    });
  });
});

elSongSelect.addEventListener("change", () => {
  if (!elSongSelect.value) return;
  synth.allNotesOff();
  sendWS({ cmd: "set_song", song_id: elSongSelect.value });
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
