/**
 * High-DPI Scrolling Piano Roll Canvas supporting both:
 *   - Stage-1/2 5-key mode (C4..G4 with finger labels)
 *   - Stage-3 25-key chromatic mode (C3..C5 with black-key shading)
 */

const LANE_LABELS_5 = [
  { name: "G4", finger: "小指 · G", color: "#a78bfa" },
  { name: "F4", finger: "无名 · F", color: "#38bdf8" },
  { name: "E4", finger: "中指 · D", color: "#34d399" },
  { name: "D4", finger: "食指 · S", color: "#fbbf24" },
  { name: "C4", finger: "拇指 · A", color: "#fb7185" },
];

const BLACK_SEMITONES = new Set([1, 3, 6, 8, 10]);

export class PianoRollView {
  constructor(canvas) {
    this.canvas = canvas;
    this.ctx = canvas.getContext("2d");
    this.piece = null;
    this.nKeys = 5;
    this.simTime = 0;
    this.bpm = 112;
    this.activePressed = [];
    this.pressTrail = [];

    this._resize();
    window.addEventListener("resize", () => this._resize());
  }

  _resize() {
    const rect = this.canvas.parentElement.getBoundingClientRect();
    const dpr = Math.min(window.devicePixelRatio || 1, 2);
    this.w = Math.max(300, Math.floor(rect.width));
    this.h = Math.max(120, Math.floor(rect.height));
    this.canvas.width = this.w * dpr;
    this.canvas.height = this.h * dpr;
    this.ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
    this.render();
  }

  setPiece(piece) {
    this.piece = piece;
    this.nKeys = piece && piece.n_keys ? piece.n_keys : 5;
    // For 88-key Hanon, auto-frame the active pitch range (+/- 2 keys) for crisp readability!
    if (this.nKeys === 88 && piece && piece.min_midi && piece.max_midi) {
      this.viewMinIdx = Math.max(0, piece.min_midi - 21 - 2);
      this.viewMaxIdx = Math.min(87, piece.max_midi - 21 + 2);
    } else {
      this.viewMinIdx = 0;
      this.viewMaxIdx = this.nKeys - 1;
    }
    this.activePressed = new Array(this.nKeys).fill(false);
    this.pressTrail = [];
    this.render();
  }

  resetTrail() {
    this.pressTrail = [];
    this.simTime = 0;
    this.render();
  }

  update(frame) {
    if (!frame) return;
    if (frame.time < this.simTime - 0.5) {
      this.pressTrail = [];
    }
    this.simTime = frame.time || 0;
    this.bpm = frame.bpm || this.bpm;
    this.activePressed = frame.active_pressed || new Array(this.nKeys).fill(false);

    if (frame.running) {
      this.pressTrail.push({
        t: this.simTime,
        pressed: [...this.activePressed],
      });
      const cutoff = this.simTime - 10.0;
      while (this.pressTrail.length > 0 && this.pressTrail[0].t < cutoff) {
        this.pressTrail.shift();
      }
    }
    this.render();
  }

  render() {
    const ctx = this.ctx;
    const w = this.w;
    const h = this.h;
    if (!ctx || !w || !h) return;

    const isMulti = this.nKeys > 5;
    const minIdx = this.viewMinIdx ?? 0;
    const maxIdx = this.viewMaxIdx ?? this.nKeys - 1;
    const span = Math.max(1, maxIdx - minIdx + 1);
    const baseMidi = this.nKeys === 88 ? 21 : 48;
    const labelW = isMulti ? 54 : 86;
    const laneH = h / span;
    const playheadX = labelW + (w - labelW) * 0.24;
    const pxPerSec = isMulti ? 115 : 135;

    ctx.fillStyle = "#0d121b";
    ctx.fillRect(0, 0, w, h);

    // Draw lanes (top = highest pitch in view, bottom = lowest pitch in view)
    for (let row = 0; row < span; row++) {
      const pitchIdx = maxIdx - row;
      const y = row * laneH;
      const isPressed = Boolean(this.activePressed[pitchIdx]);

      if (isMulti) {
        const midi = baseMidi + pitchIdx;
        const isBlack = BLACK_SEMITONES.has(midi % 12);
        ctx.fillStyle = isBlack ? "rgba(0,0,0,0.28)" : "rgba(255,255,255,0.025)";
        ctx.fillRect(labelW, y, w - labelW, laneH);
        if (isPressed) {
          ctx.fillStyle = "rgba(56, 189, 248, 0.30)";
          ctx.fillRect(labelW, y, w - labelW, laneH);
        }
        ctx.fillStyle = isBlack ? "#090c12" : "#1a2232";
        ctx.fillRect(0, y, labelW, laneH - 0.5);
        if (midi % 12 === 0) {
          ctx.fillStyle = "#7dd3fc";
          ctx.font = "700 8px Inter, system-ui, sans-serif";
          ctx.fillText(`C${Math.floor(midi / 12) - 1}`, 8, y + laneH + 0.5);
        }
      } else {
        ctx.fillStyle = row % 2 === 0 ? "rgba(255,255,255,0.018)" : "rgba(0,0,0,0.06)";
        ctx.fillRect(labelW, y, w - labelW, laneH);
        if (isPressed) {
          ctx.fillStyle = "rgba(56, 189, 248, 0.14)";
          ctx.fillRect(labelW, y, w - labelW, laneH);
        }
        ctx.strokeStyle = "rgba(148, 163, 184, 0.10)";
        ctx.beginPath();
        ctx.moveTo(0, y + laneH);
        ctx.lineTo(w, y + laneH);
        ctx.stroke();

        const meta = LANE_LABELS_5[row];
        ctx.fillStyle = isPressed ? "rgba(56, 189, 248, 0.22)" : "#131926";
        ctx.fillRect(0, y, labelW, laneH - 1);
        ctx.fillStyle = isPressed ? "#ffffff" : meta.color;
        ctx.font = "700 12px Inter, system-ui, sans-serif";
        ctx.fillText(meta.name, 10, y + laneH * 0.48);
        ctx.fillStyle = "#7f8fa8";
        ctx.font = "500 10px Inter, system-ui, sans-serif";
        ctx.fillText(meta.finger, 36, y + laneH * 0.48);
      }
    }

    // Beat grid lines
    const secPerBeat = 60 / (this.bpm || 100);
    const minT = this.simTime - (playheadX - labelW) / pxPerSec;
    const maxT = this.simTime + (w - playheadX) / pxPerSec;
    const startBeat = Math.max(0, Math.floor(minT / secPerBeat));
    const endBeat = Math.ceil(maxT / secPerBeat);

    ctx.save();
    ctx.beginPath();
    ctx.rect(labelW, 0, w - labelW, h);
    ctx.clip();

    for (let b = startBeat; b <= endBeat; b++) {
      const t = b * secPerBeat;
      const x = playheadX + (t - this.simTime) * pxPerSec;
      const isBar = b % 4 === 0;
      ctx.strokeStyle = isBar ? "rgba(148, 163, 184, 0.22)" : "rgba(148, 163, 184, 0.08)";
      ctx.beginPath();
      ctx.moveTo(x, 0);
      ctx.lineTo(x, h);
      ctx.stroke();
    }

    // Score notes
    if (this.piece && this.piece.notes) {
      for (const note of this.piece.notes) {
        if (note.pitch_idx < minIdx || note.pitch_idx > maxIdx) continue;
        const startSec = note.start_beat * secPerBeat;
        const endSec = (note.start_beat + note.duration_beats) * secPerBeat;
        if (endSec < minT || startSec > maxT) continue;

        const row = maxIdx - note.pitch_idx;
        const x1 = playheadX + (startSec - this.simTime) * pxPerSec;
        const x2 = playheadX + (endSec - this.simTime) * pxPerSec;
        const pad = isMulti ? 0.5 : 4;
        const y = row * laneH + pad;
        const nh = Math.max(4, laneH - pad * 2);
        const nw = Math.max(6, x2 - x1);

        let color = "#38bdf8";
        if (!isMulti) {
          color = LANE_LABELS_5[row].color;
        } else if (typeof note.velocity === "number") {
          // Encode target velocity visually: pp (cool cyan) -> mf (sky) -> ff (warm amber)
          if (note.velocity >= 0.78) color = "#f59e0b";
          else if (note.velocity >= 0.55) color = "#38bdf8";
          else color = "#818cf8";
        } else if (note.name && note.name.includes("#")) {
          color = "#a78bfa";
        }

        const isCurrent = startSec <= this.simTime && this.simTime <= endSec;
        ctx.fillStyle = isCurrent ? color : `${color}99`;
        ctx.strokeStyle = isCurrent ? "#ffffff" : color;
        ctx.lineWidth = isCurrent ? 1.2 : 0.8;

        this._roundRect(ctx, x1, y, nw, nh, isMulti ? 2 : 5);
        ctx.fill();
        ctx.stroke();
      }
    }

    // Actual physical key press trail
    if (this.pressTrail.length > 1) {
      ctx.strokeStyle = "#ffffff";
      ctx.lineWidth = isMulti ? 2 : 3;
      for (let pitchIdx = minIdx; pitchIdx <= maxIdx; pitchIdx++) {
        const row = maxIdx - pitchIdx;
        const cy = row * laneH + laneH * 0.5;
        let drawing = false;
        ctx.beginPath();
        for (let i = 0; i < this.pressTrail.length; i++) {
          const item = this.pressTrail[i];
          const x = playheadX + (item.t - this.simTime) * pxPerSec;
          if (item.pressed[pitchIdx]) {
            if (!drawing) {
              ctx.moveTo(x, cy);
              drawing = true;
            } else {
              ctx.lineTo(x, cy);
            }
          } else {
            drawing = false;
          }
        }
        ctx.stroke();
      }
    }

    // Playhead
    ctx.strokeStyle = "#38bdf8";
    ctx.lineWidth = 2;
    ctx.beginPath();
    ctx.moveTo(playheadX, 0);
    ctx.lineTo(playheadX, h);
    ctx.stroke();

    ctx.restore();

    ctx.strokeStyle = "rgba(148, 163, 184, 0.25)";
    ctx.beginPath();
    ctx.moveTo(labelW, 0);
    ctx.lineTo(labelW, h);
    ctx.stroke();
  }

  _roundRect(ctx, x, y, w, h, r) {
    const rr = Math.min(r, w / 2, h / 2);
    ctx.beginPath();
    ctx.moveTo(x + rr, y);
    ctx.arcTo(x + w, y, x + w, y + h, rr);
    ctx.arcTo(x + w, y + h, x, y + h, rr);
    ctx.arcTo(x, y + h, x, y, rr);
    ctx.arcTo(x, y, x + w, y, rr);
    ctx.closePath();
  }
}
