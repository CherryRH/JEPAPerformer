/**
 * Expressive Acoustic Grand Piano Web Audio Synthesizer.
 *
 * Driven directly by physical key-strike velocities emitted from MuJoCo:
 * - Multi-partial harmonic strings with realistic piano inharmonicity (B * n^2)
 * - Slight trichord detuning for concert-grand richness
 * - Velocity-coupled low-pass filter brightness & hammer-felt impact transient
 * - Smooth damper release on physical key lift + procedural recital hall reverb
 */

export class GrandPianoSynth {
  constructor() {
    this.ctx = null;
    this.masterGain = null;
    this.dryGain = null;
    this.wetGain = null;
    this.convolver = null;
    this.compressor = null;
    this.noiseBuffer = null;

    this.enabled = false;
    this.volume = 0.8;
    this.reverbEnabled = true;
    this.activeVoices = new Map(); // midi -> voice object
  }

  ensureContext() {
    if (!this.ctx) {
      const AudioCtx = window.AudioContext || window.webkitAudioContext;
      this.ctx = new AudioCtx();

      this.compressor = this.ctx.createDynamicsCompressor();
      this.compressor.threshold.value = -14;
      this.compressor.knee.value = 18;
      this.compressor.ratio.value = 4;
      this.compressor.attack.value = 0.004;
      this.compressor.release.value = 0.16;

      this.masterGain = this.ctx.createGain();
      this.masterGain.gain.value = this.volume;

      this.dryGain = this.ctx.createGain();
      this.dryGain.gain.value = 0.82;

      this.wetGain = this.ctx.createGain();
      this.wetGain.gain.value = this.reverbEnabled ? 0.28 : 0.0;

      this.convolver = this.ctx.createConvolver();
      this.convolver.buffer = this._createHallImpulse(1.85, 2.6);

      this.dryGain.connect(this.compressor);
      this.convolver.connect(this.wetGain);
      this.wetGain.connect(this.compressor);
      this.compressor.connect(this.masterGain);
      this.masterGain.connect(this.ctx.destination);

      this.noiseBuffer = this._createHammerNoiseBuffer();
    }

    if (this.ctx.state === "suspended") {
      this.ctx.resume();
    }
    this.enabled = true;
    return true;
  }

  setEnabled(flag) {
    if (flag) {
      this.ensureContext();
    } else {
      this.enabled = false;
      this.allNotesOff();
    }
  }

  setVolume(normVol) {
    this.volume = Math.max(0, Math.min(1, normVol));
    if (this.masterGain && this.ctx) {
      this.masterGain.gain.setTargetAtTime(this.volume, this.ctx.currentTime, 0.02);
    }
  }

  setReverb(flag) {
    this.reverbEnabled = Boolean(flag);
    if (this.wetGain && this.ctx) {
      this.wetGain.gain.setTargetAtTime(this.reverbEnabled ? 0.28 : 0.0, this.ctx.currentTime, 0.04);
    }
  }

  noteOn(midi, velocity = 0.75) {
    if (!this.enabled) return;
    this.ensureContext();

    // Gently damp previous voice on same pitch before re-striking
    if (this.activeVoices.has(midi)) {
      this.noteOff(midi, 0.035);
    }

    const now = this.ctx.currentTime;
    const vel = Math.max(0.15, Math.min(1.0, velocity));
    const freq = 440 * Math.pow(2, (midi - 69) / 12);

    // Voice bus -> brightness filter -> voice envelope -> dry & reverb sends
    const voiceBus = this.ctx.createGain();
    voiceBus.gain.value = 1.0;

    const filter = this.ctx.createBiquadFilter();
    filter.type = "lowpass";
    // Soft strikes stay warm and mellow; forte strikes open bright upper partials
    const peakCutoff = Math.min(12000, 680 + Math.pow(vel, 1.55) * 6800 + (freq - 260) * 1.4);
    const sustainCutoff = Math.max(420, peakCutoff * 0.34);
    filter.frequency.setValueAtTime(peakCutoff, now);
    filter.frequency.exponentialRampToValueAtTime(sustainCutoff, now + 0.55);
    filter.Q.value = 0.7;

    const env = this.ctx.createGain();
    const peakAmp = 0.08 + Math.pow(vel, 1.4) * 0.30;
    const sustainAmp = peakAmp * 0.36;
    env.gain.setValueAtTime(0.0001, now);
    env.gain.linearRampToValueAtTime(peakAmp, now + 0.0055);
    env.gain.exponentialRampToValueAtTime(sustainAmp, now + 0.28);
    env.gain.exponentialRampToValueAtTime(0.0008, now + 3.4);

    // Subtle acoustic stereo pan matching keyboard pitch position
    const pan = this.ctx.createStereoPanner();
    pan.pan.value = Math.max(-0.55, Math.min(0.55, (midi - 64) * 0.055));

    voiceBus.connect(filter);
    filter.connect(env);
    env.connect(pan);
    pan.connect(this.dryGain);
    pan.connect(this.convolver);

    // Piano string harmonic partials with realistic stiffness inharmonicity B
    const B = 0.00038;
    const partials = [
      { n: 1, gain: 1.0, detuneCents: -1.4, type: "triangle" },
      { n: 1, gain: 0.55, detuneCents: 1.6, type: "sine" },
      { n: 2, gain: 0.52 * (0.65 + 0.35 * vel), detuneCents: 0.6, type: "sine" },
      { n: 3, gain: 0.28 * (0.5 + 0.5 * vel), detuneCents: -0.8, type: "sine" },
      { n: 4, gain: 0.16 * vel, detuneCents: 1.1, type: "sine" },
      { n: 5, gain: 0.09 * vel * vel, detuneCents: -0.5, type: "sine" },
      { n: 6, gain: 0.05 * vel * vel, detuneCents: 0.9, type: "sine" },
    ];

    const oscs = [];
    for (const p of partials) {
      const osc = this.ctx.createOscillator();
      const pGain = this.ctx.createGain();
      const stretch = Math.sqrt(1 + B * p.n * p.n);
      osc.type = p.type;
      osc.frequency.setValueAtTime(freq * p.n * stretch, now);
      osc.detune.setValueAtTime(p.detuneCents, now);

      // Higher harmonics decay faster like real piano strings
      pGain.gain.setValueAtTime(p.gain, now);
      if (p.n >= 3) {
        pGain.gain.exponentialRampToValueAtTime(0.0005, now + 1.8 / p.n);
      }
      osc.connect(pGain);
      pGain.connect(voiceBus);
      osc.start(now);
      osc.stop(now + 3.6);
      oscs.push(osc);
    }

    // Percussive wooden hammer-felt thump transient
    if (this.noiseBuffer) {
      const noise = this.ctx.createBufferSource();
      noise.buffer = this.noiseBuffer;

      const hammerBp = this.ctx.createBiquadFilter();
      hammerBp.type = "bandpass";
      hammerBp.frequency.value = 1100 + vel * 1900;
      hammerBp.Q.value = 1.6;

      const hammerGain = this.ctx.createGain();
      const hLevel = 0.02 + Math.pow(vel, 1.8) * 0.14;
      hammerGain.gain.setValueAtTime(hLevel, now);
      hammerGain.gain.exponentialRampToValueAtTime(0.0001, now + 0.028);

      noise.connect(hammerBp);
      hammerBp.connect(hammerGain);
      hammerGain.connect(pan);
      noise.start(now);
      noise.stop(now + 0.035);
    }

    const voice = { env, oscs, released: false };
    this.activeVoices.set(midi, voice);
  }

  noteOff(midi, releaseSec = 0.16) {
    if (!this.ctx) return;
    const voice = this.activeVoices.get(midi);
    if (!voice || voice.released) return;
    voice.released = true;
    this.activeVoices.delete(midi);

    const now = this.ctx.currentTime;
    try {
      voice.env.gain.cancelScheduledValues(now);
      const currentVal = Math.max(0.0005, voice.env.gain.value);
      voice.env.gain.setValueAtTime(currentVal, now);
      voice.env.gain.exponentialRampToValueAtTime(0.0001, now + releaseSec);
      for (const osc of voice.oscs) {
        osc.stop(now + releaseSec + 0.03);
      }
    } catch {
      // Ignore already-stopped oscillators
    }
  }

  allNotesOff() {
    for (const midi of Array.from(this.activeVoices.keys())) {
      this.noteOff(midi, 0.08);
    }
  }

  _createHammerNoiseBuffer() {
    const length = Math.floor(this.ctx.sampleRate * 0.05);
    const buf = this.ctx.createBuffer(1, length, this.ctx.sampleRate);
    const data = buf.getChannelData(0);
    for (let i = 0; i < length; i++) {
      const env = Math.exp(-i / (length * 0.18));
      data[i] = (Math.random() * 2 - 1) * env;
    }
    return buf;
  }

  _createHallImpulse(seconds, decay) {
    const rate = this.ctx.sampleRate;
    const length = Math.floor(rate * seconds);
    const impulse = this.ctx.createBuffer(2, length, rate);
    for (let ch = 0; ch < 2; ch++) {
      const data = impulse.getChannelData(ch);
      for (let i = 0; i < length; i++) {
        const t = i / length;
        const env = Math.pow(1 - t, decay);
        data[i] = (Math.random() * 2 - 1) * env * 0.45;
      }
    }
    return impulse;
  }
}
