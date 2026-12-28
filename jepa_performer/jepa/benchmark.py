"""Unified, Extensible Evaluation & Diagnostic Benchmark Suite for 88-Key Piano-JEPA.

Usage:
  # Run full benchmark (5-trial eval + D1-D6 diagnostics + biomechanics) and save tagged report:
  python -m jepa_performer.jepa.benchmark --tag e4b

  # Run only specific suites:
  python -m jepa_performer.jepa.benchmark --tag e4b --suites eval,biomech

  # Compare saved runs side-by-side (supports legacy eval_report_88key_<tag>.json pairs!):
  python -m jepa_performer.jepa.benchmark --compare e3 e4a e4b

Adding a new metric/diagnostic is a single @register_suite("name") decorator.
"""

from __future__ import annotations

import argparse
import json
import subprocess
import sys
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable

import numpy as np

from jepa_performer.instruments.piano_88key.env import Piano88KeyEnv
from jepa_performer.instruments.piano_88key.hanon import build_full_repertoire
from jepa_performer.jepa.eval_88 import JEPARL88InferencePolicy, _anchor_wrist_x, evaluate_88

SuiteFn = Callable[[dict[str, Any]], dict[str, Any]]
SUITE_REGISTRY: dict[str, SuiteFn] = {}

DEFAULT_BIOMECH_PIECES = [
    "hanon_01", "hanon_16", "hanon_18", "hanon_18_eb", "zs_triads_c", "zs_chords_d", "zs_melody_chords",
]

# Lateral abduction action indices in bio22 / shadow22 22-DoF ordering
ABD_ACT_INDICES_22 = (5, 7, 10, 13, 16, 19)
# Per-finger joint velocity slices in 136D bio22 observation (finger_v is obs[27:44])
FINGER_VEL_SLICES_22 = (
    slice(27, 32),  # thumb (5)
    slice(32, 35),  # index (3)
    slice(35, 38),  # middle (3)
    slice(38, 41),  # ring (3)
    slice(41, 44),  # pinky (3)
)


def register_suite(name: str) -> Callable[[SuiteFn], SuiteFn]:
    """Decorator to register an extensible evaluation/diagnostic suite."""
    def _wrap(fn: SuiteFn) -> SuiteFn:
        SUITE_REGISTRY[name] = fn
        return fn
    return _wrap


@register_suite("eval")
def suite_eval_5trial(ctx: dict[str, Any]) -> dict[str, Any]:
    return evaluate_88(
        ckpt_path=ctx["ckpt"],
        save_report=ctx["eval_out"],
        n_trials=ctx["trials"],
        wrist_jitter_mm=ctx["wrist_jitter_mm"],
        seed=ctx["seed"],
    )


@register_suite("diag")
def suite_diagnostics_d1_d6(ctx: dict[str, Any]) -> dict[str, Any]:
    subprocess.run(
        [sys.executable, "-u", "-m", "jepa_performer.jepa.diagnose_88",
         "--ckpt", str(ctx["ckpt"]), "--out", str(ctx["diag_out"])],
        check=True,
    )
    return json.loads(Path(ctx["diag_out"]).read_text(encoding="utf-8"))


@register_suite("biomech")
def suite_biomechanics(ctx: dict[str, Any]) -> dict[str, Any]:
    """Measure finger fighting/crossing, lateral crowding, abduction jitter & idle-finger wobble."""
    policy = JEPARL88InferencePolicy(ctx["ckpt"], device="cpu")
    env = Piano88KeyEnv(control_hz=50.0, hand_type=policy.hand_type)
    rest = env.get_rest_action()
    pieces = build_full_repertoire()

    per_piece: dict[str, Any] = {}
    all_min_sep: list[float] = []
    all_overlap = 0
    all_cross = 0
    all_frames = 0
    all_idle_vels: list[float] = []
    all_abd_sq: list[float] = []

    for pid in DEFAULT_BIOMECH_PIECES:
        if pid not in pieces:
            continue
        piece = pieces[pid]
        bpm = piece.default_bpm
        init_wx = _anchor_wrist_x(piece)
        obs = env.reset(seed=None, initial_wrist_x=init_wx)
        max_steps = int(piece.duration_seconds(bpm) * 50.0) + 5

        p_min_sep, p_overlap, p_cross, p_frames = [], 0, 0, 0
        p_idle_v, p_abd_sq = [], []

        for _ in range(max_steps):
            t_sec = float(env.data.time)
            wx = float(env.get_wrist_qpos()[0])
            tips = env.get_tip_positions()
            tip_xs = tips[:, 0].copy()
            sf = piece.get_egocentric_score_features(t_sec, bpm, wx, tip_xs)
            ctrl = policy.act(obs, sf, wx, rest)
            res = env.step(ctrl)
            obs = res.obs

            # Adjacent fingertip lateral separation (right hand: thumb < index < middle < ring < pinky)
            seps_mm = (env.get_tip_positions()[1:, 0] - env.get_tip_positions()[:-1, 0]) * 1000.0
            min_s = float(np.min(seps_mm))
            p_min_sep.append(min_s)
            if min_s < 12.0:
                p_overlap += 1
            if min_s <= 0.0:
                p_cross += 1
            p_frames += 1

            # Idle finger joint speed (fingers with contact force < 0.05 N)
            if env._is_22dof and obs.shape[-1] == 136:
                forces = res.finger_forces
                for fi in range(5):
                    if forces[fi] < 0.05:
                        fv = np.abs(obs[FINGER_VEL_SLICES_22[fi]])
                        p_idle_v.append(float(np.mean(fv)))
                span = np.maximum(env._action_high - env._action_low, 1e-4)
                act_norm = np.clip(2.0 * (ctrl - env._action_low) / span - 1.0, -1.0, 1.0)
                p_abd_sq.append(float(np.mean(act_norm[list(ABD_ACT_INDICES_22)] ** 2)))

        per_piece[pid] = {
            "min_sep_mean_mm": round(float(np.mean(p_min_sep)), 2),
            "min_sep_p05_mm": round(float(np.percentile(p_min_sep, 5)), 2),
            "overlap_lt12mm_pct": round(100.0 * p_overlap / max(1, p_frames), 2),
            "crossing_pct": round(100.0 * p_cross / max(1, p_frames), 2),
            "idle_finger_vel": round(float(np.mean(p_idle_v)) if p_idle_v else 0.0, 4),
            "abd_rms": round(float(np.sqrt(np.mean(p_abd_sq))) if p_abd_sq else 0.0, 4),
        }
        all_min_sep.extend(p_min_sep)
        all_overlap += p_overlap
        all_cross += p_cross
        all_frames += p_frames
        all_idle_vels.extend(p_idle_v)
        all_abd_sq.extend(p_abd_sq)

    summary = {
        "min_sep_mean_mm": round(float(np.mean(all_min_sep)), 2),
        "min_sep_p05_mm": round(float(np.percentile(all_min_sep, 5)), 2),
        "overlap_lt12mm_pct": round(100.0 * all_overlap / max(1, all_frames), 2),
        "crossing_pct": round(100.0 * all_cross / max(1, all_frames), 2),
        "idle_finger_vel": round(float(np.mean(all_idle_vels)) if all_idle_vels else 0.0, 4),
        "abd_rms": round(float(np.sqrt(np.mean(all_abd_sq))) if all_abd_sq else 0.0, 4),
    }
    print(
        f"\n--- Biomechanics (finger-fighting & idle wobble, {len(per_piece)} pieces) ---\n"
        f"  min_tip_sep={summary['min_sep_mean_mm']:.2f}mm (p05={summary['min_sep_p05_mm']:.2f}mm) | "
        f"overlap<12mm={summary['overlap_lt12mm_pct']:.2f}% | crossing={summary['crossing_pct']:.2f}% | "
        f"idle_vel={summary['idle_finger_vel']:.4f} | abd_rms={summary['abd_rms']:.4f}"
    )
    return {"summary": summary, "pieces": per_piece}


@dataclass
class RunSnapshot:
    label: str
    eval_rep: dict[str, Any] | None
    diag_rep: dict[str, Any] | None
    biomech_rep: dict[str, Any] | None


def _load_json_if_exists(path: Path) -> dict[str, Any] | None:
    if path.exists():
        return json.loads(path.read_text(encoding="utf-8"))
    return None


def load_run(tag_or_dir: str, ckpt_dir: Path = Path("checkpoints")) -> RunSnapshot:
    label = tag_or_dir
    bundle = _load_json_if_exists(ckpt_dir / f"benchmark_{label}.json") or {}
    if label in {"latest", "default"}:
        eval_rep = bundle.get("eval") or _load_json_if_exists(ckpt_dir / "eval_report_88key.json")
        diag_rep = bundle.get("diag") or _load_json_if_exists(ckpt_dir / "diagnostics_88key.json")
    else:
        eval_rep = bundle.get("eval") or _load_json_if_exists(ckpt_dir / f"eval_report_88key_{label}.json")
        diag_rep = bundle.get("diag") or _load_json_if_exists(ckpt_dir / f"diagnostics_88key_{label}.json")
    return RunSnapshot(label=label, eval_rep=eval_rep, diag_rep=diag_rep, biomech_rep=bundle.get("biomech"))


def _d2_sum(rep: dict[str, Any] | None) -> dict[str, float]:
    keys = ("retrigger_count", "timing_miss_count", "neighbor_fp_count", "release_tail_count", "other_fp_count")
    out = {k: 0.0 for k in keys}
    if not rep:
        return {**out, "total": 0.0}
    for p in rep.get("pieces", []):
        for k in keys:
            out[k] += float(p.get(k, 0.0))
    out["total"] = sum(out.values())
    return out


def _piece_metric(rep: dict[str, Any] | None, pid: str, key: str) -> str:
    if not rep:
        return "—"
    for p in rep.get("pieces", []):
        if p.get("piece_id") == pid:
            return f"{p.get(key, 0.0):.3f}"
    return "—"


def format_comparison_table(runs: list[RunSnapshot]) -> str:
    """Format a unified Markdown comparison table across arbitrary tagged runs."""
    header = "| Metric | " + " | ".join(r.label for r in runs) + " |"
    sep = "| :--- | " + " | ".join(":---:" for _ in runs) + " |"
    rows: list[tuple[str, Callable[[RunSnapshot], str]]] = [
        ("Params / Arch", lambda r: f"{r.eval_rep['n_params']/1e6:.2f}M ({r.eval_rep['arch'].replace('piano_intact_zero_88','iz88')})" if r.eval_rep else "—"),
        ("CPU Latency (ms)", lambda r: f"{r.eval_rep['mean_latency_ms']:.2f}" if r.eval_rep else "—"),
        ("All 14 Frame F1", lambda r: f"{r.eval_rep['mean_f1']:.4f}±{r.eval_rep['mean_f1_std']:.4f}" if r.eval_rep else "—"),
        ("All 14 Onset F1 @50ms", lambda r: f"{r.eval_rep['subsets']['all']['onset_f1_50ms']:.4f}" if r.eval_rep else "—"),
        ("All 14 Note+Off F1", lambda r: f"{r.eval_rep['subsets']['all']['note_offset_f1']:.4f}" if r.eval_rep else "—"),
        ("Hold Complete / Unint.", lambda r: f"{r.eval_rep['subsets']['all']['hold_complete_rate']*100:.1f}% / {r.eval_rep['subsets']['all']['uninterrupted_hold_rate']*100:.1f}%" if r.eval_rep else "—"),
        ("ZS Hanon 16–20 F1", lambda r: f"{r.eval_rep['subsets']['zero_shot_hanon']['frame_f1']:.4f}" if r.eval_rep else "—"),
        ("ZS Hanon Onset@50ms", lambda r: f"{r.eval_rep['subsets']['zero_shot_hanon']['onset_f1_50ms']:.4f}" if r.eval_rep else "—"),
        ("ZS P2 F1 / On50", lambda r: f"{r.eval_rep['subsets']['zero_shot_p2']['frame_f1']:.4f} / {r.eval_rep['subsets']['zero_shot_p2']['onset_f1_50ms']:.4f}" if r.eval_rep else "—"),
        ("`hanon_18_eb` F1", lambda r: _piece_metric(r.eval_rep, "hanon_18_eb", "frame_f1")),
        ("`zs_chords_d` F1", lambda r: _piece_metric(r.eval_rep, "zs_chords_d", "frame_f1")),
        ("Wrist mm/note", lambda r: f"{r.eval_rep['subsets']['all']['wrist_mm_per_note']:.2f}" if r.eval_rep else "—"),
        ("D2 Total Extra", lambda r: f"{_d2_sum(r.eval_rep)['total']:.1f}" if r.eval_rep else "—"),
        ("D2 Neighbor / Retrig", lambda r: f"{_d2_sum(r.eval_rep)['neighbor_fp_count']:.1f} / {_d2_sum(r.eval_rep)['retrigger_count']:.1f}" if r.eval_rep else "—"),
        ("D2 Timing / Tail / Other", lambda r: f"{_d2_sum(r.eval_rep)['timing_miss_count']:.1f} / {_d2_sum(r.eval_rep)['release_tail_count']:.1f} / {_d2_sum(r.eval_rep)['other_fp_count']:.1f}" if r.eval_rep else "—"),
        ("D4 mis_act h=8 (all / blk)", lambda r: f"{r.diag_rep['D4_coordinate_mismatch']['by_horizon'][-1]['mismatch_actual_pct']:.1f}% / {r.diag_rep['D4_coordinate_mismatch']['by_group']['p2_black']['mismatch_h8_pct']:.1f}%" if r.diag_rep else "—"),
        ("D5 frozen I_η R²", lambda r: f"{r.diag_rep['D5_inverse_decodability']['frozen_I_on_rollout']['r2']:.4f}" if r.diag_rep else "—"),
        ("D6 cos / mahal", lambda r: f"{r.diag_rep['D6_intent_shift']['goal_vs_phys']['all']['cos_with_real_dz']:.3f} / {r.diag_rep['D6_intent_shift']['goal_vs_phys']['all']['mahal_mean']:.1f}" if r.diag_rep else "—"),
        ("Bio min_sep (mean/p05 mm)", lambda r: f"{r.biomech_rep['summary']['min_sep_mean_mm']:.1f} / {r.biomech_rep['summary']['min_sep_p05_mm']:.1f}" if r.biomech_rep else "—"),
        ("Bio overlap<12mm / cross", lambda r: f"{r.biomech_rep['summary']['overlap_lt12mm_pct']:.1f}% / {r.biomech_rep['summary']['crossing_pct']:.1f}%" if r.biomech_rep else "—"),
        ("Bio idle_vel / abd_rms", lambda r: f"{r.biomech_rep['summary']['idle_finger_vel']:.3f} / {r.biomech_rep['summary']['abd_rms']:.3f}" if r.biomech_rep else "—"),
    ]
    lines = [header, sep]
    for name, fn in rows:
        lines.append(f"| {name} | " + " | ".join(fn(r) for r in runs) + " |")
    return "\n".join(lines)


def run_benchmark(
    ckpt: str = "checkpoints/piano_88key_jepa_rl.pt",
    tag: str = "latest",
    suites: list[str] | None = None,
    trials: int = 5,
    wrist_jitter_mm: float = 15.0,
    seed: int = 42,
    ckpt_dir: str = "checkpoints",
    save_default: bool = True,
) -> dict[str, Any]:
    suite_names = suites or ["eval", "diag", "biomech"]
    out_dir = Path(ckpt_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    eval_out = str(out_dir / ("eval_report_88key.json" if save_default else f"eval_report_88key_{tag}.json"))
    diag_out = str(out_dir / ("diagnostics_88key.json" if save_default else f"diagnostics_88key_{tag}.json"))

    ctx: dict[str, Any] = {
        "ckpt": ckpt,
        "tag": tag,
        "eval_out": eval_out,
        "diag_out": diag_out,
        "trials": trials,
        "wrist_jitter_mm": wrist_jitter_mm,
        "seed": seed,
    }
    t0 = time.perf_counter()
    bundle: dict[str, Any] = {"tag": tag, "ckpt": ckpt, "suites": suite_names}
    for name in suite_names:
        if name not in SUITE_REGISTRY:
            raise ValueError(f"Unknown suite '{name}'. Available: {sorted(SUITE_REGISTRY)}")
        print(f"\n=== Running benchmark suite: {name} (tag={tag}) ===")
        bundle[name] = SUITE_REGISTRY[name](ctx)

    bundle["elapsed_sec"] = round(time.perf_counter() - t0, 2)
    bundle_path = out_dir / f"benchmark_{tag}.json"
    bundle_path.write_text(json.dumps(bundle, indent=2, ensure_ascii=False), encoding="utf-8")

    # Also store tagged eval/diag copies when save_default=True
    if save_default and tag not in {"latest", "default"}:
        if "eval" in bundle:
            (out_dir / f"eval_report_88key_{tag}.json").write_text(
                json.dumps(bundle["eval"], indent=2, ensure_ascii=False), encoding="utf-8"
            )
        if "diag" in bundle:
            (out_dir / f"diagnostics_88key_{tag}.json").write_text(
                json.dumps(bundle["diag"], indent=2, ensure_ascii=False), encoding="utf-8"
            )
    print(f"\nSaved unified benchmark bundle -> {bundle_path} ({bundle['elapsed_sec']:.1f}s)")
    return bundle


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Unified 88-Key Piano-JEPA Benchmark Suite")
    parser.add_argument("--ckpt", type=str, default="checkpoints/piano_88key_jepa_rl.pt")
    parser.add_argument("--tag", type=str, default="latest")
    parser.add_argument("--suites", type=str, default="eval,diag,biomech")
    parser.add_argument("--trials", type=int, default=5)
    parser.add_argument("--wrist-jitter-mm", type=float, default=15.0)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--no-default", action="store_true")
    parser.add_argument("--compare", nargs="*", default=None, help="Tags to compare side-by-side (e.g. --compare e3 e4a e4b)")
    args = parser.parse_args()

    if args.compare:
        runs = [load_run(t) for t in args.compare]
        print(format_comparison_table(runs))
    else:
        suites = [s.strip() for s in args.suites.split(",") if s.strip()]
        run_benchmark(
            ckpt=args.ckpt,
            tag=args.tag,
            suites=suites,
            trials=args.trials,
            wrist_jitter_mm=args.wrist_jitter_mm,
            seed=args.seed,
            save_default=not args.no_default,
        )
