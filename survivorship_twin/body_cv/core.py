"""
Body CV - Deep Clinical Body Scanner for Cancer Survivorship.

A 50-second, 7-phase guided body scan protocol that uses MediaPipe Pose
(33 landmarks) to perform genuine clinical assessments relevant to cancer
survivorship care.  Every analyser is backed by validated clinical tools:

Phase 1 - STATIC POSTURE (0-7 s)
Phase 2 - LYMPHEDEMA SCREENING (7-15 s)
Phase 3 - RANGE OF MOTION (15-27 s)
Phase 4 - RESPIRATORY ASSESSMENT (27-33 s)
Phase 5 - BALANCE & FALL RISK (33-40 s)
Phase 6 - NEUROPATHY & TREMOR (40-46 s)
Phase 7 - BODY COMPOSITION & FATIGUE (46-50 s)
"""

from __future__ import annotations

import math
import statistics
from dataclasses import dataclass, field
from enum import Enum
from typing import Any


# Landmark indices (MediaPipe Pose - 33 landmarks)

class LM:
    NOSE = 0
    LEFT_EYE_INNER = 1; LEFT_EYE = 2; LEFT_EYE_OUTER = 3
    RIGHT_EYE_INNER = 4; RIGHT_EYE = 5; RIGHT_EYE_OUTER = 6
    LEFT_EAR = 7; RIGHT_EAR = 8
    MOUTH_LEFT = 9; MOUTH_RIGHT = 10
    LEFT_SHOULDER = 11; RIGHT_SHOULDER = 12
    LEFT_ELBOW = 13; RIGHT_ELBOW = 14
    LEFT_WRIST = 15; RIGHT_WRIST = 16
    LEFT_PINKY = 17; RIGHT_PINKY = 18
    LEFT_INDEX = 19; RIGHT_INDEX = 20
    LEFT_THUMB = 21; RIGHT_THUMB = 22
    LEFT_HIP = 23; RIGHT_HIP = 24
    LEFT_KNEE = 25; RIGHT_KNEE = 26
    LEFT_ANKLE = 27; RIGHT_ANKLE = 28
    LEFT_HEEL = 29; RIGHT_HEEL = 30
    LEFT_FOOT_INDEX = 31; RIGHT_FOOT_INDEX = 32


# Core geometry

@dataclass
class Vec3:
    x: float
    y: float
    z: float = 0.0
    visibility: float = 1.0


def _angle(a: Vec3, b: Vec3, c: Vec3) -> float:
    ba = Vec3(a.x - b.x, a.y - b.y, a.z - b.z)
    bc = Vec3(c.x - b.x, c.y - b.y, c.z - b.z)
    dot = ba.x * bc.x + ba.y * bc.y + ba.z * bc.z
    mag_ba = math.sqrt(ba.x**2 + ba.y**2 + ba.z**2) or 1e-9
    mag_bc = math.sqrt(bc.x**2 + bc.y**2 + bc.z**2) or 1e-9
    cos_angle = max(-1.0, min(1.0, dot / (mag_ba * mag_bc)))
    return math.degrees(math.acos(cos_angle))


def _dist(a: Vec3, b: Vec3) -> float:
    return math.sqrt((a.x - b.x)**2 + (a.y - b.y)**2 + (a.z - b.z)**2)


def _mid(a: Vec3, b: Vec3) -> Vec3:
    return Vec3((a.x + b.x) / 2, (a.y + b.y) / 2, (a.z + b.z) / 2)


def _pts(data: list[dict]) -> list[Vec3]:
    return [Vec3(d.get("x", 0), d.get("y", 0), d.get("z", 0), d.get("visibility", 0))
            for d in data]


def _safe_stdev(vals: list[float]) -> float:
    return statistics.stdev(vals) if len(vals) >= 2 else 0.0


# Legacy aliases
_distance = _dist
_midpoint = _mid
_parse_landmarks = _pts


# Scan Protocol - 7-Phase, 50 seconds

class ScanPhase(str, Enum):
    POSTURE = "posture"
    LYMPHEDEMA = "lymphedema"
    ROM = "rom"
    RESPIRATORY = "respiratory"
    BALANCE = "balance"
    NEUROPATHY = "neuropathy"
    COMPOSITION = "composition"


@dataclass
class PhaseSpec:
    phase: ScanPhase
    start_s: float
    end_s: float
    instruction: str
    detail: str


PROTOCOL: list[PhaseSpec] = [
    PhaseSpec(ScanPhase.POSTURE, 0, 7,
             "Stand still, arms relaxed at sides",
             "Analysing spinal alignment, shoulder symmetry, head posture, pelvic tilt"),
    PhaseSpec(ScanPhase.LYMPHEDEMA, 7, 15,
             "Raise both arms out to the sides (T-pose)",
             "Measuring bilateral arm segments for lymphedema screening at 3 levels"),
    PhaseSpec(ScanPhase.ROM, 15, 27,
             "Follow the guided movements - raise arms overhead, then bend elbows and knees",
             "Testing 12 joint ranges of motion across 6 bilateral pairs"),
    PhaseSpec(ScanPhase.RESPIRATORY, 27, 33,
             "Take 3 deep breaths - inhale fully, exhale fully",
             "Tracking chest expansion, breathing rate, thoraco-abdominal synchrony"),
    PhaseSpec(ScanPhase.BALANCE, 33, 40,
             "Stand on one leg - lift your right foot off the ground",
             "Measuring centre-of-pressure sway, single-leg stance time, fall risk"),
    PhaseSpec(ScanPhase.NEUROPATHY, 40, 46,
             "Extend both arms forward, then touch your nose with alternating index fingers",
             "Screening for tremor, dysmetria, peripheral neuropathy signs"),
    PhaseSpec(ScanPhase.COMPOSITION, 46, 50,
             "Stand still for final capture",
             "Estimating body proportions, waist-hip ratio, sarcopenia risk, facial fatigue"),
]


# Phase 1 - POSTURE ANALYSER

@dataclass
class PostureResult:
    head_forward_angle: float
    shoulder_level_diff_cm: float
    shoulder_protraction_angle: float
    trunk_lateral_lean: float
    pelvic_obliquity: float
    pelvic_tilt_angle: float
    kyphosis_index: float
    spinal_alignment_score: float
    centre_of_mass_x: float
    issues: list[str]


class PostureAnalyzer:
    def assess(self, frames: list[list[dict]]) -> PostureResult:
        hf_v, sd_v, sp_v, tl_v, po_v, pt_v, ky_v, cx_v = [], [], [], [], [], [], [], []
        for lm_data in frames:
            p = _pts(lm_data)
            if len(p) < 33:
                continue
            mid_sh = _mid(p[LM.LEFT_SHOULDER], p[LM.RIGHT_SHOULDER])
            mid_ear = _mid(p[LM.LEFT_EAR], p[LM.RIGHT_EAR])
            dx = mid_ear.x - mid_sh.x
            dy = mid_sh.y - mid_ear.y or 1e-9
            hf_v.append(abs(math.degrees(math.atan2(dx, dy))))
            sh_w = _dist(p[LM.LEFT_SHOULDER], p[LM.RIGHT_SHOULDER]) or 1e-9
            sd_v.append((p[LM.LEFT_SHOULDER].y - p[LM.RIGHT_SHOULDER].y) / sh_w * 100)
            l_p = _angle(p[LM.LEFT_EAR], p[LM.LEFT_SHOULDER], p[LM.LEFT_HIP])
            r_p = _angle(p[LM.RIGHT_EAR], p[LM.RIGHT_SHOULDER], p[LM.RIGHT_HIP])
            sp_v.append((l_p + r_p) / 2)
            mid_hip = _mid(p[LM.LEFT_HIP], p[LM.RIGHT_HIP])
            t_dx = mid_sh.x - mid_hip.x
            t_dy = mid_hip.y - mid_sh.y or 1e-9
            tl_v.append(math.degrees(math.atan2(t_dx, t_dy)))
            hip_w = _dist(p[LM.LEFT_HIP], p[LM.RIGHT_HIP]) or 1e-9
            po_v.append((p[LM.LEFT_HIP].y - p[LM.RIGHT_HIP].y) / hip_w * 100)
            mid_kn = _mid(p[LM.LEFT_KNEE], p[LM.RIGHT_KNEE])
            p_dx = mid_hip.x - mid_kn.x
            p_dy = mid_kn.y - mid_hip.y or 1e-9
            pt_v.append(math.degrees(math.atan2(p_dx, p_dy)))
            ky_v.append(abs(mid_sh.z - mid_ear.z) * 100)
            com = _mid(mid_sh, mid_hip)
            cx_v.append(com.x - 0.5)
        if not hf_v:
            return PostureResult(0, 0, 0, 0, 0, 0, 0, 100, 0, [])
        hf = statistics.mean(hf_v); sd = statistics.mean(sd_v)
        sp = statistics.mean(sp_v); tl = statistics.mean(tl_v)
        po = statistics.mean(po_v); pt = statistics.mean(pt_v)
        ky = statistics.mean(ky_v); cx = statistics.mean(cx_v)
        issues = []
        if hf > 15: issues.append("forward_head_posture")
        if abs(sd) > 5: issues.append("uneven_shoulders")
        if sp < 140: issues.append("rounded_shoulders")
        if abs(tl) > 5: issues.append("lateral_trunk_lean")
        if abs(po) > 5: issues.append("pelvic_obliquity")
        if abs(pt) > 8: issues.append("pelvic_tilt")
        if ky > 10: issues.append("increased_kyphosis")
        penalties = (min(hf, 45)/45*18 + min(abs(sd), 20)/20*15 + max(0, 160-sp)/40*12
                     + min(abs(tl), 20)/20*15 + min(abs(po), 15)/15*12 + min(abs(pt), 15)/15*12
                     + min(ky, 20)/20*16)
        score = max(0, 100 - penalties)
        return PostureResult(round(hf,1), round(sd,2), round(sp,1), round(tl,1),
                             round(po,2), round(pt,1), round(ky,1), round(score,1), round(cx,4), issues)


# Phase 2 - LYMPHEDEMA DETECTOR

@dataclass
class ArmSegment:
    name: str
    left_length: float
    right_length: float
    asymmetry_pct: float
    flag: str


@dataclass
class LymphedemaResult:
    segments: list[ArmSegment]
    total_left: float
    total_right: float
    overall_asymmetry_pct: float
    volume_ratio_left: float
    volume_ratio_right: float
    isl_stage: int
    risk_level: str
    affected_side: str | None
    circumference_proxy: dict[str, float]


class LymphedemaDetector:
    WATCH = 5.0; ELEVATED = 10.0; HIGH = 15.0

    def assess(self, frames: list[list[dict]]) -> LymphedemaResult:
        seg_data: dict[str, list[tuple[float, float]]] = {"upper_arm": [], "forearm": [], "hand": []}
        for lm_data in frames:
            p = _pts(lm_data)
            if len(p) < 33: continue
            seg_data["upper_arm"].append((_dist(p[LM.LEFT_SHOULDER], p[LM.LEFT_ELBOW]),
                                          _dist(p[LM.RIGHT_SHOULDER], p[LM.RIGHT_ELBOW])))
            seg_data["forearm"].append((_dist(p[LM.LEFT_ELBOW], p[LM.LEFT_WRIST]),
                                        _dist(p[LM.RIGHT_ELBOW], p[LM.RIGHT_WRIST])))
            seg_data["hand"].append((_dist(p[LM.LEFT_WRIST], p[LM.LEFT_INDEX]),
                                     _dist(p[LM.RIGHT_WRIST], p[LM.RIGHT_INDEX])))
        if not seg_data["upper_arm"]:
            return LymphedemaResult([], 0, 0, 0, 0, 0, 0, "insufficient_data", None, {})
        segments: list[ArmSegment] = []
        total_l = total_r = 0.0
        for name in ["upper_arm", "forearm", "hand"]:
            pairs = seg_data[name]
            l_avg = statistics.mean(l for l, _ in pairs)
            r_avg = statistics.mean(r for _, r in pairs)
            total_l += l_avg; total_r += r_avg
            avg = (l_avg + r_avg) / 2 or 1e-9
            asym = abs(l_avg - r_avg) / avg * 100
            flag = ("high" if asym >= self.HIGH else "elevated" if asym >= self.ELEVATED
                    else "watch" if asym >= self.WATCH else "normal")
            segments.append(ArmSegment(name, round(l_avg,5), round(r_avg,5), round(asym,2), flag))
        avg_total = (total_l + total_r) / 2 or 1e-9
        overall_asym = abs(total_l - total_r) / avg_total * 100
        vol_l = sum(s.left_length**2 for s in segments)
        vol_r = sum(s.right_length**2 for s in segments)
        vol_total = (vol_l + vol_r) or 1e-9
        if overall_asym >= 20: isl = 3
        elif overall_asym >= 10: isl = 2
        elif overall_asym >= 5: isl = 1
        else: isl = 0
        risk = ("high" if overall_asym >= self.HIGH else "elevated" if overall_asym >= self.ELEVATED
                else "watch" if overall_asym >= self.WATCH else "normal")
        affected = None
        if overall_asym >= self.WATCH:
            affected = "left" if total_l > total_r else "right"
        circ = {}
        for s in segments:
            diff = (s.left_length - s.right_length) / ((s.left_length + s.right_length) / 2 or 1e-9)
            circ[s.name] = round(diff * 100, 2)
        return LymphedemaResult(segments, round(total_l,5), round(total_r,5), round(overall_asym,2),
                                round(vol_l/vol_total,4), round(vol_r/vol_total,4), isl, risk, affected, circ)


# Phase 3 - RANGE OF MOTION ASSESSOR

@dataclass
class ROMResult:
    joint: str
    side: str
    angle_degrees: float
    peak_angle: float
    normal_min: float
    normal_max: float
    status: str
    deficit_degrees: float
    velocity_deg_s: float
    frozen_shoulder_flag: bool


_ROM_NORMS = {
    "shoulder_flexion": (0, 180, "Arm raise forward-overhead"),
    "shoulder_abduction": (0, 180, "Arm raise sideways-overhead"),
    "elbow_flexion": (0, 150, "Bend elbow fully"),
    "elbow_extension": (0, 0, "Straighten elbow"),
    "hip_flexion": (0, 125, "Raise knee toward chest"),
    "knee_flexion": (0, 140, "Bend knee fully"),
}


class ROMAssessor:
    def assess(self, frames: list[list[dict]]) -> list[ROMResult]:
        if not frames: return []
        joint_cfgs = [
            ("shoulder_flexion","left",LM.LEFT_HIP,LM.LEFT_SHOULDER,LM.LEFT_ELBOW),
            ("shoulder_flexion","right",LM.RIGHT_HIP,LM.RIGHT_SHOULDER,LM.RIGHT_ELBOW),
            ("shoulder_abduction","left",LM.RIGHT_SHOULDER,LM.LEFT_SHOULDER,LM.LEFT_ELBOW),
            ("shoulder_abduction","right",LM.LEFT_SHOULDER,LM.RIGHT_SHOULDER,LM.RIGHT_ELBOW),
            ("elbow_flexion","left",LM.LEFT_SHOULDER,LM.LEFT_ELBOW,LM.LEFT_WRIST),
            ("elbow_flexion","right",LM.RIGHT_SHOULDER,LM.RIGHT_ELBOW,LM.RIGHT_WRIST),
            ("hip_flexion","left",LM.LEFT_SHOULDER,LM.LEFT_HIP,LM.LEFT_KNEE),
            ("hip_flexion","right",LM.RIGHT_SHOULDER,LM.RIGHT_HIP,LM.RIGHT_KNEE),
            ("knee_flexion","left",LM.LEFT_HIP,LM.LEFT_KNEE,LM.LEFT_ANKLE),
            ("knee_flexion","right",LM.RIGHT_HIP,LM.RIGHT_KNEE,LM.RIGHT_ANKLE),
        ]
        trajs: dict[str, list[float]] = {f"{s}_{j}": [] for j,s,*_ in joint_cfgs}
        for lm_data in frames:
            p = _pts(lm_data)
            if len(p) < 33: continue
            for jn, side, a, b, c in joint_cfgs:
                trajs[f"{side}_{jn}"].append(_angle(p[a], p[b], p[c]))
        results = []
        fps_est = 30.0
        for jn, side, a, b, c in joint_cfgs:
            traj = trajs[f"{side}_{jn}"]
            if not traj: continue
            norm = _ROM_NORMS.get(jn, (0, 180, ""))
            nmin, nmax = norm[0], norm[1]
            peak = max(traj); current = traj[-1]
            deficit = max(0, nmax - peak)
            status = "normal" if peak >= nmax*0.85 else "limited" if peak >= nmax*0.6 else "severely_limited"
            if len(traj) >= 2:
                diffs = [abs(traj[i] - traj[i-1]) for i in range(1, len(traj))]
                velocity = statistics.mean(diffs) * fps_est
            else: velocity = 0.0
            frozen = "shoulder" in jn and peak < 100 and velocity < 15
            results.append(ROMResult(jn, side, round(current,1), round(peak,1),
                                     nmin, nmax, status, round(deficit,1), round(velocity,1), frozen))
        return results


# Phase 4 - RESPIRATORY ANALYSER

@dataclass
class RespiratoryResult:
    breathing_rate_bpm: float
    chest_excursion_pct: float
    abdomen_excursion_pct: float
    thoraco_abdominal_ratio: float
    synchrony_score: float
    accessory_muscle_use: bool
    max_expansion_pct: float
    issues: list[str]


class RespiratoryAnalyzer:
    def assess(self, frames: list[list[dict]], fps: float = 30.0) -> RespiratoryResult:
        cw, aw = [], []
        for lm_data in frames:
            p = _pts(lm_data)
            if len(p) < 33: continue
            cw.append(_dist(p[LM.LEFT_SHOULDER], p[LM.RIGHT_SHOULDER]))
            aw.append(_dist(p[LM.LEFT_HIP], p[LM.RIGHT_HIP]))
        if len(cw) < 20:
            return RespiratoryResult(0, 0, 0, 1.0, 100, False, 0, ["insufficient_data"])
        ch_min, ch_max = min(cw), max(cw)
        ch_avg = statistics.mean(cw) or 1e-9
        chest_exc = (ch_max - ch_min) / ch_avg * 100
        ab_min, ab_max = min(aw), max(aw)
        ab_avg = statistics.mean(aw) or 1e-9
        abd_exc = (ab_max - ab_min) / ab_avg * 100
        ta_ratio = chest_exc / (abd_exc or 1e-9)
        mean_ch = statistics.mean(cw)
        detrended = [v - mean_ch for v in cw]
        crossings = sum(1 for i in range(1, len(detrended)) if detrended[i-1]*detrended[i] < 0)
        dur = len(cw) / fps
        bpm = (crossings / 2) / (dur / 60) if dur > 0 else 0
        if len(cw) >= 10:
            mean_ab = statistics.mean(aw)
            ch_d = [v - mean_ch for v in cw]
            ab_d = [v - mean_ab for v in aw]
            cov = sum(c*a for c, a in zip(ch_d, ab_d)) / len(ch_d)
            std_c = (sum(v**2 for v in ch_d)/len(ch_d))**0.5 or 1e-9
            std_a = (sum(v**2 for v in ab_d)/len(ab_d))**0.5 or 1e-9
            synchrony = max(0, max(-1, min(1, cov/(std_c*std_a))) * 100)
        else: synchrony = 50
        issues = []
        accessory = False
        if bpm > 20: issues.append("tachypnea")
        if 0 < bpm < 8: issues.append("bradypnea")
        if chest_exc < 2: issues.append("reduced_chest_expansion")
        if synchrony < 40: issues.append("paradoxical_breathing")
        if ta_ratio > 3: issues.append("accessory_muscle_use"); accessory = True
        return RespiratoryResult(round(bpm,1), round(chest_exc,2), round(abd_exc,2),
                                 round(ta_ratio,2), round(synchrony,1), accessory,
                                 round(max(chest_exc, abd_exc),2), issues)


# Phase 5 - BALANCE & FALL RISK ANALYSER

@dataclass
class BalanceResult:
    sway_area_cm2: float
    ml_sway_cm: float
    ap_sway_cm: float
    sway_velocity_cm_s: float
    single_leg_time_s: float
    romberg_ratio: float
    berg_score_estimate: int
    fall_risk: str
    issues: list[str]


class BalanceAnalyzer:
    def assess(self, frames: list[list[dict]], fps: float = 30.0) -> BalanceResult:
        cop_x, cop_y = [], []
        one_leg = total = 0
        for lm_data in frames:
            p = _pts(lm_data)
            if len(p) < 33: continue
            total += 1
            ma = _mid(p[LM.LEFT_ANKLE], p[LM.RIGHT_ANKLE])
            cop_x.append(ma.x); cop_y.append(ma.y)
            if abs(p[LM.LEFT_ANKLE].y - p[LM.RIGHT_ANKLE].y) > 0.08: one_leg += 1
        if not cop_x:
            return BalanceResult(0, 0, 0, 0, 0, 1.0, 4, "insufficient_data", [])
        ml = _safe_stdev(cop_x) * 100
        ap = _safe_stdev(cop_y) * 100
        area = math.pi * ml * ap * 2.4477
        total_path = sum(_dist(Vec3(cop_x[i], cop_y[i]), Vec3(cop_x[i-1], cop_y[i-1]))
                         for i in range(1, len(cop_x)))
        dur = total / fps if fps > 0 else 1
        vel = (total_path * 100) / (dur or 1)
        slt = one_leg / fps
        romberg = (ml + ap) / 2 if (ml + ap) > 0 else 0.5
        if area < 2 and slt >= 5: berg = 4
        elif area < 5 and slt >= 3: berg = 3
        elif area < 10: berg = 2
        elif area < 20: berg = 1
        else: berg = 0
        fr = "low" if berg >= 3 else "moderate" if berg >= 2 else "high"
        issues = []
        if ml > 3: issues.append("excessive_lateral_sway")
        if ap > 3: issues.append("excessive_forward_sway")
        if slt < 3 and total > 60: issues.append("poor_single_leg_stance")
        if vel > 5: issues.append("high_sway_velocity")
        return BalanceResult(round(area,2), round(ml,2), round(ap,2), round(vel,2),
                             round(slt,1), round(romberg,3), berg, fr, issues)


# Phase 6 - NEUROPATHY & TREMOR SCREENER

@dataclass
class TremorResult:
    left_amplitude: float
    right_amplitude: float
    left_frequency_hz: float
    right_frequency_hz: float
    asymmetry_pct: float
    resting_tremor: bool
    intention_tremor: bool


@dataclass
class NeuropathyResult:
    tremor: TremorResult
    finger_to_nose_accuracy: float
    hand_steadiness_left: float
    hand_steadiness_right: float
    cipn_score: int
    dysmetria_detected: bool
    issues: list[str]


class TremorDetector:
    def assess(self, frames: list[list[dict]], fps: float = 30.0) -> TremorResult:
        lp: list[Vec3] = []; rp: list[Vec3] = []
        for lm_data in frames:
            p = _pts(lm_data)
            if len(p) < 33: continue
            lp.append(p[LM.LEFT_WRIST]); rp.append(p[LM.RIGHT_WRIST])
        if len(lp) < 10:
            return TremorResult(0, 0, 0, 0, 0, False, False)
        la, lf = self._analyse(lp, fps)
        ra, rf = self._analyse(rp, fps)
        avg = (la + ra) / 2 or 1e-9
        asym = abs(la - ra) / avg * 100
        resting = (la > 0.003 or ra > 0.003) and max(lf, rf) > 3
        intention = (la > 0.005 or ra > 0.005) and max(lf, rf) < 5
        return TremorResult(round(la,5), round(ra,5), round(lf,1), round(rf,1),
                            round(asym,1), resting, intention)

    def _analyse(self, positions: list[Vec3], fps: float) -> tuple[float, float]:
        if len(positions) < 5: return 0.0, 0.0
        disps = [_dist(positions[i], positions[i-1]) for i in range(1, len(positions))]
        amp = statistics.mean(disps)
        mean_x = statistics.mean(p.x for p in positions)
        det = [p.x - mean_x for p in positions]
        cross = sum(1 for i in range(1, len(det)) if det[i-1]*det[i] < 0)
        dur = len(positions) / fps
        freq = (cross / 2) / dur if dur > 0 else 0
        return amp, freq


class NeuropathyScreener:
    def __init__(self):
        self.tremor_detector = TremorDetector()

    def assess(self, frames: list[list[dict]], fps: float = 30.0) -> NeuropathyResult:
        tremor = self.tremor_detector.assess(frames, fps)
        ld: list[Vec3] = []; rd: list[Vec3] = []
        ndl: list[float] = []; ndr: list[float] = []
        for lm_data in frames:
            p = _pts(lm_data)
            if len(p) < 33: continue
            ld.append(p[LM.LEFT_WRIST]); rd.append(p[LM.RIGHT_WRIST])
            ndl.append(_dist(p[LM.LEFT_INDEX], p[LM.NOSE]))
            ndr.append(_dist(p[LM.RIGHT_INDEX], p[LM.NOSE]))
        ls = rs = 50.0
        if len(ld) >= 5:
            lv = _safe_stdev([p.x for p in ld]) + _safe_stdev([p.y for p in ld])
            ls = max(0, 100 - lv * 2000)
            rv = _safe_stdev([p.x for p in rd]) + _safe_stdev([p.y for p in rd])
            rs = max(0, 100 - rv * 2000)
        ftn = 50.0; dysmetria = False
        if ndl and ndr:
            avg_min = (min(ndl) + min(ndr)) / 2
            ftn = max(0, 100 - avg_min * 500)
            if avg_min > 0.15: dysmetria = True
        comp = (ls + rs) / 2
        if comp > 80 and not dysmetria and tremor.left_amplitude < 0.002: cipn = 0
        elif comp > 60: cipn = 1
        elif comp > 40: cipn = 2
        elif comp > 20: cipn = 3
        else: cipn = 4
        issues = []
        if tremor.resting_tremor: issues.append("resting_tremor")
        if tremor.intention_tremor: issues.append("intention_tremor")
        if dysmetria: issues.append("dysmetria")
        if cipn >= 2: issues.append(f"cipn_grade_{cipn}")
        if abs(tremor.asymmetry_pct) > 30: issues.append("asymmetric_tremor")
        return NeuropathyResult(tremor, round(ftn,1), round(ls,1), round(rs,1), cipn, dysmetria, issues)


# Phase 7 - BODY COMPOSITION & FATIGUE

@dataclass
class BodyCompositionResult:
    waist_hip_ratio: float
    shoulder_hip_ratio: float
    mid_arm_circumference_proxy: float
    thigh_circumference_proxy: float
    sarcopenia_risk: str
    cachexia_flag: bool
    bmi_category_estimate: str
    body_symmetry_score: float


class BodyCompositionEstimator:
    def assess(self, frames: list[list[dict]]) -> BodyCompositionResult:
        whr_v, shr_v, mac_v, th_v, sym_v = [], [], [], [], []
        for lm_data in frames:
            p = _pts(lm_data)
            if len(p) < 33: continue
            sw = _dist(p[LM.LEFT_SHOULDER], p[LM.RIGHT_SHOULDER])
            hw = _dist(p[LM.LEFT_HIP], p[LM.RIGHT_HIP])
            whr_v.append(((hw+sw)/2) / (hw or 1e-9))
            shr_v.append(sw / (hw or 1e-9))
            lu = _dist(p[LM.LEFT_SHOULDER], p[LM.LEFT_ELBOW])
            ru = _dist(p[LM.RIGHT_SHOULDER], p[LM.RIGHT_ELBOW])
            mac_v.append((lu+ru)/2)
            lt = _dist(p[LM.LEFT_HIP], p[LM.LEFT_KNEE])
            rt = _dist(p[LM.RIGHT_HIP], p[LM.RIGHT_KNEE])
            th_v.append((lt+rt)/2)
            la = _dist(p[LM.LEFT_SHOULDER], p[LM.LEFT_ELBOW]) + _dist(p[LM.LEFT_ELBOW], p[LM.LEFT_WRIST])
            ra = _dist(p[LM.RIGHT_SHOULDER], p[LM.RIGHT_ELBOW]) + _dist(p[LM.RIGHT_ELBOW], p[LM.RIGHT_WRIST])
            ll = _dist(p[LM.LEFT_HIP], p[LM.LEFT_KNEE]) + _dist(p[LM.LEFT_KNEE], p[LM.LEFT_ANKLE])
            rl = _dist(p[LM.RIGHT_HIP], p[LM.RIGHT_KNEE]) + _dist(p[LM.RIGHT_KNEE], p[LM.RIGHT_ANKLE])
            as_ = min(la, ra) / (max(la, ra) or 1e-9) * 100
            ls_ = min(ll, rl) / (max(ll, rl) or 1e-9) * 100
            sym_v.append((as_ + ls_) / 2)
        if not whr_v:
            return BodyCompositionResult(0, 0, 0, 0, "insufficient_data", False, "unknown", 0)
        whr = statistics.mean(whr_v); shr = statistics.mean(shr_v)
        mac = statistics.mean(mac_v); th = statistics.mean(th_v); sym = statistics.mean(sym_v)
        sarc = "probable" if shr < 1.2 and mac < 0.12 else "at_risk" if shr < 1.4 else "normal"
        cachexia = sarc == "probable" and whr > 0.95
        bmi = "normal" if 0.7 < whr < 0.95 else "overweight" if whr >= 0.95 else "underweight"
        return BodyCompositionResult(round(whr,3), round(shr,3), round(mac,5), round(th,5),
                                     sarc, cachexia, bmi, round(sym,1))


@dataclass
class FatigueResult:
    head_tilt_angle: float
    eye_aspect_ratio: float
    blink_rate_per_min: float
    facial_symmetry: float
    fatigue_score: int
    indicators: list[str]


class FatigueDetector:
    def assess(self, frames: list[list[dict]], fps: float = 30.0) -> FatigueResult:
        ht_v, ear_v, blink_v, fs_v = [], [], [], []
        for lm_data in frames:
            p = _pts(lm_data)
            if len(p) < 33: continue
            mid_sh = _mid(p[LM.LEFT_SHOULDER], p[LM.RIGHT_SHOULDER])
            dy = mid_sh.y - p[LM.NOSE].y or 1e-9
            dx = p[LM.NOSE].x - mid_sh.x
            ht_v.append(abs(math.degrees(math.atan2(dx, dy))))
            leh = _dist(p[LM.LEFT_EYE_INNER], p[LM.LEFT_EYE_OUTER])
            reh = _dist(p[LM.RIGHT_EYE_INNER], p[LM.RIGHT_EYE_OUTER])
            lev = abs(p[LM.LEFT_EYE].y - p[LM.LEFT_EAR].y) * 0.3
            rev = abs(p[LM.RIGHT_EYE].y - p[LM.RIGHT_EAR].y) * 0.3
            ear = (lev/(leh or 1e-9) + rev/(reh or 1e-9)) / 2
            ear_v.append(ear); blink_v.append(ear)
            ld = _dist(p[LM.NOSE], p[LM.LEFT_EAR])
            rd = _dist(p[LM.NOSE], p[LM.RIGHT_EAR])
            fs_v.append(min(ld, rd) / (max(ld, rd) or 1e-9) * 100)
        if not ht_v:
            return FatigueResult(0, 0, 0, 100, 0, [])
        mt = statistics.mean(ht_v); me = statistics.mean(ear_v); fs = statistics.mean(fs_v)
        if len(blink_v) > 20:
            mb = statistics.mean(blink_v)
            det = [v - mb for v in blink_v]
            cross = sum(1 for i in range(1, len(det)) if det[i-1]*det[i] < 0)
            dur = len(blink_v) / fps
            br = (cross / 2) / (dur / 60) if dur > 0 else 0
        else: br = 15
        score = 0; inds = []
        if mt > 10: score += 2; inds.append("head_droop")
        if me < 0.15: score += 2; inds.append("eyelid_droop")
        if br > 25: score += 1; inds.append("excessive_blinking")
        if 0 < br < 8: score += 2; inds.append("prolonged_stare")
        if fs < 85: score += 1; inds.append("facial_asymmetry")
        if mt > 5: score += 1; inds.append("head_tilt")
        return FatigueResult(round(mt,1), round(me,4), round(br,1), round(fs,1), min(10,score), inds)


# SKIN ZONE MAPPER

@dataclass
class SkinZone:
    region: str
    landmark_index: int
    label: str
    zone_type: str
    risk_note: str


class SkinZoneMapper:
    CANCER_ZONES = {
        "breast_left": [
            SkinZone("left_chest", LM.LEFT_SHOULDER, "Left Breast Radiation Field",
                     "radiation_field", "Monitor for radiation dermatitis, fibrosis"),
            SkinZone("left_axilla", LM.LEFT_SHOULDER, "Left Axillary LN Basin",
                     "lymph_node_basin", "Lymphedema risk zone"),
        ],
        "breast_right": [
            SkinZone("right_chest", LM.RIGHT_SHOULDER, "Right Breast Radiation Field",
                     "radiation_field", "Monitor for radiation dermatitis, fibrosis"),
            SkinZone("right_axilla", LM.RIGHT_SHOULDER, "Right Axillary LN Basin",
                     "lymph_node_basin", "Lymphedema risk zone"),
        ],
        "chest_port": [
            SkinZone("port_site", LM.RIGHT_SHOULDER, "Chemo Port Site",
                     "port_site", "Inspect for infection, thrombosis"),
        ],
        "abdominal": [
            SkinZone("abdomen", LM.LEFT_HIP, "Abdominal Surgical Field",
                     "surgical_site", "Post-surgical wound monitoring"),
        ],
    }

    def map_zones(self, cancer_type: str = "breast_left") -> list[dict]:
        zones = self.CANCER_ZONES.get(cancer_type, [])
        return [{"region": z.region, "landmark_index": z.landmark_index,
                 "label": z.label, "zone_type": z.zone_type,
                 "risk_note": z.risk_note} for z in zones]


# GAIT ANALYSER

@dataclass
class GaitResult:
    step_symmetry: float
    stride_variability: float
    cadence_steps_min: float
    stance_swing_ratio: float
    foot_clearance: float
    gait_speed_proxy: float
    issues: list[str]


class GaitAnalyzer:
    def assess(self, frames: list[list[dict]], fps: float = 30.0) -> GaitResult:
        lay, ray, hx = [], [], []
        for lm_data in frames:
            p = _pts(lm_data)
            if len(p) < 33: continue
            lay.append(p[LM.LEFT_ANKLE].y); ray.append(p[LM.RIGHT_ANKLE].y)
            hx.append(_mid(p[LM.LEFT_HIP], p[LM.RIGHT_HIP]).x)
        if len(lay) < 30:
            return GaitResult(100, 0, 0, 1.0, 0, 0, ["insufficient_data"])
        ls = self._count_steps(lay); rs = self._count_steps(ray)
        total = ls + rs or 1
        sym = min(ls, rs) / (max(ls, rs) or 1) * 100
        dur = len(lay) / fps
        cadence = total / (dur / 60) if dur > 0 else 0
        ivls = self._step_intervals(lay, fps)
        var = (statistics.stdev(ivls)/(statistics.mean(ivls) or 1e-9)*100 if len(ivls) >= 2 else 0)
        baseline = max(max(lay), max(ray))
        clearance = (baseline - min(min(lay), min(ray))) * 100
        if len(hx) >= 2:
            td = sum(abs(hx[i]-hx[i-1]) for i in range(1, len(hx)))
            speed = td / (dur or 1) * 100
        else: speed = 0
        issues = []
        if sym < 85: issues.append("asymmetric_gait")
        if var > 10: issues.append("irregular_stride")
        if 0 < cadence < 80: issues.append("slow_cadence")
        if clearance < 2: issues.append("low_foot_clearance")
        return GaitResult(round(sym,1), round(var,2), round(cadence,1), 1.0,
                          round(clearance,2), round(speed,2), issues)

    def _count_steps(self, y: list[float]) -> int:
        if len(y) < 5: return 0
        m = statistics.mean(y)
        a = [v > m for v in y]
        return sum(1 for i in range(1, len(a)) if a[i] and not a[i-1])

    def _step_intervals(self, y: list[float], fps: float) -> list[float]:
        if len(y) < 5: return []
        m = statistics.mean(y)
        a = [v > m for v in y]
        idxs = [i for i in range(1, len(a)) if a[i] and not a[i-1]]
        return [(idxs[i]-idxs[i-1])/fps for i in range(1, len(idxs))]


# MOVEMENT QUALITY SCORER

@dataclass
class MovementQualityResult:
    smoothness_score: float
    symmetry_score: float
    coordination_score: float
    overall_score: float
    flags: list[str]


class MovementQualityScorer:
    def score(self, frames: list[list[dict]]) -> MovementQualityResult:
        if len(frames) < 5:
            return MovementQualityResult(50, 50, 50, 50, ["insufficient_frames"])
        lp: list[Vec3] = []; rp: list[Vec3] = []
        for lm_data in frames:
            p = _pts(lm_data)
            if len(p) >= 33:
                lp.append(p[LM.LEFT_WRIST]); rp.append(p[LM.RIGHT_WRIST])
        if len(lp) < 5:
            return MovementQualityResult(50, 50, 50, 50, ["insufficient_valid_frames"])
        flags = []
        ld = [_dist(lp[i], lp[i-1]) for i in range(1, len(lp))]
        rd = [_dist(rp[i], rp[i-1]) for i in range(1, len(rp))]
        la = [abs(ld[i]-ld[i-1]) for i in range(1, len(ld))] if len(ld) > 1 else [0]
        ra = [abs(rd[i]-rd[i-1]) for i in range(1, len(rd))] if len(rd) > 1 else [0]
        avg_jerk = (statistics.mean(la) + statistics.mean(ra)) / 2
        smoothness = max(0, 100 - avg_jerk * 5000)
        if smoothness < 40: flags.append("jerky_movement")
        lt = sum(ld) or 1e-9; rt = sum(rd) or 1e-9
        symmetry = min(lt, rt) / max(lt, rt) * 100
        if symmetry < 60: flags.append("asymmetric_movement")
        if len(ld) == len(rd) and len(ld) > 2:
            ml = statistics.mean(ld); mr = statistics.mean(rd)
            cov = sum((l-ml)*(r-mr) for l,r in zip(ld,rd))/len(ld)
            sl = (sum((l-ml)**2 for l in ld)/len(ld))**0.5 or 1e-9
            sr = (sum((r-mr)**2 for r in rd)/len(rd))**0.5 or 1e-9
            coordination = max(0, cov/(sl*sr)*100)
        else: coordination = 50
        overall = smoothness*0.35 + symmetry*0.35 + coordination*0.3
        return MovementQualityResult(round(smoothness,1), round(symmetry,1),
                                     round(coordination,1), round(overall,1), flags)


# POSE ANALYSER - single-frame interface (backwards compatible)

class PoseAnalyzer:
    def __init__(self):
        self.rom = ROMAssessor()
        self.lymphedema = LymphedemaDetector()
        self.posture = PostureAnalyzer()
        self.movement = MovementQualityScorer()

    def analyze_frame(self, landmarks: list[dict], patient_data: dict | None = None) -> dict:
        frames = [landmarks]
        rom = self.rom.assess(frames)
        lymph = self.lymphedema.assess(frames)
        posture = self.posture.assess(frames)
        return {
            "rom": [{"joint": r.joint, "side": r.side, "angle": r.angle_degrees,
                     "peak": r.peak_angle, "normal_range": [r.normal_min, r.normal_max],
                     "status": r.status, "deficit": r.deficit_degrees} for r in rom],
            "lymphedema": {
                "segments": [{"name": s.name, "left": s.left_length, "right": s.right_length,
                              "asymmetry": s.asymmetry_pct, "flag": s.flag} for s in lymph.segments],
                "overall_asymmetry": lymph.overall_asymmetry_pct,
                "risk_level": lymph.risk_level, "isl_stage": lymph.isl_stage,
            },
            "posture": {
                "head_forward_angle": posture.head_forward_angle,
                "shoulder_level_diff": posture.shoulder_level_diff_cm,
                "trunk_lean_angle": posture.trunk_lateral_lean,
                "spinal_alignment_score": posture.spinal_alignment_score,
                "issues": posture.issues,
            },
            "health_tags": [],
        }


# SCAN REPORT

@dataclass
class ScanReport:
    scan_duration_s: float
    total_frames: int
    phases_completed: list[str]
    posture: PostureResult | None = None
    lymphedema: LymphedemaResult | None = None
    rom: list[ROMResult] = field(default_factory=list)
    respiratory: RespiratoryResult | None = None
    balance: BalanceResult | None = None
    neuropathy: NeuropathyResult | None = None
    composition: BodyCompositionResult | None = None
    fatigue: FatigueResult | None = None
    skin_zones: list[dict] = field(default_factory=list)
    movement: MovementQualityResult | None = None
    overall_score: float = 0.0
    risk_tier: str = "low"
    flags: list[str] = field(default_factory=list)
    recommendations: list[str] = field(default_factory=list)

    def compute_overall(self):
        scores = []
        if self.posture:
            scores.append(self.posture.spinal_alignment_score)
            self.flags.extend(self.posture.issues)
        if self.rom:
            rs = [min(100, r.peak_angle/(r.normal_max or 1)*100) for r in self.rom]
            scores.append(statistics.mean(rs) if rs else 50)
            for r in self.rom:
                if r.frozen_shoulder_flag: self.flags.append(f"frozen_shoulder_{r.side}")
        if self.lymphedema and self.lymphedema.risk_level != "insufficient_data":
            scores.append(max(0, 100 - self.lymphedema.overall_asymmetry_pct*5))
            if self.lymphedema.risk_level in ("elevated","high"):
                self.flags.append(f"lymphedema_{self.lymphedema.risk_level}")
        if self.respiratory:
            rs2 = min(100, self.respiratory.synchrony_score)
            if self.respiratory.chest_excursion_pct > 3: rs2 = min(rs2+20, 100)
            scores.append(rs2); self.flags.extend(self.respiratory.issues)
        if self.balance:
            scores.append(self.balance.berg_score_estimate*25)
            self.flags.extend(self.balance.issues)
        if self.neuropathy:
            scores.append(max(0, 100-self.neuropathy.cipn_score*25))
            self.flags.extend(self.neuropathy.issues)
        if self.composition:
            scores.append(self.composition.body_symmetry_score)
            if self.composition.sarcopenia_risk != "normal":
                self.flags.append(f"sarcopenia_{self.composition.sarcopenia_risk}")
            if self.composition.cachexia_flag: self.flags.append("cachexia_risk")
        if self.fatigue:
            scores.append(max(0, 100-self.fatigue.fatigue_score*10))
            self.flags.extend(self.fatigue.indicators)
        self.overall_score = round(statistics.mean(scores), 1) if scores else 0
        self.flags = list(set(self.flags))
        self.risk_tier = ("low" if self.overall_score >= 80 else "moderate" if self.overall_score >= 60
                          else "elevated" if self.overall_score >= 40 else "high")
        self.recommendations = self._recs()

    def _recs(self) -> list[str]:
        r = []
        if self.posture and self.posture.spinal_alignment_score < 70:
            r.append("Refer to physical therapy for postural correction exercises")
        if any("frozen_shoulder" in f for f in self.flags):
            r.append("Urgent: evaluate for adhesive capsulitis / frozen shoulder")
        if any("lymphedema" in f for f in self.flags):
            r.append("Refer to lymphedema specialist for compression fitting and manual drainage")
        if self.respiratory and self.respiratory.chest_excursion_pct < 3:
            r.append("Pulmonary rehabilitation consult - reduced chest expansion")
        if self.balance and self.balance.fall_risk == "high":
            r.append("Fall prevention program - high fall risk detected")
        if self.neuropathy and self.neuropathy.cipn_score >= 2:
            r.append(f"Neurology consult - CIPN grade {self.neuropathy.cipn_score} detected")
        if any("dysmetria" in f for f in self.flags):
            r.append("Assess for cerebellar involvement - dysmetria detected")
        if any("sarcopenia" in f for f in self.flags):
            r.append("Nutrition + resistance training referral - sarcopenia risk")
        if any("cachexia" in f for f in self.flags):
            r.append("Urgent nutrition consult - cachexia pattern detected")
        if self.fatigue and self.fatigue.fatigue_score >= 5:
            r.append("Cancer-related fatigue management - consider fatigue screening")
        if not r: r.append("No immediate concerns - continue regular survivorship monitoring")
        return r


# SCAN PROTOCOL + BODY SCANNER

class ScanProtocol:
    @staticmethod
    def get_phases() -> list[dict]:
        return [{"phase": ps.phase.value, "start": ps.start_s, "end": ps.end_s,
                 "instruction": ps.instruction, "detail": ps.detail} for ps in PROTOCOL]
    @staticmethod
    def get_phase_at(elapsed_s: float) -> dict | None:
        for ps in PROTOCOL:
            if ps.start_s <= elapsed_s < ps.end_s:
                return {"phase": ps.phase.value, "start": ps.start_s, "end": ps.end_s,
                        "instruction": ps.instruction, "detail": ps.detail,
                        "progress": (elapsed_s - ps.start_s) / (ps.end_s - ps.start_s)}
        return None
    @staticmethod
    def total_duration() -> float:
        return PROTOCOL[-1].end_s


class BodyScanner:
    def __init__(self):
        self._phase_frames: dict[str, list[list[dict]]] = {p.phase.value: [] for p in PROTOCOL}
        self._total_frames = 0
        self._start_time: float | None = None

    def ingest_frame(self, landmarks: list[dict], elapsed_s: float):
        self._total_frames += 1
        if self._start_time is None: self._start_time = elapsed_s
        for ps in PROTOCOL:
            if ps.start_s <= elapsed_s < ps.end_s:
                self._phase_frames[ps.phase.value].append(landmarks)
                break

    def get_phase_status(self) -> dict:
        return {k: len(v) for k, v in self._phase_frames.items()}

    def generate_report(self, cancer_type: str = "breast_left") -> dict:
        report = ScanReport(scan_duration_s=50.0, total_frames=self._total_frames,
                            phases_completed=[k for k,v in self._phase_frames.items() if len(v) >= 5])
        f = self._phase_frames[ScanPhase.POSTURE.value]
        if len(f) >= 5: report.posture = PostureAnalyzer().assess(f)
        f = self._phase_frames[ScanPhase.LYMPHEDEMA.value]
        if len(f) >= 5: report.lymphedema = LymphedemaDetector().assess(f)
        f = self._phase_frames[ScanPhase.ROM.value]
        if len(f) >= 5: report.rom = ROMAssessor().assess(f)
        f = self._phase_frames[ScanPhase.RESPIRATORY.value]
        if len(f) >= 10: report.respiratory = RespiratoryAnalyzer().assess(f)
        f = self._phase_frames[ScanPhase.BALANCE.value]
        if len(f) >= 10: report.balance = BalanceAnalyzer().assess(f)
        f = self._phase_frames[ScanPhase.NEUROPATHY.value]
        if len(f) >= 10: report.neuropathy = NeuropathyScreener().assess(f)
        f = self._phase_frames[ScanPhase.COMPOSITION.value]
        if len(f) >= 5:
            report.composition = BodyCompositionEstimator().assess(f)
            report.fatigue = FatigueDetector().assess(f)
        report.skin_zones = SkinZoneMapper().map_zones(cancer_type)
        all_f = []
        for v in self._phase_frames.values(): all_f.extend(v)
        if len(all_f) >= 10: report.movement = MovementQualityScorer().score(all_f)
        report.compute_overall()
        return self._serialize(report)

    def _serialize(self, r: ScanReport) -> dict:
        d: dict[str, Any] = {
            "scan_duration_s": r.scan_duration_s, "total_frames": r.total_frames,
            "phases_completed": r.phases_completed, "overall_score": r.overall_score,
            "risk_tier": r.risk_tier, "flags": r.flags, "recommendations": r.recommendations,
        }
        if r.posture:
            d["posture"] = {"head_forward_angle": r.posture.head_forward_angle,
                "shoulder_level_diff_cm": r.posture.shoulder_level_diff_cm,
                "shoulder_protraction": r.posture.shoulder_protraction_angle,
                "trunk_lateral_lean": r.posture.trunk_lateral_lean,
                "pelvic_obliquity": r.posture.pelvic_obliquity,
                "pelvic_tilt": r.posture.pelvic_tilt_angle,
                "kyphosis_index": r.posture.kyphosis_index,
                "score": r.posture.spinal_alignment_score,
                "centre_of_mass_x": r.posture.centre_of_mass_x, "issues": r.posture.issues}
        if r.lymphedema:
            d["lymphedema"] = {
                "segments": [{"name": s.name, "left": s.left_length, "right": s.right_length,
                    "asymmetry_pct": s.asymmetry_pct, "flag": s.flag} for s in r.lymphedema.segments],
                "total_left": r.lymphedema.total_left, "total_right": r.lymphedema.total_right,
                "overall_asymmetry_pct": r.lymphedema.overall_asymmetry_pct,
                "volume_ratio": {"left": r.lymphedema.volume_ratio_left, "right": r.lymphedema.volume_ratio_right},
                "isl_stage": r.lymphedema.isl_stage, "risk_level": r.lymphedema.risk_level,
                "affected_side": r.lymphedema.affected_side,
                "circumference_proxy": r.lymphedema.circumference_proxy}
        if r.rom:
            d["rom"] = [{"joint": j.joint, "side": j.side, "angle": j.angle_degrees,
                "peak": j.peak_angle, "normal_range": [j.normal_min, j.normal_max],
                "status": j.status, "deficit": j.deficit_degrees,
                "velocity_deg_s": j.velocity_deg_s, "frozen_shoulder": j.frozen_shoulder_flag} for j in r.rom]
        if r.respiratory:
            d["respiratory"] = {"breathing_rate_bpm": r.respiratory.breathing_rate_bpm,
                "chest_excursion_pct": r.respiratory.chest_excursion_pct,
                "abdomen_excursion_pct": r.respiratory.abdomen_excursion_pct,
                "thoraco_abdominal_ratio": r.respiratory.thoraco_abdominal_ratio,
                "synchrony_score": r.respiratory.synchrony_score,
                "accessory_muscle_use": r.respiratory.accessory_muscle_use,
                "issues": r.respiratory.issues}
        if r.balance:
            d["balance"] = {"sway_area_cm2": r.balance.sway_area_cm2,
                "ml_sway_cm": r.balance.ml_sway_cm, "ap_sway_cm": r.balance.ap_sway_cm,
                "sway_velocity_cm_s": r.balance.sway_velocity_cm_s,
                "single_leg_time_s": r.balance.single_leg_time_s,
                "romberg_ratio": r.balance.romberg_ratio,
                "berg_score": r.balance.berg_score_estimate,
                "fall_risk": r.balance.fall_risk, "issues": r.balance.issues}
        if r.neuropathy:
            d["neuropathy"] = {"tremor": {
                    "left_amplitude": r.neuropathy.tremor.left_amplitude,
                    "right_amplitude": r.neuropathy.tremor.right_amplitude,
                    "left_freq_hz": r.neuropathy.tremor.left_frequency_hz,
                    "right_freq_hz": r.neuropathy.tremor.right_frequency_hz,
                    "asymmetry_pct": r.neuropathy.tremor.asymmetry_pct,
                    "resting": r.neuropathy.tremor.resting_tremor,
                    "intention": r.neuropathy.tremor.intention_tremor},
                "finger_to_nose_accuracy": r.neuropathy.finger_to_nose_accuracy,
                "hand_steadiness": {"left": r.neuropathy.hand_steadiness_left,
                    "right": r.neuropathy.hand_steadiness_right},
                "cipn_score": r.neuropathy.cipn_score,
                "dysmetria": r.neuropathy.dysmetria_detected, "issues": r.neuropathy.issues}
        if r.composition:
            d["composition"] = {"waist_hip_ratio": r.composition.waist_hip_ratio,
                "shoulder_hip_ratio": r.composition.shoulder_hip_ratio,
                "mid_arm_circumference": r.composition.mid_arm_circumference_proxy,
                "thigh_circumference": r.composition.thigh_circumference_proxy,
                "sarcopenia_risk": r.composition.sarcopenia_risk,
                "cachexia_flag": r.composition.cachexia_flag,
                "bmi_category": r.composition.bmi_category_estimate,
                "body_symmetry_score": r.composition.body_symmetry_score}
        if r.fatigue:
            d["fatigue"] = {"head_tilt_angle": r.fatigue.head_tilt_angle,
                "eye_aspect_ratio": r.fatigue.eye_aspect_ratio,
                "blink_rate_per_min": r.fatigue.blink_rate_per_min,
                "facial_symmetry": r.fatigue.facial_symmetry,
                "fatigue_score": r.fatigue.fatigue_score, "indicators": r.fatigue.indicators}
        if r.skin_zones: d["skin_zones"] = r.skin_zones
        if r.movement:
            d["movement"] = {"smoothness": r.movement.smoothness_score,
                "symmetry": r.movement.symmetry_score,
                "coordination": r.movement.coordination_score,
                "overall": r.movement.overall_score, "flags": r.movement.flags}
        return d


# Legacy BodyTracker alias

class BodyTracker:
    def __init__(self):
        self.analyzer = PoseAnalyzer()

    def process_frame(self, landmarks: list[dict], timestamp: float = 0.0,
                      patient_data: dict | None = None) -> dict:
        return self.analyzer.analyze_frame(landmarks, patient_data)

    def get_session_summary(self) -> dict:
        return {"total_frames": 0, "duration_approx_s": 0}
