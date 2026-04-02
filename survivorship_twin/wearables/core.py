"""Wearable device integration: vitals, activity, sleep, cardiac, correlation."""

from __future__ import annotations

import logging
from dataclasses import dataclass, field
from typing import Any, Optional

import numpy as np

logger = logging.getLogger(__name__)


# ── Data Structures ──────────────────────────────────────────────────

@dataclass
class WearableReading:
    """Single wearable sensor reading."""
    device_id: str
    timestamp: str
    sensor_type: str  # hr / steps / spo2 / hrv / accel / temp / sleep
    value: float
    unit: str = ""
    quality: float = 1.0  # 0-1 signal quality


@dataclass
class SleepEpoch:
    """30-second sleep epoch."""
    timestamp: str
    stage: str  # wake / N1 / N2 / N3 / REM
    hr: float = 0.0
    spo2: float = 0.0


@dataclass
class SleepSummary:
    """Nightly sleep summary."""
    total_sleep_time: float = 0.0  # hours
    sleep_efficiency: float = 0.0  # %
    wake_after_onset: float = 0.0  # minutes
    n3_percent: float = 0.0
    rem_percent: float = 0.0
    sleep_quality_score: float = 0.0  # 0-100


# ── Device Adapter ───────────────────────────────────────────────

class DeviceAdapter:
    """Normalise data from different wearable devices."""

    _DEVICE_SCHEMAS: dict[str, dict[str, str]] = {
        "apple_watch": {"hr": "heart_rate", "steps": "step_count", "spo2": "blood_oxygen"},
        "fitbit": {"hr": "bpm", "steps": "steps", "spo2": "spo2"},
        "garmin": {"hr": "heartRate", "steps": "totalSteps", "spo2": "spo2Reading"},
        "withings": {"hr": "heart_rate", "steps": "steps", "spo2": "sp_o2"},
    }

    def normalise(self, device: str, raw_data: dict[str, Any]) -> list[WearableReading]:
        """Normalise device-specific data to standard WearableReading."""
        schema = self._DEVICE_SCHEMAS.get(device.lower(), {})
        readings = []
        timestamp = raw_data.get("timestamp", "")
        device_id = raw_data.get("device_id", device)

        for sensor, field_name in schema.items():
            value = raw_data.get(field_name)
            if value is not None:
                readings.append(WearableReading(
                    device_id=device_id, timestamp=timestamp,
                    sensor_type=sensor, value=float(value),
                ))
        return readings


# ── Vitals Streamer ──────────────────────────────────────────────

class VitalsStreamer:
    """Process continuous vital sign streams."""

    def __init__(self, window_minutes: int = 5):
        self.window_minutes = window_minutes
        self._buffer: list[WearableReading] = []

    def ingest(self, reading: WearableReading):
        self._buffer.append(reading)

    def aggregate(self, sensor_type: str) -> dict[str, float]:
        """Compute windowed statistics for a sensor type."""
        values = [r.value for r in self._buffer if r.sensor_type == sensor_type]
        if not values:
            return {"mean": 0, "std": 0, "min": 0, "max": 0, "count": 0}
        return {
            "mean": float(np.mean(values)),
            "std": float(np.std(values)),
            "min": float(np.min(values)),
            "max": float(np.max(values)),
            "count": float(len(values)),
        }

    def detect_anomaly(self, sensor_type: str, threshold_z: float = 3.0) -> list[WearableReading]:
        """Z-score-based anomaly detection on buffered readings."""
        values = [r.value for r in self._buffer if r.sensor_type == sensor_type]
        readings = [r for r in self._buffer if r.sensor_type == sensor_type]
        if len(values) < 3:
            return []
        mean_v = np.mean(values)
        std_v = np.std(values) + 1e-8
        anomalies = [r for r, v in zip(readings, values)
                     if abs(v - mean_v) / std_v > threshold_z]
        return anomalies

    def clear(self):
        self._buffer.clear()


# ── Activity Classifier ─────────────────────────────────────────

class ActivityClassifier:
    """Classify activity from accelerometer/step data."""

    _THRESHOLDS: dict[str, tuple[float, float]] = {
        "sedentary": (0, 100),       # steps/hr
        "light": (100, 250),
        "moderate": (250, 500),
        "vigorous": (500, float("inf")),
    }

    def classify(self, steps_per_hour: float) -> str:
        for activity, (low, high) in self._THRESHOLDS.items():
            if low <= steps_per_hour < high:
                return activity
        return "sedentary"

    def daily_summary(self, hourly_steps: list[float]) -> dict[str, Any]:
        """Summarise daily activity from hourly step counts."""
        total_steps = sum(hourly_steps)
        classifications = [self.classify(s) for s in hourly_steps]
        hours = {act: classifications.count(act) for act in self._THRESHOLDS}

        # MET-minutes estimate
        met_map = {"sedentary": 1.0, "light": 2.5, "moderate": 4.0, "vigorous": 8.0}
        met_minutes = sum(met_map.get(c, 1.0) * 60 for c in classifications)

        meets_who = (hours.get("moderate", 0) * 60 + hours.get("vigorous", 0) * 60
                     >= 150 / 7)  # 150 min/week → ~21 min/day

        return {
            "total_steps": total_steps,
            "hours_by_activity": hours,
            "met_minutes": met_minutes,
            "meets_who_guidelines_daily": meets_who,
        }


# ── Sleep Stager ─────────────────────────────────────────────────

class SleepStager:
    """Derive sleep staging from HR and movement data."""

    def score(self, hr_values: list[float], movement: list[float]) -> list[str]:
        """Simple rule-based sleep staging from HR + movement."""
        if not hr_values:
            return []

        resting_hr = np.percentile(hr_values, 10)
        stages = []

        for hr, mov in zip(hr_values, movement):
            if mov > 50:
                stages.append("wake")
            elif hr < resting_hr * 0.9 and mov < 5:
                stages.append("N3")
            elif hr < resting_hr * 0.95 and mov < 10:
                stages.append("N2")
            elif hr > resting_hr * 1.05 and mov < 15:
                stages.append("REM")
            else:
                stages.append("N1")
        return stages

    def summarise(self, stages: list[str], epoch_seconds: float = 30) -> SleepSummary:
        """Compute sleep summary from epoch stage classifications."""
        if not stages:
            return SleepSummary()

        total_epochs = len(stages)
        sleep_epochs = [s for s in stages if s != "wake"]
        wake_epochs = total_epochs - len(sleep_epochs)

        total_sleep_hrs = len(sleep_epochs) * epoch_seconds / 3600
        efficiency = len(sleep_epochs) / max(total_epochs, 1) * 100
        waso = wake_epochs * epoch_seconds / 60  # minutes

        n3_pct = stages.count("N3") / max(len(sleep_epochs), 1) * 100
        rem_pct = stages.count("REM") / max(len(sleep_epochs), 1) * 100

        quality = min(100, efficiency * 0.4 + n3_pct * 0.3 + rem_pct * 0.3)

        return SleepSummary(
            total_sleep_time=total_sleep_hrs,
            sleep_efficiency=efficiency,
            wake_after_onset=waso,
            n3_percent=n3_pct,
            rem_percent=rem_pct,
            sleep_quality_score=quality,
        )


# ── Cardiac Monitor ──────────────────────────────────────────────

class CardiacMonitor:
    """Monitor cardiac metrics: HRV, resting HR, AF detection."""

    def compute_hrv(self, rr_intervals_ms: list[float]) -> dict[str, float]:
        """Compute HRV time-domain metrics from RR intervals."""
        if len(rr_intervals_ms) < 2:
            return {"rmssd": 0, "sdnn": 0, "mean_hr": 0, "pnn50": 0}

        rr = np.array(rr_intervals_ms)
        diffs = np.diff(rr)

        rmssd = float(np.sqrt(np.mean(diffs ** 2)))
        sdnn = float(np.std(rr))
        mean_rr = float(np.mean(rr))
        mean_hr = 60000 / max(mean_rr, 1)
        pnn50 = float(np.sum(np.abs(diffs) > 50) / max(len(diffs), 1)) * 100

        return {
            "rmssd": rmssd,
            "sdnn": sdnn,
            "mean_hr": mean_hr,
            "pnn50": pnn50,
        }

    def detect_af_risk(self, rr_intervals_ms: list[float]) -> dict[str, Any]:
        """Simple AF risk screening: RR irregularity + coefficient of variation."""
        if len(rr_intervals_ms) < 10:
            return {"af_risk": False, "rr_cv": 0.0}

        rr = np.array(rr_intervals_ms)
        cv = float(np.std(rr) / max(np.mean(rr), 1))

        # RR irregularity (TPI — Turning Point Index)
        turning_points = 0
        for i in range(1, len(rr) - 1):
            if (rr[i] > rr[i - 1] and rr[i] > rr[i + 1]) or \
               (rr[i] < rr[i - 1] and rr[i] < rr[i + 1]):
                turning_points += 1
        tpi = turning_points / max(len(rr) - 2, 1)

        af_risk = cv > 0.15 and tpi > 0.7

        return {
            "af_risk": af_risk,
            "rr_cv": cv,
            "turning_point_index": tpi,
        }

    def cardiotoxicity_alert(self, baseline_hr: float, current_hr: float,
                             baseline_hrv: float, current_hrv: float) -> dict[str, Any]:
        """Monitor for chemotherapy-induced cardiotoxicity signals."""
        hr_change = (current_hr - baseline_hr) / max(baseline_hr, 1)
        hrv_change = (current_hrv - baseline_hrv) / max(baseline_hrv, 1)

        alert = False
        reasons = []
        if hr_change > 0.15:
            alert = True
            reasons.append(f"Resting HR increased {hr_change*100:.0f}%")
        if hrv_change < -0.30:
            alert = True
            reasons.append(f"HRV decreased {abs(hrv_change)*100:.0f}%")

        return {
            "alert": alert,
            "hr_change_percent": hr_change * 100,
            "hrv_change_percent": hrv_change * 100,
            "reasons": reasons,
        }


# ── Symptom-Wearable Correlator ─────────────────────────────────

class SymptomWearableCorrelator:
    """Correlate patient-reported symptoms with wearable objective data."""

    def correlate(
        self,
        symptom_scores: list[float],
        wearable_values: list[float],
    ) -> dict[str, float]:
        """Compute correlation between symptom ratings and wearable metrics."""
        if len(symptom_scores) < 3 or len(wearable_values) < 3:
            return {"correlation": 0.0, "p_proxy": 1.0}

        n = min(len(symptom_scores), len(wearable_values))
        s = np.array(symptom_scores[:n])
        w = np.array(wearable_values[:n])

        corr = float(np.corrcoef(s, w)[0, 1])
        # Simple significance proxy
        t_stat = corr * np.sqrt((n - 2) / max(1 - corr ** 2, 1e-8))
        from scipy import stats as _  # type: ignore
        return {"correlation": corr, "t_statistic": float(t_stat), "n_paired": n}

    def detect_objective_worsening(
        self,
        recent_values: list[float],
        baseline_values: list[float],
        threshold_z: float = 2.0,
    ) -> bool:
        """Detect if wearable metrics worsen beyond baseline."""
        if not baseline_values or not recent_values:
            return False
        baseline_mean = np.mean(baseline_values)
        baseline_std = np.std(baseline_values) + 1e-8
        recent_mean = np.mean(recent_values)
        z = (recent_mean - baseline_mean) / baseline_std
        return abs(z) > threshold_z


# ── Wearable Quality Scorer ─────────────────────────────────────

class WearableQualityScorer:
    """Score wearable data quality: completeness, signal quality, wear time."""

    def score(
        self,
        readings: list[WearableReading],
        expected_readings_per_day: int = 1440,  # 1 per minute
    ) -> dict[str, float]:
        """Assess data quality."""
        if not readings:
            return {"completeness": 0, "mean_quality": 0, "wear_time_hours": 0}

        completeness = min(len(readings) / max(expected_readings_per_day, 1), 1.0)
        mean_quality = float(np.mean([r.quality for r in readings]))

        # Estimate wear time from consecutive readings
        wear_time_hrs = len(readings) / max(expected_readings_per_day / 24, 1)

        return {
            "completeness": completeness,
            "mean_quality": mean_quality,
            "wear_time_hours": min(wear_time_hrs, 24.0),
            "n_readings": len(readings),
        }


# ── Wearable Feature Vector ─────────────────────────────────────

class WearableFeatureVector:
    """Encode wearable data into a fixed-length feature vector."""

    VECTOR_DIM = 16

    def encode(
        self,
        hr_stats: Optional[dict[str, float]] = None,
        hrv_metrics: Optional[dict[str, float]] = None,
        sleep_summary: Optional[SleepSummary] = None,
        activity_summary: Optional[dict[str, Any]] = None,
    ) -> list[float]:
        vec = [0.0] * self.VECTOR_DIM
        if hr_stats:
            vec[0] = hr_stats.get("mean", 70) / 100.0
            vec[1] = hr_stats.get("std", 10) / 50.0
        if hrv_metrics:
            vec[2] = hrv_metrics.get("rmssd", 30) / 100.0
            vec[3] = hrv_metrics.get("sdnn", 50) / 200.0
        if sleep_summary:
            vec[4] = sleep_summary.total_sleep_time / 10.0
            vec[5] = sleep_summary.sleep_efficiency / 100.0
            vec[6] = sleep_summary.n3_percent / 100.0
            vec[7] = sleep_summary.rem_percent / 100.0
        if activity_summary:
            vec[8] = activity_summary.get("total_steps", 0) / 20000.0
            vec[9] = activity_summary.get("met_minutes", 0) / 3000.0
        return vec
