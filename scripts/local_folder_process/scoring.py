"""QC scoring — preprocess uses correction-aware rule; clean data scored on its own metrics."""
from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np
from scipy.signal import welch

# ---- New dimension: 信号活性与节律丰富度 (Signal Activity & Rhythmicity) ----
# 解决旧评分只查“电平/比例”静态阈值、无法识别“信号空洞/无节律”的问题
# （如 EDF 静息数据：幅值、频段比例均达标却时域基本平坦、无 α 节律，旧规则给 97.5 优）。
RHYTHMICITY_FLOOR_ACTIVE_RATIO = 0.50   # 包络占空比下限：≥0.5 视为“持续有信号”
RHYTHMICITY_ACTIVE_PENALTY_MAX = 20.0
RHYTHMICITY_ALPHA_FLOOR_PCT = 3.0       # 静息 EEG 应存在可识别的 α 节律
RHYTHMICITY_THETA_FLOOR_PCT = 3.0
RHYTHMICITY_ALPHA_PENALTY_MAX = 15.0
RHYTHMICITY_THETA_PENALTY_MAX = 8.0
RHYTHMICITY_RHYTHM_PENALTY_MAX = 20.0
RHYTHMICITY_SLOPE_CEILING = -0.8         # 斜率比 -0.8 更平(更“白”) = 异常（死寂/伪迹）
RHYTHMICITY_SLOPE_FLOOR = -2.5           # 斜率比 -2.5 更陡 = 异常
RHYTHMICITY_SLOPE_PENALTY_MAX = 15.0
RHYTHMICITY_PENALTY_MAX = 35.0           # 新维度总扣分上限

# 预处理 motion_ratio 纳入 clean 评分；≥0.95 视为整段饱和
MOTION_RATIO_SATURATED = 0.95
MOTION_RATIO_PENALTY_SCALE = 40.0

# 范式名直接标记为非 EEG（如陀螺仪）
NON_EEG_PARADIGM_KEYWORDS = ("陀螺仪", "gyro", "accelerometer", "imu")

# 插值填充占比（被线性插值重建的时间比例）≥0.80 → 数据大部分为假，建议剔除
INTERPOLATED_RATIO_EXCLUDE = 0.80

SCORING_CRITERIA = {
    "preprocess_qc_formula": "100 - motion_ratio×40 - max(0,10-SNR)×3 - bad_ch_ratio×20; degraded 封顶40",
    "preprocess_qc_cap_on_degraded": 40,
    "clean_qc_formula": (
        "100 - bad_segment_ratio×40 - motion_ratio×40 - max(0,10-SNR)×3 - bad_channel_ratio×20 "
        "- band_ratio_penalty - amplitude_median_penalty - amplitude_median_high_penalty "
        "- rhythmicity_penalty（信号活性与节律丰富度，三项子指标合计封顶 35）"
    ),
    "clean_qc_note": (
        "clean 评分：坏段 + motion_ratio + 坏导 + 幅值上下限 + Delta/频段合理性 "
        "+ 信号活性与节律丰富度（包络活跃/αθ下限/1/f斜率，合计封顶 35）。"
    ),
    "amplitude_median_check": {
        "metric": "各通道 |x| 的时间中位数，再取通道间中位数（不用均值/众数）",
        "floor_uv": 5.0,
        "ceiling_uv": 100.0,
        "meaning_low": "< 5 µV → abnormal_low_amplitude，疑似信号过弱/坏导未清干净",
        "meaning_high": "> 100 µV → abnormal_high_amplitude，疑似饱和/陀螺仪等非 EEG",
        "penalty_formula_low": "min(30, (5 - median_abs_uv) × 10)",
        "penalty_formula_high": "min(50, (median_abs_uv - 100) / 10)，每超 10 µV 扣 1 分",
    },
    "band_ratio_check": {
        "description": (
            "检查 clean 数据的频段能量分布是否符合正常脑电 1/f 谱型（delta 主导但不过度）。"
            "两条独立规则，可同时触发："
        ),
        "basis": (
            "基于本批 6 个文件实测：5 个正常文件 delta 59.6–69.9%、beta+gamma 合计 12.1–23.8%；"
            "1 个异常文件(bonnie_testest) delta 22.7%、beta+gamma 合计 67.1%。"
            "两条阈值都在正常范围之外留了安全边际。"
        ),
        "rule_high_freq": {
            "metric": "beta(13-30Hz) + gamma(30-50Hz) 占比合计",
            "abnormal_threshold_pct": 35.0,
            "meaning": "> 35% → abnormal_high_freq_dominant，疑似残留肌电/机械噪声",
            "penalty_formula": "min(30, high_freq_ratio_pct - 35)，每超 1 个百分点扣 1 分，最高扣 30 分",
        },
        "rule_delta_ceiling": {
            "metric": "delta(0.5-4Hz) 占比",
            "abnormal_threshold_pct": 80.0,
            "meaning": "> 80% → abnormal_delta_dominant，疑似低频漂移/伪迹未清除干净",
            "penalty_formula": "min(30, delta_ratio_pct - 80)，每超 1 个百分点扣 1 分，最高扣 30 分",
        },
        "rule_delta_floor": {
            "metric": "delta(0.5-4Hz) 占比",
            "abnormal_threshold_pct": 10.0,
            "meaning": "< 10% → abnormal_low_delta，疑似非 EEG/饱和/白噪声",
            "penalty_formula": "min(30, 10 - delta_ratio_pct)，每低 1 个百分点扣 1 分",
        },
        "combined_penalty": "三条规则的扣分相加，计入 band_ratio_penalty",
    },
    "non_eeg_exclusion": {
        "description": "下游建议剔除：范式含陀螺仪关键词，或高幅值+低 delta，或 motion 饱和+高幅值",
        "paradigm_keywords": list(NON_EEG_PARADIGM_KEYWORDS),
        "high_amplitude_uv": 100.0,
        "low_delta_ratio_pct": 10.0,
        "motion_saturated": MOTION_RATIO_SATURATED,
    },
    "rhythmicity_check": {
        "description": (
            "新增维度：信号活性与节律丰富度。旧评分只看电平(幅值下限)与频段比例(δ主导/高频占比)，"
            "无法识别“信号空洞/无节律”的静息数据——例如某 EDF 静息记录幅值 8.88µV、δ占68%、"
            "高频32.8% 全部达标，旧规则给 97.5 优；但时域基本平坦、几乎无 α 节律。"
            "本维度用 3 个子指标补上形态检查："
        ),
        "submetric_active_time_ratio": {
            "metric": "包络占空比：2s 滑窗的逐窗 std 包络，活跃窗=std>0.3×包络95分位；活跃时间占比",
            "floor": RHYTHMICITY_FLOOR_ACTIVE_RATIO,
            "meaning": "< 0.5 → 信号大部分时间为死寂/突发型，缺乏持续振荡",
            "penalty_formula": "min(20, max(0, 0.5-active_ratio)/0.5 × 20)",
        },
        "submetric_alpha_theta_floor": {
            "metric": "各通道中位 α(8-13Hz)%、θ(4-8Hz)% 相对功率",
            "alpha_floor_pct": RHYTHMICITY_ALPHA_FLOOR_PCT,
            "theta_floor_pct": RHYTHMICITY_THETA_FLOOR_PCT,
            "meaning": "α/θ 低于下限 → 静息 EEG 缺乏可识别节律",
            "penalty_formula": "min(20, min(15,max(0,3-α%)×4) + min(8,max(0,3-θ%)×3))",
        },
        "submetric_spectral_slope": {
            "metric": "1/f 频谱斜率：log-log PSD 在 1-45Hz 的最小二乘斜率（各通道中位数）",
            "normal_range": [RHYTHMICITY_SLOPE_FLOOR, RHYTHMICITY_SLOPE_CEILING],
            "meaning": "比 -0.8 更平(更“白”)→ 死寂/伪迹；比 -2.5 更陡 → 异常",
            "penalty_formula": "min(15, max(0,-0.8-slope)×30 + max(0,-2.5-slope)×10)",
        },
        "combined_penalty": "三项子扣分相加，合计封顶 35，计入 rhythmicity_penalty",
    },
    "clean_metrics": [
        "qc_score",
        "grade",
        "bad_segment_ratio",
        "bad_channel_ratio",
        "median_abs_uv",
        "mean_abs_uv",
        "delta_ratio",
        "band_ratio_status",
        "high_freq_ratio_pct",
        "rhythmicity_penalty",
        "rhythmicity_active_ratio",
        "rhythmicity_alpha_pct",
        "rhythmicity_theta_pct",
        "rhythmicity_slope",
        "rhythmicity_flags",
        "motion_ratio",
        "exclude_recommended",
        "non_eeg_flags",
    ],
    "preprocess_grade_bands": [
        {"label": "优", "min_score": 80, "requires_status": "pass"},
        {"label": "良", "min_score": 60},
        {"label": "差", "min_score": 0},
    ],
    "clean_grade_bands": [
        {"label": "优", "min_score": 80},
        {"label": "良", "min_score": 60},
        {"label": "差", "min_score": 0},
    ],
}


def grade_label(qc_score: float, correction_status: str) -> str:
    if correction_status == "degraded_raw_fallback":
        return "差"
    if qc_score >= 80 and correction_status == "pass":
        return "优"
    if qc_score >= 60:
        return "良"
    return "差"


def clean_grade_label(qc_score: float) -> str:
    """clean 数据评分只按分数分级，不受 ICA 校正状态封顶影响。"""
    if qc_score >= 80:
        return "优"
    if qc_score >= 60:
        return "良"
    return "差"


def assess_non_eeg_suspect(
    *,
    median_abs_uv: float,
    delta_ratio: float,
    motion_ratio: float,
    paradigm: str = "",
    amplitude_ceiling_uv: float = 100.0,
    delta_floor: float = 0.10,
    interpolated_ratio: float = 0.0,
) -> dict[str, Any]:
    """标记疑似非 EEG / 饱和数据，供下游直接剔除。

    interpolated_ratio：被线性插值重建的时间占比（=修复掩码的时间占比）。
    当 ≥ INTERPOLATED_RATIO_EXCLUDE（默认 0.80）时，说明 clean 数据大部分是插值
    假数据，应整段剔除（解决「残差评分好 ≠ 数据可用」的 R17 悖论）。
    """
    flags: list[str] = []
    paradigm_text = str(paradigm or "")
    if any(kw in paradigm_text for kw in NON_EEG_PARADIGM_KEYWORDS):
        flags.append("paradigm_non_eeg")
    if median_abs_uv > amplitude_ceiling_uv:
        flags.append("abnormal_high_amplitude")
    if delta_ratio < delta_floor:
        flags.append("abnormal_low_delta")
    if motion_ratio >= MOTION_RATIO_SATURATED:
        flags.append("motion_saturated")
    if interpolated_ratio >= INTERPOLATED_RATIO_EXCLUDE:
        flags.append("interpolated_saturated")

    exclude_recommended = (
        "paradigm_non_eeg" in flags
        or (
            "abnormal_high_amplitude" in flags
            and "abnormal_low_delta" in flags
        )
        or (
            "motion_saturated" in flags
            and median_abs_uv > amplitude_ceiling_uv * 0.8
        )
        or "interpolated_saturated" in flags
    )
    reason = ""
    if exclude_recommended:
        if "paradigm_non_eeg" in flags:
            reason = "范式为非 EEG（如陀螺仪）"
        elif "interpolated_saturated" in flags:
            reason = (
                f"超过 {int(INTERPOLATED_RATIO_EXCLUDE * 100)}% 时间被线性插值重建，"
                "clean 数据大部分为假，不可用"
            )
        elif "motion_saturated" in flags and "abnormal_high_amplitude" in flags:
            reason = "motion 饱和且幅值异常偏高，疑似非 EEG/饱和"
        else:
            reason = "幅值过高且 delta 占比过低，疑似非 EEG/饱和"

    return {
        "exclude_recommended": exclude_recommended,
        "non_eeg_flags": flags,
        "non_eeg_reason": reason or None,
    }


def _compute_rhythmicity(eeg_clean: np.ndarray, fs: float, win_s: float = 2.0) -> dict:
    """信号活性与节律丰富度：包络占空比 + α/θ 下限 + 1/f 频谱斜率。

    返回 active_ratio(包络活跃时间占比), alpha_pct, theta_pct, slope(各通道中位数)。
    用于补上旧评分“只看电平/频段比例、不查形态”的缺口。
    """
    sig = np.asarray(eeg_clean, dtype=float)
    if sig.ndim != 2:
        sig = sig.reshape(1, -1)
    n_ch, n = sig.shape
    nper = max(1, int(win_s * fs))
    nw = n // nper
    if nw >= 1:
        idx = np.arange(nw) * nper
        stds = np.stack([np.array([sig[c][i:i + nper].std() for i in idx]) for c in range(n_ch)])
        rpeak = float(np.percentile(stds, 95))
        active_ratio = float((stds > 0.3 * rpeak).mean()) if rpeak > 0 else 1.0
    else:
        active_ratio, rpeak = 1.0, 0.0
    bands = [("delta", 0.5, 4), ("theta", 4, 8), ("alpha", 8, 13),
             ("beta", 13, 30), ("gamma", 30, 50)]
    nperseg = min(n, int(4 * fs))
    alphas, thetas, slopes = [], [], []
    for c in range(n_ch):
        fq, pxx = welch(sig[c], fs, nperseg=nperseg)
        pw = {}
        for nm, lo, hi in bands:
            m = (fq >= lo) & (fq < hi)
            pw[nm] = (np.trapezoid(pxx[m], fq[m]) if hasattr(np, "trapezoid")
                      else np.trapz(pxx[m], fq[m]))
        tot = sum(pw.values()) or 1e-12
        alphas.append(100 * pw["alpha"] / tot)
        thetas.append(100 * pw["theta"] / tot)
        m = (fq >= 1.0) & (fq <= 45.0)
        ff = fq[m]
        pp = np.where(pxx[m] <= 0, 1e-12, pxx[m])
        A = np.vstack([np.log(ff), np.ones_like(ff)]).T
        sl, _ = np.linalg.lstsq(A, np.log(pp), rcond=None)[0]
        slopes.append(sl)
    return {
        "active_ratio": active_ratio,
        "envelope_peak_std_uv": rpeak,
        "alpha_pct": float(np.median(alphas)),
        "theta_pct": float(np.median(thetas)),
        "slope": float(np.median(slopes)),
    }


def compute_rhythmicity_penalty(rhy: dict[str, float]) -> dict[str, Any]:
    """
    信号活性与节律丰富度扣分（合计封顶 RHYTHMICITY_PENALTY_MAX=35）。

    子指标（本批数据实测校准）：
    1. 包络活跃占比：2s 滑窗 std，活跃窗 = std > 0.3×95分位，下限 0.5
    2. α/θ 相对功率：各通道中位数，均须 ≥ 3%
    3. 1/f 斜率：log-log PSD 1–45Hz，正常区间 [-2.5, -0.8]
    """
    active_ratio = float(rhy["active_ratio"])
    alpha_pct = float(rhy["alpha_pct"])
    theta_pct = float(rhy["theta_pct"])
    slope = float(rhy["slope"])

    flags: list[str] = []
    if active_ratio < RHYTHMICITY_FLOOR_ACTIVE_RATIO:
        flags.append("low_active_envelope")
    if alpha_pct < RHYTHMICITY_ALPHA_FLOOR_PCT:
        flags.append("low_alpha")
    if theta_pct < RHYTHMICITY_THETA_FLOOR_PCT:
        flags.append("low_theta")
    if slope > RHYTHMICITY_SLOPE_CEILING:
        flags.append("slope_too_flat")
    if slope < RHYTHMICITY_SLOPE_FLOOR:
        flags.append("slope_too_steep")

    active_penalty = min(
        RHYTHMICITY_ACTIVE_PENALTY_MAX,
        max(0.0, RHYTHMICITY_FLOOR_ACTIVE_RATIO - active_ratio)
        / RHYTHMICITY_FLOOR_ACTIVE_RATIO * RHYTHMICITY_ACTIVE_PENALTY_MAX,
    )
    alpha_penalty = min(
        RHYTHMICITY_ALPHA_PENALTY_MAX,
        max(0.0, RHYTHMICITY_ALPHA_FLOOR_PCT - alpha_pct) * 4.0,
    )
    theta_penalty = min(
        RHYTHMICITY_THETA_PENALTY_MAX,
        max(0.0, RHYTHMICITY_THETA_FLOOR_PCT - theta_pct) * 3.0,
    )
    rhythm_penalty = min(RHYTHMICITY_RHYTHM_PENALTY_MAX, alpha_penalty + theta_penalty)
    excess_above = max(0.0, RHYTHMICITY_SLOPE_CEILING - slope)
    excess_below = max(0.0, RHYTHMICITY_SLOPE_FLOOR - slope)
    slope_penalty = min(
        RHYTHMICITY_SLOPE_PENALTY_MAX,
        excess_above * 30.0 + excess_below * 10.0,
    )
    total = min(
        RHYTHMICITY_PENALTY_MAX,
        active_penalty + rhythm_penalty + slope_penalty,
    )

    return {
        "rhythmicity_penalty": round(total, 2),
        "rhythmicity_status": "abnormal" if total > 0 else "normal",
        "rhythmicity_flags": flags,
        "rhythmicity_active_ratio": round(active_ratio, 4),
        "rhythmicity_active_ratio_floor": RHYTHMICITY_FLOOR_ACTIVE_RATIO,
        "rhythmicity_active_penalty": round(active_penalty, 2),
        "rhythmicity_alpha_pct": round(alpha_pct, 2),
        "rhythmicity_alpha_floor_pct": RHYTHMICITY_ALPHA_FLOOR_PCT,
        "rhythmicity_alpha_penalty": round(alpha_penalty, 2),
        "rhythmicity_theta_pct": round(theta_pct, 2),
        "rhythmicity_theta_floor_pct": RHYTHMICITY_THETA_FLOOR_PCT,
        "rhythmicity_theta_penalty": round(theta_penalty, 2),
        "rhythmicity_slope": round(slope, 3),
        "rhythmicity_slope_range": [RHYTHMICITY_SLOPE_FLOOR, RHYTHMICITY_SLOPE_CEILING],
        "rhythmicity_slope_penalty": round(slope_penalty, 2),
        "envelope_peak_std_uv": rhy.get("envelope_peak_std_uv"),
    }


def score_clean_eeg(
    eeg_clean: np.ndarray,
    fs: float,
    channel_names: list[str],
    *,
    amplitude_threshold_uv: float = 150.0,
    known_bad_channels: list[str] | None = None,
    correction_status: str = "pass",
    snr_db: float = 10.0,
    motion_ratio: float | None = None,
    paradigm: str = "",
    interpolated_ratio: float = 0.0,
) -> dict[str, Any]:
    """
    对 clean_data 打分：坏段占比、坏导占比、时域幅值（中位数）、Delta 占比、频段占比合理性。

    与旧版差异：
    - **不再** 因 ICA 校正状态 degraded_raw_fallback 封顶 40 分；
      correction_status 仅作为附带信息保留。等级只按分数分级。
    - **频段占比合理性检查**：以 beta+gamma 高频占比判断 clean 数据是否
      仍残留大量高频噪声（正常脑电应 delta 主导），超阈值按比例扣分。
    - **信号活性与节律丰富度**：包络活跃占比 + α/θ 下限 + 1/f 斜率，合计封顶 35 分。
    评分公式：
      100 - bad_segment×40 - motion×40 - SNR罚 - bad_ch×20
      - band_ratio_penalty - amplitude_penalty - rhythmicity_penalty(封顶35)
    坏导占比用预处理阶段检测到的坏道数（即 clean 里被插值重建的通道占比）；
    不在 clean 数据上重新检测，因为坏道检测器是按原始数据标定的，对已 CAR/滤波
    的 clean 数据会大量误报。
    """
    from canine_eeg.load import compute_health_report
    from canine_eeg.process import (
        compute_processed_stats,
        evaluate_amplitude_median,
        mark_bad_time_amplitude_threshold,
    )

    bad_channels = list(known_bad_channels or [])
    n_ch = max(len(channel_names), 1)
    bad_channel_ratio = len(bad_channels) / n_ch

    bad_time = mark_bad_time_amplitude_threshold(
        eeg_clean, fs, ptp_threshold_uv=amplitude_threshold_uv,
    )
    bad_segment_ratio = float(bad_time.mean())

    health = compute_health_report(eeg_clean, fs, channel_names)
    proc_stats = compute_processed_stats(eeg_clean, fs)
    mean_abs_uv = float(health.get("overall_mean_abs_uv", 0))
    delta_ratio = float(proc_stats.get("processed_delta_ratio", 0))
    band_ratios = proc_stats.get("processed_band_ratios") or {}
    band_ratio_penalty = float(band_ratios.get("band_ratio_penalty", 0.0))
    band_ratio_status = band_ratios.get("band_ratio_status", "normal")
    amplitude_qc = evaluate_amplitude_median(eeg_clean, channel_names)
    amplitude_median_penalty = float(amplitude_qc.get("amplitude_median_penalty", 0.0))
    amplitude_median_high_penalty = float(amplitude_qc.get("amplitude_median_high_penalty", 0.0))
    median_abs_uv = float(amplitude_qc.get("median_abs_uv", 0.0))
    amplitude_status = amplitude_qc.get("amplitude_status", "normal")
    motion = float(motion_ratio if motion_ratio is not None else 0.0)

    # ---- 信号活性与节律丰富度（封顶 35）----
    rhy = _compute_rhythmicity(eeg_clean, fs)
    rhy_score = compute_rhythmicity_penalty(rhy)
    rhythmicity_penalty = float(rhy_score["rhythmicity_penalty"])

    # 原始数据规则的公式 + 频段/幅值/节律/motion 扣分，不套用 degraded 封顶
    score = 100.0
    score -= bad_segment_ratio * 40
    score -= motion * MOTION_RATIO_PENALTY_SCALE
    score -= max(0.0, 10 - float(snr_db)) * 3
    score -= bad_channel_ratio * 20
    score -= band_ratio_penalty
    score -= amplitude_median_penalty
    score -= amplitude_median_high_penalty
    score -= rhythmicity_penalty
    qc_score = round(max(0.0, min(100.0, score)), 1)

    non_eeg = assess_non_eeg_suspect(
        median_abs_uv=median_abs_uv,
        delta_ratio=delta_ratio,
        motion_ratio=motion,
        paradigm=paradigm,
        amplitude_ceiling_uv=float(amplitude_qc.get("amplitude_median_ceiling_uv", 100.0)),
        interpolated_ratio=interpolated_ratio,
    )
    if non_eeg["exclude_recommended"]:
        qc_score = min(qc_score, 40.0)

    grade = clean_grade_label(qc_score)

    return {
        "scoring_mode": "clean_data_metrics_no_cap",
        "qc_score": qc_score,
        "grade": grade,
        "correction_status": correction_status,
        "bad_segment_ratio": round(bad_segment_ratio, 4),
        "bad_segment_ratio_pct": round(bad_segment_ratio * 100, 2),
        "bad_channel_ratio": round(bad_channel_ratio, 4),
        "bad_channel_ratio_pct": round(bad_channel_ratio * 100, 2),
        "bad_channels": bad_channels,
        "median_abs_uv": median_abs_uv,
        "mean_abs_uv": round(mean_abs_uv, 2),
        "amplitude_status": amplitude_status,
        "amplitude_median_penalty": amplitude_median_penalty,
        "amplitude_median_high_penalty": amplitude_median_high_penalty,
        "amplitude_median_total_penalty": amplitude_qc.get("amplitude_median_total_penalty"),
        "amplitude_median_floor_uv": amplitude_qc.get("amplitude_median_floor_uv"),
        "amplitude_median_ceiling_uv": amplitude_qc.get("amplitude_median_ceiling_uv"),
        "amplitude_median_high_bad": amplitude_qc.get("amplitude_median_high_bad"),
        "high_amplitude_channels_by_median": amplitude_qc.get("high_amplitude_channels_by_median", []),
        "min_channel_median_abs_uv": amplitude_qc.get("min_channel_median_abs_uv"),
        "low_amplitude_channels_by_median": amplitude_qc.get(
            "low_amplitude_channels_by_median", []
        ),
        "delta_ratio": round(delta_ratio, 4),
        "delta_ratio_pct": round(delta_ratio * 100, 2),
        "band_ratios_pct": {
            name: band_ratios.get(f"{name}_ratio_pct")
            for name in ("delta", "theta", "alpha", "beta", "gamma")
        },
        "high_freq_ratio_pct": band_ratios.get("high_freq_ratio_pct"),
        "high_freq_ratio_bad": band_ratios.get("high_freq_ratio_bad"),
        "high_freq_penalty": band_ratios.get("high_freq_penalty"),
        "high_freq_abnormal_threshold_pct": band_ratios.get("high_freq_abnormal_threshold_pct"),
        "delta_ratio_bad": band_ratios.get("delta_ratio_bad"),
        "delta_penalty": band_ratios.get("delta_penalty"),
        "delta_ratio_low_bad": band_ratios.get("delta_ratio_low_bad"),
        "delta_low_penalty": band_ratios.get("delta_low_penalty"),
        "delta_ratio_floor_pct": band_ratios.get("delta_ratio_floor_pct"),
        "delta_abnormal_threshold_pct": band_ratios.get("delta_abnormal_threshold_pct"),
        "band_ratio_status": band_ratio_status,
        "snr_db": round(float(snr_db), 2),
        "motion_ratio": round(motion, 4),
        "motion_ratio_pct": round(motion * 100, 2),
        "motion_penalty": round(motion * MOTION_RATIO_PENALTY_SCALE, 2),
        "bad_segment_penalty": round(bad_segment_ratio * 40, 2),
        "bad_channel_penalty": round(bad_channel_ratio * 20, 2),
        "snr_penalty": round(max(0.0, 10 - float(snr_db)) * 3, 2),
        "band_ratio_penalty": band_ratio_penalty,
        **{k: v for k, v in rhy_score.items() if k.startswith("rhythmicity_") or k == "envelope_peak_std_uv"},
        "degraded_cap_applied": False,
        "exclude_recommended": non_eeg["exclude_recommended"],
        "non_eeg_flags": non_eeg["non_eeg_flags"],
        "non_eeg_reason": non_eeg["non_eeg_reason"],
        "per_channel_median_abs_uv": amplitude_qc.get("per_channel_median_abs_uv"),
        "per_channel_mean_abs_uv": health.get("mean_abs_amplitude_uv"),
        "per_channel_delta_ratio": health.get("delta_ratio_per_channel"),
    }


def _read_bad_channels_from_mat(mat: dict) -> list[str] | None:
    raw = mat.get("bad_channels")
    if raw is None:
        return None
    if isinstance(raw, np.ndarray):
        items = [str(x) for x in raw.reshape(-1) if str(x).strip()]
    elif isinstance(raw, list):
        items = [str(x) for x in raw if str(x).strip()]
    else:
        items = [str(raw)] if str(raw).strip() else []
    return items or None


def _correction_status_from_mat(mat: dict) -> str:
    corr = mat.get("correction")
    if isinstance(corr, dict):
        return str(corr.get("correction_status", "pass"))
    return "pass"


def score_clean_mat(path: Path | str) -> dict[str, Any]:
    import scipy.io as sio

    p = Path(path)
    mat = sio.loadmat(str(p), simplify_cells=True)
    eeg = np.asarray(mat.get("clean_data"))
    if eeg.ndim != 2:
        raise ValueError(f"clean_data must be 2D, got {eeg.shape}")
    fs = float(mat.get("fs", 250))
    ch_raw = mat.get("channel_names")
    if isinstance(ch_raw, np.ndarray):
        channel_names = [str(x) for x in ch_raw.reshape(-1)]
    elif isinstance(ch_raw, list):
        channel_names = [str(x) for x in ch_raw]
    else:
        channel_names = [f"Ch{i + 1}" for i in range(eeg.shape[0])]
    out = score_clean_eeg(
        eeg, fs, channel_names,
        known_bad_channels=_read_bad_channels_from_mat(mat),
        correction_status=_correction_status_from_mat(mat),
    )
    out["clean_path"] = str(p.resolve())
    return out


def build_qc_breakdown(result: dict[str, Any], *, n_channels: int = 0) -> dict[str, Any]:
    motion = float(result.get("motion_ratio", 0))
    bad_ch = len(result.get("bad_channels") or []) / max(n_channels, 1)
    correction = result.get("correction") or {}
    status = correction.get("correction_status", "unknown")
    final = float(result.get("qc_score", 0))

    return {
        "scoring_mode": "preprocess_pipeline",
        "qc_score": final,
        "grade": grade_label(final, status),
        "correction_status": status,
        "low_freq_retention": correction.get("low_freq_retention"),
        "high_freq_reduction": correction.get("high_freq_reduction"),
        "motion_ratio": round(motion, 4),
        "raw_motion_ratio": round(float(result.get("raw_motion_ratio", 0)), 4),
        "residual_motion_ratio": round(float(result.get("residual_motion_ratio", 0)), 4),
        "accel_motion_ratio": round(float(result.get("accel_motion_ratio", 0)), 4),
        "interpolated_ratio": round(float(result.get("interpolated_ratio", 0)), 4),
        "bad_channel_ratio": round(bad_ch, 4),
        "bad_channels": result.get("bad_channels", []),
        "bad_time_ratio_150uv": result.get("bad_time_ratio_150uv"),
    }
