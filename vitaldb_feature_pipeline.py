
import os
import ast
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from scipy.signal import find_peaks, savgol_filter
from tqdm import tqdm


# ============================================================
# 1. CONFIGURATION
# ============================================================

INPUT_FILE = "Data/cleaned_signal_windows.csv"

OUTPUT_DIR = "VitalDB_Feature_Results"

FEATURE_FILE = os.path.join(
    OUTPUT_DIR, "vitaldb_extracted_features.csv"
)

QC_FILE = os.path.join(
    OUTPUT_DIR, "vitaldb_window_quality.csv"
)

PLOT_FILE = os.path.join(
    OUTPUT_DIR, "first_window_validation.png"
)

CHUNK_SIZE = 100

# First run: test 10 windows.
# Full run: change TEST_MODE to False.

TEST_MODE = False
TEST_WINDOWS = 10

# No artificial time shifts or PAT corrections.
# These parameters only control landmark detection.

MIN_RR_SECONDS = 0.30
MAX_RR_SECONDS = 2.00

PPG_MIN_DISTANCE_SECONDS = 0.30

# A candidate R-to-foot interval outside this search
# horizon is not automatically matched.
MAX_MATCH_SECONDS = 0.80


# ============================================================
# 2. OUTPUT DIRECTORY
# ============================================================

os.makedirs(OUTPUT_DIR, exist_ok=True)


# ============================================================
# 3. SIGNAL PARSER
# ============================================================

def parse_signal(value):

    if isinstance(value, np.ndarray):
        return value.astype(float)

    if not isinstance(value, str):
        return np.array([], dtype=float)

    value = value.strip()

    if not value:
        return np.array([], dtype=float)

    try:

        signal = np.fromstring(
            value.strip("[]"),
            sep=",",
            dtype=float
        )

        return signal

    except Exception:

        return np.array([], dtype=float)


# ============================================================
# 4. SIGNAL VALIDATION
# ============================================================

def validate_signal(signal):

    if len(signal) < 10:
        return False

    if not np.all(np.isfinite(signal)):
        return False

    if np.std(signal) < 1e-10:
        return False

    return True


# ============================================================
# 5. ECG R-PEAK DETECTION
# ============================================================

def detect_r_peaks(ecg, fs):

    ecg = np.asarray(ecg, dtype=float)

    if not validate_signal(ecg):
        return np.array([], dtype=int)

    # The ECG shown in your validation plot has
    # predominantly positive R-peaks.

    min_distance = max(
        1,
        int(MIN_RR_SECONDS * fs)
    )

    prominence = max(
        0.5 * np.std(ecg),
        1e-8
    )

    peaks, properties = find_peaks(
        ecg,
        distance=min_distance,
        prominence=prominence
    )

    return peaks.astype(int)


# ============================================================
# 6. PPG FOOT AND SYSTOLIC PEAK DETECTION
# ============================================================

def detect_ppg_points(ppg, fs):

    ppg = np.asarray(ppg, dtype=float)

    if not validate_signal(ppg):
        return (
            np.array([], dtype=int),
            np.array([], dtype=int)
        )

    min_distance = max(
        1,
        int(PPG_MIN_DISTANCE_SECONDS * fs)
    )

    prominence = max(
        0.12 * np.std(ppg),
        1e-8
    )

    # Detect troughs as candidate pulse feet.

    feet, _ = find_peaks(
        -ppg,
        distance=min_distance,
        prominence=prominence
    )

    systolic_peaks = []

    # Find maximum between consecutive feet.

    for i in range(len(feet) - 1):

        start = int(feet[i])
        end = int(feet[i + 1])

        if end <= start + 1:
            continue

        peak = start + np.argmax(
            ppg[start:end + 1]
        )

        if peak > start and peak < end:
            systolic_peaks.append(peak)

    return (
        feet.astype(int),
        np.array(systolic_peaks, dtype=int)
    )


# ============================================================
# 7. ECG-PPG BEAT MATCHING
# ============================================================

def match_beats(r_peaks, feet, fs):

    matches = []

    used_r_peaks = set()

    max_match_samples = int(
        MAX_MATCH_SECONDS * fs
    )

    for i, foot in enumerate(feet):

        previous_foot = (
            feet[i - 1]
            if i > 0
            else -1
        )

        # Select an ECG R-peak in the interval
        # following the preceding PPG foot.

        candidates = r_peaks[
            (r_peaks >= previous_foot) &
            (r_peaks <= foot) &
            ((foot - r_peaks) <= max_match_samples)
        ]

        if len(candidates) == 0:
            continue

        # Most recent R-peak preceding this PPG foot.

        r = int(candidates[-1])

        if r in used_r_peaks:
            continue

        used_r_peaks.add(r)

        matches.append({
            "R_peak": r,
            "PPG_Foot": int(foot)
        })

    return matches


# ============================================================
# 8. PPG PW50 CALCULATION
# ============================================================

def calculate_pw50(ppg, foot, peak, next_foot):

    baseline = ppg[foot]

    amplitude = ppg[peak] - baseline

    if amplitude <= 0:
        return np.nan

    half_level = (
        baseline + 0.5 * amplitude
    )

    rising = np.where(
        ppg[foot:peak + 1] >= half_level
    )[0]

    falling = np.where(
        ppg[peak:next_foot + 1] <= half_level
    )[0]

    if len(rising) == 0 or len(falling) == 0:
        return np.nan

    rising_index = foot + rising[0]

    falling_index = peak + falling[0]

    return falling_index - rising_index


# ============================================================
# 9. ECG T-WAVE END ESTIMATION
# ============================================================

def estimate_t_end(ecg, r, next_r, fs):

    start = r + int(0.12 * fs)

    end = min(
        r + int(0.50 * fs),
        next_r,
        len(ecg)
    )

    if end - start < 5:
        return np.nan

    # Local baseline before R-peak.

    baseline_start = max(
        0,
        r - int(0.08 * fs)
    )

    baseline = np.median(
        ecg[baseline_start:r]
    )

    segment = ecg[start:end]

    # Smooth only for T-wave landmark estimation.

    if len(segment) >= 7:

        smooth_length = min(
            11,
            len(segment) if len(segment) % 2 else len(segment) - 1
        )

        if smooth_length >= 5:

            segment_smooth = savgol_filter(
                segment,
                smooth_length,
                2
            )

        else:
            segment_smooth = segment

    else:
        segment_smooth = segment

    t_peak_local = np.argmax(
        np.abs(segment_smooth - baseline)
    )

    t_peak = start + t_peak_local

    amplitude = abs(
        segment_smooth[t_peak_local] - baseline
    )

    if amplitude < 1e-8:
        return np.nan

    threshold = 0.10 * amplitude

    hold = max(
        2,
        int(0.02 * fs)
    )

    # Find sustained return toward baseline.

    for i in range(
        t_peak_local + 1,
        len(segment_smooth) - hold
    ):

        if np.all(
            np.abs(
                segment_smooth[i:i + hold] - baseline
            ) <= threshold
        ):

            return start + i

    return np.nan


# ============================================================
# 10. FEATURE EXTRACTION
# ============================================================

def extract_features(
    ecg,
    ppg,
    fs,
    window_id,
    patient_id,
    case_id
):

    results = []

    r_peaks = detect_r_peaks(ecg, fs)

    feet, systolic_peaks = detect_ppg_points(
        ppg,
        fs
    )

    if len(r_peaks) < 2:
        return results, r_peaks, feet, systolic_peaks

    if len(feet) < 2:
        return results, r_peaks, feet, systolic_peaks

    matches = match_beats(
        r_peaks,
        feet,
        fs
    )

    # Convert matched landmarks into a dictionary.

    foot_to_r = {
        item["PPG_Foot"]: item["R_peak"]
        for item in matches
    }

    k = 1000.0 / fs

    for i in range(len(feet) - 1):

        foot = int(feet[i])

        next_foot = int(feet[i + 1])

        # Find systolic peak between consecutive feet.

        peaks_in_cycle = systolic_peaks[
            (systolic_peaks > foot) &
            (systolic_peaks < next_foot)
        ]

        if len(peaks_in_cycle) == 0:
            continue

        peak = int(peaks_in_cycle[0])

        if foot not in foot_to_r:
            continue

        r = foot_to_r[foot]

        # Next ECG R-peak.

        next_r_candidates = r_peaks[
            r_peaks > r
        ]

        if len(next_r_candidates) == 0:
            continue

        next_r = int(next_r_candidates[0])

        # Ensure the next R belongs to the next cycle.
        # Do not silently shift or modify timing.

        rr_samples = next_r - r

        if rr_samples <= 0:
            continue

        rr_seconds = rr_samples / fs

        if not (
            MIN_RR_SECONDS <= rr_seconds <= MAX_RR_SECONDS
        ):
            continue

        # ==================================================
        # FEATURE 1: PAT
        # PAT = (F_i - R_i) * k
        # ==================================================

        pat = (foot - r) * k

        # ==================================================
        # FEATURE 2: PAT TO PEAK
        # PAT_peak = (P_i - R_i) * k
        # ==================================================

        pat_peak = (peak - r) * k

        # ==================================================
        # FEATURE 3: RR INTERVAL
        # RR = (R_i+1 - R_i) * k
        # ==================================================

        rr = rr_samples * k

        # ==================================================
        # FEATURE 4: PPG UPSTROKE TIME
        # Rise = (P_i - F_i) * k
        # ==================================================

        rise_time = (peak - foot) * k

        # ==================================================
        # FEATURE 5: DIASTOLIC DECAY
        # Decay = (F_i+1 - P_i) * k
        # ==================================================

        decay_time = (next_foot - peak) * k

        # ==================================================
        # FEATURE 6: PW50
        # ==================================================

        pw50_samples = calculate_pw50(
            ppg,
            foot,
            peak,
            next_foot
        )

        pw50 = (
            pw50_samples * k
            if np.isfinite(pw50_samples)
            else np.nan
        )

        # ==================================================
        # FEATURE 7: SYSTOLIC / DIASTOLIC RATIO
        # ==================================================

        sd_ratio = (
            rise_time / decay_time
            if decay_time > 0
            else np.nan
        )

        # ==================================================
        # FEATURE 8: RISE TIME RATIO
        # ==================================================

        rise_ratio = (
            rise_time / rr
            if rr > 0
            else np.nan
        )

        # ==================================================
        # FEATURE 9: PULSE WIDTH RATIO
        # ==================================================

        pw_ratio = (
            pw50 / rr
            if rr > 0 and np.isfinite(pw50)
            else np.nan
        )

        # ==================================================
        # FEATURE 10: RT_END
        # ==================================================

        t_end = estimate_t_end(
            ecg,
            r,
            next_r,
            fs
        )

        rt_end = (
            (t_end - r) * k
            if np.isfinite(t_end)
            else np.nan
        )

        # ==================================================
        # QUALITY FLAGS
        # These flags never change the feature values.
        # ==================================================

        flags = []

        if pat <= 0:
            flags.append("non_positive_PAT")

        elif pat < 50:
            flags.append("short_PAT_review")

        if pat_peak <= pat:
            flags.append("peak_not_after_foot")

        if rise_time <= 0:
            flags.append("invalid_rise_time")

        if decay_time <= 0:
            flags.append("invalid_decay_time")

        if not np.isfinite(pw50):
            flags.append("PW50_not_detected")

        if not np.isfinite(rt_end):
            flags.append("T_end_not_detected")

        if rr_samples < MIN_RR_SECONDS * fs:
            flags.append("short_RR")

        if rr_samples > MAX_RR_SECONDS * fs:
            flags.append("long_RR")

        results.append({

            "Patient_ID": patient_id,
            "Case_ID": case_id,
            "Window_ID": window_id,

            "R_peak": r,
            "Next_R_peak": next_r,

            "PPG_Foot": foot,
            "PPG_Systolic_Peak": peak,
            "Next_PPG_Foot": next_foot,

            "PAT_ms": pat,
            "PAT_peak_ms": pat_peak,
            "RR_ms": rr,

            "Rise_Time_ms": rise_time,
            "Decay_Time_ms": decay_time,
            "PW50_ms": pw50,

            "SD_Ratio": sd_ratio,
            "Rise_Time_Ratio": rise_ratio,
            "PW50_Ratio": pw_ratio,

            "T_end_index": t_end,
            "RT_end_ms": rt_end,

            "PAT_review_flag": (
                ";".join(flags) if flags else "none"
            )

        })

    return results, r_peaks, feet, systolic_peaks


# ============================================================
# 11. VISUAL VALIDATION
# ============================================================

def create_validation_plot(
    ecg,
    ppg,
    abp,
    fs,
    r_peaks,
    feet,
    systolic_peaks
):

    time = np.arange(len(ecg)) / fs

    fig, axes = plt.subplots(
        3,
        1,
        figsize=(16, 12),
        sharex=True
    )

    # ECG

    axes[0].plot(
        time,
        ecg,
        label="ECG"
    )

    axes[0].scatter(
        r_peaks / fs,
        ecg[r_peaks],
        color="red",
        label="R-peaks",
        zorder=3
    )

    axes[0].set_title("ECG and R-peaks")
    axes[0].legend()
    axes[0].grid(alpha=0.3)

    # PPG

    axes[1].plot(
        time,
        ppg,
        label="PPG"
    )

    axes[1].scatter(
        feet / fs,
        ppg[feet],
        color="green",
        label="PPG feet",
        zorder=3
    )

    axes[1].scatter(
        systolic_peaks / fs,
        ppg[systolic_peaks],
        color="red",
        label="Systolic peaks",
        zorder=3
    )

    axes[1].set_title("PPG and detected landmarks")
    axes[1].legend()
    axes[1].grid(alpha=0.3)

    # ABP

    axes[2].plot(
        time,
        abp,
        label="ABP raw"
    )

    axes[2].set_title(
        "Arterial Blood Pressure (ABP)"
    )

    axes[2].set_xlabel("Time (seconds)")
    axes[2].set_ylabel("Pressure")

    axes[2].legend()
    axes[2].grid(alpha=0.3)

    plt.tight_layout()

    plt.savefig(
        PLOT_FILE,
        dpi=150
    )

    plt.close(fig)


# ============================================================
# 12. WINDOW-LEVEL QUALITY REPORT
# ============================================================

def create_window_qc(
    patient_id,
    case_id,
    window_id,
    fs,
    ecg,
    ppg,
    abp,
    r_peaks,
    feet,
    systolic_peaks,
    extracted_count
):

    return {

        "Patient_ID": patient_id,
        "Case_ID": case_id,
        "Window_ID": window_id,

        "Sample_Rate_Hz": fs,

        "ECG_samples": len(ecg),
        "PPG_samples": len(ppg),
        "ABP_samples": len(abp),

        "ECG_R_peaks": len(r_peaks),
        "PPG_feet": len(feet),
        "PPG_systolic_peaks": len(systolic_peaks),

        "Extracted_cycles": extracted_count,

        "ECG_valid": validate_signal(ecg),
        "PPG_valid": validate_signal(ppg),
        "ABP_valid": validate_signal(abp),

        "Window_Status": (
            "PASS"
            if extracted_count > 0
            else "REVIEW"
        )

    }


# ============================================================
# 13. STREAMING DATASET PROCESSING
# ============================================================

USECOLS = [
    "Patient_ID",
    "Case_ID",
    "Window_ID",
    "Timestamp_start_s",
    "Sample_Rate_Hz",
    "ECG_filtered",
    "PPG_filtered",
    "ABP_raw"
]


def run_pipeline():

    # Prevent accidental appending to previous runs.

    for path in [FEATURE_FILE, QC_FILE]:

        if os.path.exists(path):
            os.remove(path)

    total_windows = 0
    total_cycles = 0

    feature_header = True
    qc_header = True

    plot_created = False

    if TEST_MODE:

        print(
            f"\nTEST MODE: processing {TEST_WINDOWS} windows"
        )

        reader = pd.read_csv(
            INPUT_FILE,
            usecols=USECOLS,
            nrows=TEST_WINDOWS
        )

        chunks = [reader]

    else:

        print("\nFULL DATASET MODE")

        chunks = pd.read_csv(
            INPUT_FILE,
            usecols=USECOLS,
            chunksize=CHUNK_SIZE
        )

    for chunk in chunks:

        feature_rows = []
        qc_rows = []

        for _, row in tqdm(
            chunk.iterrows(),
            total=len(chunk),
            desc="Processing windows"
        ):

            patient_id = row["Patient_ID"]
            case_id = row["Case_ID"]
            window_id = row["Window_ID"]

            fs = float(row["Sample_Rate_Hz"])

            ecg = parse_signal(
                row["ECG_filtered"]
            )

            ppg = parse_signal(
                row["PPG_filtered"]
            )

            abp = parse_signal(
                row["ABP_raw"]
            )

            total_windows += 1

            if (
                fs <= 0
                or not validate_signal(ecg)
                or not validate_signal(ppg)
                or len(ecg) != len(ppg)
            ):

                r_peaks = np.array([], dtype=int)
                feet = np.array([], dtype=int)
                systolic_peaks = np.array([], dtype=int)
                extracted = []

            else:

                extracted, r_peaks, feet, systolic_peaks = (
                    extract_features(
                        ecg,
                        ppg,
                        fs,
                        window_id,
                        patient_id,
                        case_id
                    )
                )

            feature_rows.extend(extracted)

            total_cycles += len(extracted)

            qc_rows.append(
                create_window_qc(
                    patient_id,
                    case_id,
                    window_id,
                    fs,
                    ecg,
                    ppg,
                    abp,
                    r_peaks,
                    feet,
                    systolic_peaks,
                    len(extracted)
                )
            )

            # Plot first usable window.

            if (
                not plot_created
                and validate_signal(ecg)
                and validate_signal(ppg)
                and validate_signal(abp)
                and len(r_peaks) > 0
            ):

                create_validation_plot(
                    ecg,
                    ppg,
                    abp,
                    fs,
                    r_peaks,
                    feet,
                    systolic_peaks
                )

                plot_created = True

        # Write each batch immediately.

        if feature_rows:

            pd.DataFrame(feature_rows).to_csv(
                FEATURE_FILE,
                mode="a",
                header=feature_header,
                index=False
            )

            feature_header = False

        if qc_rows:

            pd.DataFrame(qc_rows).to_csv(
                QC_FILE,
                mode="a",
                header=qc_header,
                index=False
            )

            qc_header = False

        print(
            f"\nProcessed windows: {total_windows}"
            f" | Extracted cycles: {total_cycles}"
        )

    print("\n==========================================")
    print("VITALDB FEATURE EXTRACTION FINISHED")
    print("==========================================")

    print("Total windows:", total_windows)
    print("Total cardiac cycles:", total_cycles)

    print("\nFeature file:", FEATURE_FILE)
    print("QC file:", QC_FILE)
    print("Validation plot:", PLOT_FILE)

    if os.path.exists(FEATURE_FILE):

        result = pd.read_csv(FEATURE_FILE)

        columns = [
            "PAT_ms",
            "PAT_peak_ms",
            "RR_ms",
            "Rise_Time_ms",
            "Decay_Time_ms",
            "PW50_ms",
            "SD_Ratio",
            "Rise_Time_Ratio",
            "PW50_Ratio",
            "RT_end_ms"
        ]

        print("\nFeature statistics:")

        print(
            result[columns].describe().round(2)
        )

        print("\nPAT review flags:")

        print(
            result["PAT_review_flag"].value_counts().head(15)
        )


# ============================================================
# 14. EXECUTION
# ============================================================

if __name__ == "__main__":

    run_pipeline()
