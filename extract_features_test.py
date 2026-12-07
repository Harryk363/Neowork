
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from scipy.signal import find_peaks


# ==========================================================
# 1. CONFIGURATION
# ==========================================================

FILE_PATH = "Data/cleaned_signal_windows.csv"
OUTPUT_PATH = "test_extracted_features.csv"

N_WINDOWS = 10


# ==========================================================
# 2. SIGNAL PARSING
# ==========================================================

def parse_signal(value):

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


# ==========================================================
# 3. ECG R-PEAK DETECTION
# ==========================================================

def detect_r_peaks(ecg, fs):

    ecg = np.asarray(ecg, dtype=float)
    ecg = np.nan_to_num(ecg)

    distance = int(0.30 * fs)

    prominence = max(
        0.5,
        0.8 * np.std(ecg)
    )

    peaks, properties = find_peaks(
        ecg,
        distance=distance,
        prominence=prominence
    )

    return peaks


# ==========================================================
# 4. PPG FOOT AND SYSTOLIC PEAK DETECTION
# ==========================================================

def detect_ppg_points(ppg, fs):

    ppg = np.asarray(ppg, dtype=float)
    ppg = np.nan_to_num(ppg)

    distance = int(0.30 * fs)

    prominence = max(
        0.15 * np.std(ppg),
        1e-8
    )

    feet, _ = find_peaks(
        -ppg,
        distance=distance,
        prominence=prominence
    )

    peaks = []

    for i in range(len(feet) - 1):

        start = feet[i]
        end = feet[i + 1]

        if end <= start:
            continue

        peak = start + np.argmax(
            ppg[start:end]
        )

        peaks.append(peak)

    return feet, np.array(peaks, dtype=int)


# ==========================================================
# 5. PPG PULSE WIDTH AT 50%
# ==========================================================

def calculate_pw50(ppg, foot, peak, next_foot):

    baseline = ppg[foot]

    amplitude = ppg[peak] - baseline

    if amplitude <= 0:
        return np.nan

    half_level = baseline + 0.5 * amplitude

    # Rising crossing

    rising = np.where(
        ppg[foot:peak] >= half_level
    )[0]

    # Falling crossing

    falling = np.where(
        ppg[peak:next_foot] <= half_level
    )[0]

    if len(rising) == 0 or len(falling) == 0:
        return np.nan

    t_rising = foot + rising[0]

    t_falling = peak + falling[0]

    return t_falling - t_rising


# ==========================================================
# 6. ECG T-WAVE END ESTIMATION
# ==========================================================

def estimate_t_end(ecg, r_peak, fs):

    start = r_peak + int(0.12 * fs)

    end = min(
        r_peak + int(0.50 * fs),
        len(ecg)
    )

    if end - start < 5:
        return np.nan

    segment = ecg[start:end]

    t_peak = start + np.argmax(
        np.abs(segment)
    )

    baseline_start = max(
        0,
        r_peak - int(0.05 * fs)
    )

    baseline = np.median(
        ecg[baseline_start:r_peak]
    )

    amplitude = abs(
        ecg[t_peak] - baseline
    )

    if amplitude < 1e-8:
        return np.nan

    threshold = 0.10 * amplitude

    hold = max(
        2,
        int(0.02 * fs)
    )

    for i in range(t_peak + 1, end - hold):

        if np.all(
            np.abs(
                ecg[i:i + hold] - baseline
            ) <= threshold
        ):

            return i

    return np.nan


# ==========================================================
# 7. FEATURE EXTRACTION
# ==========================================================

def extract_features(ecg, ppg, fs, window_id):

    results = []

    if (
        fs <= 0
        or len(ecg) == 0
        or len(ppg) == 0
    ):
        return results

    if not np.all(np.isfinite(ecg)):
        return results

    if not np.all(np.isfinite(ppg)):
        return results

    r_peaks = detect_r_peaks(ecg, fs)

    feet, systolic_peaks = detect_ppg_points(
        ppg,
        fs
    )

    k = 1000.0 / fs

    # Process each PPG cycle

    for i in range(len(feet) - 1):

        foot = feet[i]

        next_foot = feet[i + 1]

        peak = systolic_peaks[i]

        if peak <= foot or peak >= next_foot:
            continue

        # Find preceding ECG R-peak

        possible_r = r_peaks[
            (r_peaks < foot) &
            (r_peaks >= foot - int(0.50 * fs))
        ]

        if len(possible_r) == 0:
            continue

        r = possible_r[-1]

        # Find next ECG R-peak

        next_r = r_peaks[r_peaks > r]

        if len(next_r) == 0:
            continue

        r_next = next_r[0]

        # --------------------------------------
        # FEATURE 1: PAT
        # --------------------------------------

        pat = (foot - r) * k

        # --------------------------------------
        # FEATURE 2: PAT TO PEAK
        # --------------------------------------

        pat_peak = (peak - r) * k

        # --------------------------------------
        # FEATURE 3: RR INTERVAL
        # --------------------------------------

        rr = (r_next - r) * k

        # --------------------------------------
        # FEATURE 4: PPG UPSTROKE TIME
        # --------------------------------------

        rise_time = (peak - foot) * k

        # --------------------------------------
        # FEATURE 5: PPG DIASTOLIC DECAY
        # --------------------------------------

        decay_time = (next_foot - peak) * k

        # --------------------------------------
        # FEATURE 6: PW50
        # --------------------------------------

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

        # --------------------------------------
        # FEATURE 7: S/D RATIO
        # --------------------------------------

        sd_ratio = (
            rise_time / decay_time
            if decay_time > 0
            else np.nan
        )

        # --------------------------------------
        # FEATURE 8: RISE TIME RATIO
        # --------------------------------------

        rise_ratio = (
            rise_time / rr
            if rr > 0
            else np.nan
        )

        # --------------------------------------
        # FEATURE 9: PULSE WIDTH RATIO
        # --------------------------------------

        pw_ratio = (
            pw50 / rr
            if rr > 0 and np.isfinite(pw50)
            else np.nan
        )

        # --------------------------------------
        # FEATURE 10: RT_END
        # --------------------------------------

        t_end = estimate_t_end(
            ecg,
            r,
            fs
        )

        rt_end = (
            (t_end - r) * k
            if np.isfinite(t_end)
            else np.nan
        )

        # --------------------------------------
        # STORE RESULTS
        # --------------------------------------

        results.append({

            "Window_ID": window_id,

            "R_peak": r,
            "Next_R_peak": r_next,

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

            "RT_end_ms": rt_end

        })

    return results


# ==========================================================
# 8. READ FIRST 10 WINDOWS
# ==========================================================

print("\nReading dataset...")

df = pd.read_csv(
    FILE_PATH,
    nrows=N_WINDOWS,
    usecols=[
        "Window_ID",
        "Sample_Rate_Hz",
        "ECG_filtered",
        "PPG_filtered"
    ]
)

all_results = []

first_ecg = None
first_ppg = None
first_fs = None
first_r_peaks = None
first_feet = None
first_ppg_peaks = None


# ==========================================================
# 9. PROCESS WINDOWS
# ==========================================================

for idx, row in df.iterrows():

    print(
        f"\nProcessing window {idx + 1}/{len(df)}"
    )

    ecg = parse_signal(
        row["ECG_filtered"]
    )

    ppg = parse_signal(
        row["PPG_filtered"]
    )

    fs = float(
        row["Sample_Rate_Hz"]
    )

    print("Window ID:", row["Window_ID"])
    print("Sampling frequency:", fs)
    print("ECG samples:", len(ecg))
    print("PPG samples:", len(ppg))

    if len(ecg) != len(ppg):

        print("WARNING: ECG and PPG lengths differ")

    features = extract_features(
        ecg,
        ppg,
        fs,
        row["Window_ID"]
    )

    all_results.extend(features)

    # Save first window information for plotting

    if idx == 0:

        first_ecg = ecg
        first_ppg = ppg
        first_fs = fs

        first_r_peaks = detect_r_peaks(
            ecg,
            fs
        )

        (
            first_feet,
            first_ppg_peaks
        ) = detect_ppg_points(
            ppg,
            fs
        )


# ==========================================================
# 10. CREATE RESULTS DATAFRAME
# ==========================================================

features_df = pd.DataFrame(all_results)

print("\nFeature extraction completed.")

print("Windows tested:", len(df))

print("Total cardiac cycles:", len(features_df))


# ==========================================================
# 11. PAT DIAGNOSTICS
# ==========================================================

print("\n========== PAT DIAGNOSTICS ==========")

if len(features_df) > 0:

    for _, row in features_df.head(15).iterrows():

        print(
            f"R={row['R_peak']} | "
            f"Foot={row['PPG_Foot']} | "
            f"PAT={row['PAT_ms']:.2f} ms | "
            f"PAT Peak={row['PAT_peak_ms']:.2f} ms"
        )

else:

    print("No cardiac cycles extracted.")

print("=====================================")


# ==========================================================
# 12. SAVE CSV
# ==========================================================

features_df.to_csv(
    OUTPUT_PATH,
    index=False
)

print("\nSaved feature file:", OUTPUT_PATH)


# ==========================================================
# 13. VISUAL VALIDATION
# ==========================================================

if (
    first_ecg is not None
    and first_ppg is not None
    and len(first_ecg) > 0
    and len(first_ppg) > 0
):

    ecg_time = (
        np.arange(len(first_ecg)) / first_fs
    )

    ppg_time = (
        np.arange(len(first_ppg)) / first_fs
    )

    fig, axes = plt.subplots(
        2,
        1,
        figsize=(16, 9)
    )

    # ECG plot

    axes[0].plot(
        ecg_time,
        first_ecg,
        label="ECG"
    )

    axes[0].scatter(
        first_r_peaks / first_fs,
        first_ecg[first_r_peaks],
        color="red",
        label="ECG R-peaks",
        zorder=3
    )

    axes[0].set_title(
        "ECG Signal and Detected R-peaks"
    )

    axes[0].set_xlabel("Time (seconds)")
    axes[0].set_ylabel("Amplitude")

    axes[0].legend()
    axes[0].grid()

    # PPG plot

    axes[1].plot(
        ppg_time,
        first_ppg,
        label="PPG"
    )

    axes[1].scatter(
        first_feet / first_fs,
        first_ppg[first_feet],
        color="green",
        label="PPG Feet",
        zorder=3
    )

    axes[1].scatter(
        first_ppg_peaks / first_fs,
        first_ppg[first_ppg_peaks],
        color="red",
        label="PPG Systolic Peaks",
        zorder=3
    )

    axes[1].set_title(
        "PPG Signal and Detected Points"
    )

    axes[1].set_xlabel("Time (seconds)")
    axes[1].set_ylabel("Amplitude")

    axes[1].legend()
    axes[1].grid()

    plt.tight_layout()

    plt.savefig(
        "first_window_validation.png",
        dpi=150
    )

    plt.show()


# ==========================================================
# 14. FINAL SUMMARY
# ==========================================================



# ==========================================================
# ECG-PPG SYNCHRONIZATION DIAGNOSTIC
# ==========================================================

print("\n========== ECG-PPG ALIGNMENT ==========")

for r in first_r_peaks:

    # Find the first PPG foot AFTER this R-peak
    next_feet = first_feet[first_feet > r]

    if len(next_feet) == 0:
        continue

    foot = next_feet[0]

    # Find the systolic peak following this foot
    next_peaks = first_ppg_peaks[
        (first_ppg_peaks > foot)
    ]

    if len(next_peaks) == 0:
        continue

    peak = next_peaks[0]

    pat = (foot - r) * 1000 / first_fs

    pat_peak = (peak - r) * 1000 / first_fs

    print(
        f"R={r:4d} | "
        f"Foot={foot:4d} | "
        f"Peak={peak:4d} | "
        f"PAT={pat:7.2f} ms | "
        f"PAT_peak={pat_peak:7.2f} ms"
    )

print("========================================")


# ==========================================================
# COMBINED ECG AND PPG TIMING VISUALIZATION
# ==========================================================

fig, ax1 = plt.subplots(figsize=(16, 6))

time = np.arange(len(first_ecg)) / first_fs

# ECG axis
ax1.plot(
    time,
    first_ecg,
    color="blue",
    label="ECG"
)

ax1.scatter(
    first_r_peaks / first_fs,
    first_ecg[first_r_peaks],
    color="red",
    label="ECG R-peaks",
    zorder=5
)

ax1.set_xlabel("Time (seconds)")
ax1.set_ylabel("ECG amplitude", color="blue")

# PPG axis
ax2 = ax1.twinx()

ax2.plot(
    time,
    first_ppg,
    color="orange",
    alpha=0.7,
    label="PPG"
)

ax2.scatter(
    first_feet / first_fs,
    first_ppg[first_feet],
    color="green",
    label="PPG feet",
    zorder=5
)

ax2.scatter(
    first_ppg_peaks / first_fs,
    first_ppg[first_ppg_peaks],
    color="purple",
    label="PPG systolic peaks",
    zorder=5
)

ax2.set_ylabel("PPG amplitude", color="orange")

# Combined legend
lines1, labels1 = ax1.get_legend_handles_labels()
lines2, labels2 = ax2.get_legend_handles_labels()

ax1.legend(
    lines1 + lines2,
    labels1 + labels2,
    loc="upper right"
)

ax1.set_title("ECG-PPG Synchronization Analysis")

ax1.grid(alpha=0.3)

plt.tight_layout()

plt.savefig(
    "ecg_ppg_synchronization.png",
    dpi=150
)

plt.show()

print("\n======================================")
print("VITALDB FEATURE EXTRACTION SUMMARY")
print("======================================")

print("Windows processed:", len(df))
print("Cardiac cycles:", len(features_df))

if len(features_df) > 0:

    print("\nFeature statistics:")

    print(
        features_df[
            [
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
        ].describe().round(2)
    )

print("\nOutput:", OUTPUT_PATH)
print("Plot: first_window_validation.png")

print("\nPROCESS COMPLETED")
