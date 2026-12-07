
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from scipy.signal import find_peaks

CSV_PATH = r"C:\Users\harsh\OneDrive\Desktop\Neowork\new_virtaldb_output\artifact_screening_neurokit_v2\automated_artifact_beat_pipeline_v1\cleaned_signal_windows.csv\cleaned_signal_windows.csv"
df = pd.read_csv(CSV_PATH, nrows=100)

row = df[
    (df["Patient_ID"] == 1) &
    (df["Window_ID"] == 77)
].iloc[0]

def parse_signal(value):
    return np.fromstring(
        str(value).strip().strip("[]"),
        sep=","
    )

ecg = parse_signal(row["ECG_filtered"])
ppg = parse_signal(row["PPG_filtered"])

fs = float(row["Sample_Rate_Hz"])
time = np.arange(len(ecg)) / fs

# 1. Detect ECG R-peaks
r_peaks, _ = find_peaks(
    ecg,
    distance=int(0.4 * fs),
    prominence=0.5 * np.std(ecg)
)

# 2. Detect PPG systolic peaks
ppg_peaks, _ = find_peaks(
    ppg,
    distance=int(0.35 * fs),
    prominence=0.5 * np.std(ppg)
)

# 3. Estimate PPG pulse feet:
# Find the minimum in the 0.4 seconds before each PPG peak.
ppg_feet = []

for peak in ppg_peaks:
    start = max(0, peak - int(0.4 * fs))
    foot = start + np.argmin(ppg[start:peak + 1])
    ppg_feet.append(foot)

ppg_feet = np.array(ppg_feet)

# 4. Match each R-peak with a following PPG foot
print("\nECG R-peaks:", len(r_peaks))
print("PPG systolic peaks:", len(ppg_peaks))
print("Estimated PPG feet:", len(ppg_feet))

print("\nMatched cardiac cycles:")

for r in r_peaks:
    candidates = ppg_feet[
        (ppg_feet > r) &
        (ppg_feet - r <= int(0.6 * fs))
    ]

    if len(candidates) == 0:
        continue

    foot = candidates[0]
    pat_ms = (foot - r) * 1000 / fs

    print(
        f"R-peak: {r}, "
        f"PPG foot: {foot}, "
        f"Estimated PAT: {pat_ms:.2f} ms"
    )

# 5. Plot detected landmarks
fig, axes = plt.subplots(2, 1, figsize=(14, 8), sharex=True)

axes[0].plot(time, ecg, label="ECG")
axes[0].scatter(
    time[r_peaks],
    ecg[r_peaks],
    color="red",
    label="Detected R-peaks"
)
axes[0].set_title("ECG R-peak Detection")
axes[0].legend()
axes[0].grid(True)

axes[1].plot(time, ppg, label="PPG")
axes[1].scatter(
    time[ppg_peaks],
    ppg[ppg_peaks],
    color="green",
    label="Systolic peaks"
)
axes[1].scatter(
    time[ppg_feet],
    ppg[ppg_feet],
    color="red",
    marker="x",
    label="Estimated pulse feet"
)
axes[1].set_title("PPG Pulse Landmark Detection")
axes[1].set_xlabel("Time (seconds)")
axes[1].legend()
axes[1].grid(True)

plt.tight_layout()
plt.savefig("peak_alignment_check.png", dpi=200)
plt.show()
