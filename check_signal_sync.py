
import pandas as pd
import numpy as np

CSV_PATH = r"C:\Users\harsh\OneDrive\Desktop\Neowork\new_virtaldb_output\artifact_screening_neurokit_v2\automated_artifact_beat_pipeline_v1\cleaned_signal_windows.csv\cleaned_signal_windows.csv"

# Load a small sample only
df = pd.read_csv(CSV_PATH, nrows=100)

# Select Patient 1, Window 77
row = df[
    (df["Patient_ID"] == 1) &
    (df["Window_ID"] == 77)
].iloc[0]

def parse_signal(value):
    return np.fromstring(
        str(value).strip().strip("[]"),
        sep=",",
        dtype=np.float64
    )

ecg = parse_signal(row["ECG_filtered"])
ppg = parse_signal(row["PPG_filtered"])
abp = parse_signal(row["ABP_raw"])

fs = float(row["Sample_Rate_Hz"])

print("\n========== SYNCHRONISATION CHECK ==========")

print("Patient ID:", row["Patient_ID"])
print("Window ID:", row["Window_ID"])
print("Sampling frequency:", fs, "Hz")
print("Window start:", row["Timestamp_start_s"], "seconds")

print("\nSignal sample counts:")
print("ECG:", len(ecg))
print("PPG:", len(ppg))
print("ABP:", len(abp))

print("\nSignal durations:")
print("ECG:", len(ecg) / fs, "seconds")
print("PPG:", len(ppg) / fs, "seconds")
print("ABP:", len(abp) / fs, "seconds")

print("\n========== RESULTS ==========")

print("ECG and PPG equal length:", len(ecg) == len(ppg))
print("ECG and ABP equal length:", len(ecg) == len(abp))

print("ECG finite:", np.isfinite(ecg).all())
print("PPG finite:", np.isfinite(ppg).all())
print("ABP finite:", np.isfinite(abp).all())

print("\nSamples per millisecond:", fs / 1000)
print("Milliseconds per sample:", 1000 / fs)
