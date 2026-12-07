
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import os

FILE_PATH = r"C:\Users\harsh\OneDrive\Desktop\Neowork\new_virtaldb_output\artifact_screening_neurokit_v2\automated_artifact_beat_pipeline_v1\cleaned_signal_windows.csv\cleaned_signal_windows.csv"

OUTPUT_DIR = "visualizations"
os.makedirs(OUTPUT_DIR, exist_ok=True)

FS = 250

# Read just one window
df = pd.read_csv(FILE_PATH, nrows=1)

row = df.iloc[0]

def parse_signal(value):

    return np.fromstring(
        str(value).strip()[1:-1],
        sep=","
    )

signals = {
    "ECG": parse_signal(row["ECG_filtered"]),
    "PPG": parse_signal(row["PPG_filtered"]),
    "ABP": parse_signal(row["ABP_raw"])
}

fig, axes = plt.subplots(
    3, 1,
    figsize=(15, 11)
)

for ax, (name, signal) in zip(
    axes, signals.items()
):

    time = np.arange(len(signal)) / FS

    ax.plot(time, signal, linewidth=0.8)

    ax.set_title(name + " Signal")
    ax.set_xlabel("Time (seconds)")
    ax.set_ylabel("Amplitude")
    ax.grid(True)

plt.suptitle(
    f"Patient {row['Patient_ID']} | "
    f"Window {row['Window_ID']}"
)

plt.tight_layout()

plt.savefig(
    f"{OUTPUT_DIR}/three_signal_waveforms.png",
    dpi=200
)

plt.show()


# Separate FFT visualisations

for name, signal in signals.items():

    if len(signal) < 4:
        continue

    fft_values = np.abs(np.fft.rfft(signal))

    frequencies = np.fft.rfftfreq(
        len(signal),
        d=1/FS
    )

    plt.figure(figsize=(12, 4))

    plt.plot(frequencies, fft_values)

    plt.title(name + " Frequency Spectrum")
    plt.xlabel("Frequency (Hz)")
    plt.ylabel("Magnitude")

    plt.grid(True)
    plt.tight_layout()

    plt.savefig(
        f"{OUTPUT_DIR}/{name}_fft.png",
        dpi=200
    )

    plt.show()

print("Visualisation completed!")
