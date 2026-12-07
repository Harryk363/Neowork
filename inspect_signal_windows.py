import pandas as pd
import numpy as np

FILE_PATH = r"C:\Users\harsh\OneDrive\Desktop\Neowork\new_virtaldb_output\artifact_screening_neurokit_v2\automated_artifact_beat_pipeline_v1\cleaned_signal_windows.csv\cleaned_signal_windows.csv"

df = pd.read_csv(
    FILE_PATH,
    nrows=5,
    usecols=[
        "Patient_ID",
        "Window_ID",
        "Sample_Rate_Hz",
        "Window_Status",
        "ECG_filtered",
        "PPG_filtered",
        "ABP_raw"
    ]
)

signal_columns = [
    "ECG_filtered",
    "PPG_filtered",
    "ABP_raw"
]

for index, row in df.iterrows():

    print("\n" + "=" * 55)
    print("PATIENT:", row["Patient_ID"])
    print("WINDOW:", row["Window_ID"])
    print("SAMPLING RATE:", row["Sample_Rate_Hz"])
    print("STATUS:", row["Window_Status"])

    for col in signal_columns:

        raw = row[col]

        signal = np.fromstring(
            str(raw).strip().strip("[]"),
            sep=",",
            dtype=np.float64
        )

        print(f"\n{col}")
        print("Samples:", len(signal))

        if len(signal):
            print("Min:", np.min(signal))
            print("Max:", np.max(signal))
            print("Mean:", np.mean(signal))
            print("Std:", np.std(signal))
            print("First 10 samples:", signal[:10])

            print("Valid:", np.isfinite(signal).all())
