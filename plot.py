import pandas as pd
import matplotlib.pyplot as plt

# CSV 파일
file = "hx711_log(4).csv"

df = pd.read_csv(file)

# 이상치 제거
df = df[
    (df["Weight1_g"].abs() < 100) &
    (df["Weight2_g"].abs() < 100)
].copy()

# 시간(분)
df["Time_min"] = df["Time_ms"] / 1000 / 60

plt.figure(figsize=(12,6))

plt.plot(df["Time_min"], df["Weight1_g"],
         label="Sensor 1", linewidth=2)

plt.plot(df["Time_min"], df["Weight2_g"],
         label="Sensor 2", linewidth=2)

plt.plot(df["Time_min"], df["Total_g"],
         label="Total", linewidth=3)

plt.xlabel("Time (min)")
plt.ylabel("Weight (g)")
plt.title("Long-term Zero Drift")
plt.grid(True, alpha=0.3)

plt.legend()

plt.tight_layout()
plt.show()