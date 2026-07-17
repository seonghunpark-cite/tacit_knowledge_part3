from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd

CSV_PATH = Path(__file__).with_name("hemisphere_loadcell_log.csv")
data = pd.read_csv(CSV_PATH)

time = data["press_elapsed_s"]

for column in [f"delta_F{i}_N" for i in range(1, 6)]:
    plt.plot(time, data[column], label=column)

plt.xlabel("Press elapsed time [s]")
plt.ylabel("Baseline-subtracted load [N]")
plt.legend()
plt.grid(True)
plt.tight_layout()
plt.show()

plt.plot(data["actual_x_mm"], data["actual_y_mm"], label="Actual contact point")
plt.plot(data["cop_x_mm"], data["cop_y_mm"], label="Estimated center of pressure")
plt.xlabel("x [mm]")
plt.ylabel("y [mm]")
plt.axis("equal")
plt.legend()
plt.grid(True)
plt.tight_layout()
plt.show()

plt.plot(time, -data["command_Fz_N"], label="Command vertical component")
plt.plot(time, data["delta_total_N"], label="Sum of load-cell changes")
plt.xlabel("Press elapsed time [s]")
plt.ylabel("Force [N]")
plt.legend()
plt.grid(True)
plt.tight_layout()
plt.show()
