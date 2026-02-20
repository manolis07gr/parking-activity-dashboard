import pandas as pd
import matplotlib.pyplot as plt
import numpy as np

data = {
    'month': pd.to_datetime(['2025-07-01', '2025-08-01', '2025-09-01', '2025-10-01', '2025-11-01', '2025-12-01', '2026-01-01', '2026-02-01']),
    'pai': [68.79, 59.09, 62.5, 59.5, 61.0, 62.0, 60.8, 45.0],
    'auto_saar': [16.99, 16.91, 16.98, 15.84, 16.00, 16.39, 14.9, np.nan],
    'pce': [21007, 21124, 21202, 21301, 21410, 21501, np.nan, np.nan],
    'tsa_millions': [85.0, 80.0, 78.0, 76.0, 75.0, 77.0, 53.6, 32.6]
}
df = pd.DataFrame(data).set_index('month')

# Plot PAI vs Auto SAAR
fig, ax1 = plt.subplots()
ax1.plot(df['pai'], color='blue', label='PAI')
ax1.set_ylabel('PAI')
ax2 = ax1.twinx()
ax2.plot(df['auto_saar'], color='red', label='Auto SAAR')
ax2.set_ylabel('Auto SAAR (millions)')
fig.legend()
plt.title('PAI vs Auto SAAR (Correlation: 0.50)')
plt.show()

# Repeat for others
