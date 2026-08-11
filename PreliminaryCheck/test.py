import pandas as pd

qc = pd.read_csv(
    "/home/hu1029/FluxNet_LAHW/PreliminaryCheck/results/variable_quality_summary.csv"
)

result = qc[
    (qc["RESOLUTION"] == "HH")
    & (qc["VARIABLE"] == "sensible_heat_flux")
]

print(result[[
    "SITE_ID",
    "SOURCE_COLUMN",
    "N_TOTAL",
    "N_MISSING",
    "MISSING_FRAC",
]])


