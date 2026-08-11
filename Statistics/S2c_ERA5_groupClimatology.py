"""S2c: matched-period group heatwave analysis using raw gridded ERA5 t2m."""

import os
from pathlib import Path


SCRIPT_DIR = Path(__file__).resolve().parent
os.environ["HEATWAVE_DATA_SOURCE"] = "ERA5_RAW"
os.environ["HEATWAVE_ERA5_RAW_FILE"] = (
    "/scratch/bell/hu1029/Data/processed/ERA5_t2m/"
    "ERA5_t2m_NorthAmerica_2001_2025_daily.nc"
)
os.environ["HEATWAVE_CLIMATOLOGY_MODE"] = "GROUP"
os.environ["HEATWAVE_MATCH_FLUXNET_PERIOD"] = "1"
os.environ["HEATWAVE_FIG_SUBDIR"] = "figures"
os.environ["HEATWAVE_OUT_DIR"] = str(
    SCRIPT_DIR / "results/S2c_ERA5_groupClimatology"
)

from S2_0basis_identifyHeatwaves import main


main()
