"""S2b: FLUXNET temperatures with a separate climatology for each site."""

import os
from pathlib import Path


SCRIPT_DIR = Path(__file__).resolve().parent
os.environ["HEATWAVE_DATA_SOURCE"] = "FLUXNET"
os.environ["HEATWAVE_CLIMATOLOGY_MODE"] = "SITE"
os.environ["HEATWAVE_MATCH_FLUXNET_PERIOD"] = "0"
os.environ["HEATWAVE_FIG_SUBDIR"] = "figures"
os.environ["HEATWAVE_OUT_DIR"] = str(
    SCRIPT_DIR / "results/S2b_FLUXNET_siteClimatology"
)

from S2_0basis_identifyHeatwaves import main


main()
