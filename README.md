# FluxNet_LAHW

FLUXNET heatwave analysis project.

## DataPrepare_FLUXNET

1. `DataPrepare_FLUXNET/S0_1_getDownloadLink.py`: collect AmeriFlux download links. -> create `download_ameriflux.sh`. Run it to download data.
2. `DataPrepare_FLUXNET/S0_2_unzip.sh`: extract downloaded site data.
3. `DataPrepare_FLUXNET/S1_filterSites.py`: select sites with at least 8 years of data, organize DD/HH/ERA5 files, and create site metadata.

## PreliminaryCheck

Preliminary data checks and visualization.

## Statistics

Statistical analysis of heatwave impacts.

## tmp

Temporary code and outputs. This folder is ignored by Git.

Files ending in `.tmp`, `.err`, `.out`, and `.log` are also ignored by Git.
