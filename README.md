# FluxNet_LAHW

FLUXNET heatwave analysis project. 
AI tools were used to assist with code development, debugging, result organization, and documentation. All analyses and outputs were reviewed by the author, who remains responsible for the scientific content and interpretation.

## Environment

The Python environment is recorded in `environment.yml`. Recreate it with:

```bash
conda env create -f environment.yml
conda activate fluxnet-lahw
```

The CDO preprocessing jobs also load GCC 11.1.0, OpenMPI 4.1.6, and the cluster-provided CDO module.

## DataPrepare_FLUXNET

1. `DataPrepare_FLUXNET/S0_1_getDownloadLink.py`: collect AmeriFlux download links. -> create `download_ameriflux.sh`. Run it to download data.
2. `DataPrepare_FLUXNET/S0_2_unzip.sh`: extract downloaded site data.
3. `DataPrepare_FLUXNET/S1_filterSites.py`: select sites with at least 8 years of data, organize DD/HH/ERA5 files, and create site metadata.

- Current result: 131 sites selected. Every selected site has `LOCATION_LAT`, `LOCATION_LONG`, and `IGBP` metadata.

## PreliminaryCheck

`S1_variableQuality.py`: check missing values and physical outliers for precipitation, air temperature, sensible heat flux, latent heat flux, and wind speed in each site's HH and DD files. Results and figures are saved in `PreliminaryCheck/results/`. Submit the job with `jobsubmit.slurm`.

`S2_filterMerge.py`: set the missing-value threshold and paths at the top of the script, filter sites using DD sensible/latent heat-flux missing fractions, write DD to one Parquet file, and write available HH data as a Parquet dataset partitioned by `SITE_ID`.

- Current result: using a 40% maximum missing-data threshold for DD sensible and latent heat fluxes, 124 sites were retained.

## Statistics

`S1_sitePairs.py`: find retained sites with different IGBP types that are within 100 km horizontally and 300 m vertically. Transitively connected sites are further split with complete-linkage elevation clustering so that the full elevation range of every final group is no greater than 300 m. Subgroups without a cross-IGBP pair are excluded. The script saves and maps both the full set and a North American subset (20-50 N, 140-60 W).

- Current North American result: 51 pairs and 45 sites in 13 groups. The largest final group elevation range is 240 m.

`S2_0basis_identifyHeatwaves.py`: shared implementation for loading FLUXNET or ERA5 temperatures, matching analysis periods, calculating site/group climatology, identifying heatwaves, calculating statistics, and creating figures. The `_0basis` name keeps it before S2a/S2b/S2c in filename sorting. It is called by the experiment entry scripts and normally should not be submitted directly.

`S2a_FLUXNET_groupClimatology.py`: use FLUXNET temperatures and each group's maximum common observation period (at least 5 years) to identify MJJAS site-level heatwave events using one pooled group climatology. Results are saved under `results/S2a_FLUXNET_groupClimatology/`. Submit with `S2a_jobsubmit.slurm`.

`S2b_FLUXNET_siteClimatology.py`: use FLUXNET temperatures and the same minimum-5-year common-period rule, but calculate a separate climatology and threshold from each site's own temperature records. Results are saved under `results/S2b_FLUXNET_siteClimatology/`. Submit with `S2b_jobsubmit.slurm`.

Both FLUXNET experiments also output `group_site_elevation.csv` to compare site elevations within each group. With the current elevation-constrained groups, 10 groups have at least 5 common observation years. S2a identifies 700 events and S2b identifies 702 events.

### Raw ERA5 comparison

`S0_cropERA5_t2m_US_2001_2025.slurm`: use CDO to crop the global daily ERA5 2-m temperature file to 2001-2025 and 25-55 N, 130-65 W. The output is `/scratch/bell/hu1029/Data/processed/ERA5_t2m/ERA5_t2m_NorthAmerica_2001_2025_daily.nc`.

Submit the crop from the `Statistics` directory:

```bash
sbatch S0_cropERA5_t2m_US_2001_2025.slurm
```

`S2c_ERA5_groupClimatology.py`: extract the nearest raw 0.25-degree ERA5 grid cell for each site, convert `VAR_2T` from K to degrees C, and repeat the S2 group-climatology analysis. Each ERA5 group uses exactly the same common observation period as its FLUXNET counterpart. The selected grid coordinates are saved in `site_era5_grid_mapping.csv`, and analysis results are written under `results/S2c_ERA5_groupClimatology/`.

After the CDO crop finishes, submit the ERA5 analysis with:

```bash
sbatch S2c_jobsubmit.slurm
```

`S3_MJJAS_temperaturePDF.py`: compare the MJJAS temperature distributions of
sites in each group. The PNG figure and CSV summary are saved in
`Statistics/results/S3_MJJAS_temperaturePDF/`.

## Composite

`S1_DD_heatwaveComposite.py`: calculate daily composites around each site's
own heatwave events. Results are saved in `Composite/results/DD/site_events/`.

`S2_DD_groupHeatwaveComposite.py`: calculate daily composites using common
group heatwave dates. Results are saved in
`Composite/results/DD/group_events/`.

`S3_extractGLEAM_SMrz.py` and `S3_GLEAM_SMrz_groupHeatwaveComposite.py`:
extract GLEAM root-zone soil moisture and calculate group-event composites.
Results are saved in `Composite/results/GLEAM_SMrz/`.

`S4_Z500anom_groupHeatwaveCenterComposite.py`: calculate ERA5 Z500 anomaly
composites around group heatwave centers. Results are saved in
`Composite/results/Z500_anomaly/group_event_centers/`.

`S5_groupEventMeanScatter.py`: compare event-mean temperature, evaporative
fraction, and antecedent soil-moisture anomalies. Results are saved in
`Composite/results/event_mean_scatter/`.

## Result comparison figures

Scripts are stored directly in `Result_comparison_figures/`. All outputs are
stored under `Result_comparison_figures/results/`.

- `results/group_3_4_7_analysis/`: focused Group 3, 4, and 7 temperature
  distributions, daily composites, land-cover differences, extended events,
  and peak-day half-hourly flux composites.
- `results/all_groups_pairwise_landcover_delta_T_EF/`: all-group pairwise
  temperature and evaporative-fraction comparisons.
- `results/all_groups_pairwise_landcover_delta_T_EF/first_three_pairs_all_event_processes/`:
  event trajectories for the first three land-cover pairs.
- `results/all_groups_pairwise_landcover_delta_T_EF/all_pair_scatter_deltaT_deltaLE_day0_to_day3/`:
  Day 0-3 adjusted temperature and latent-heat comparison.

Only PNG figures are generated. CSV files contain the corresponding samples
and summary values.

---
## Complete code inventory

The lists below cover every current Python, shell, and Slurm file in the main
project directories.

### Data preparation

- `DataPrepare_FLUXNET/S0_1_getDownloadLink.py`: collect AmeriFlux download
  links.
- `DataPrepare_FLUXNET/download_ameriflux.sh`: download the listed AmeriFlux
  files.
- `DataPrepare_FLUXNET/S0_2_unzip.sh`: extract downloaded site files.
- `DataPrepare_FLUXNET/S1_filterSites.py`: apply the record-length filter and
  organize the selected sites.
- `DataPrepare_FLUXNET/jobsubmit.slurm`: submit the site-filtering job.
- `DataPrepare_FLUXNET/JupyterDebug.slurm`: auxiliary Jupyter debugging job;
  it is not part of the production workflow.

### Preliminary checks

- `PreliminaryCheck/S1_variableQuality.py`: check DD and HH missing values and
  physical outliers.
- `PreliminaryCheck/S1_jobsubmit.slurm`: submit the S1 quality check.
- `PreliminaryCheck/S2_filterMerge.py`: filter sites and create merged DD and
  partitioned HH datasets.
- `PreliminaryCheck/S2_jobsubmit.slurm`: submit the S2 filter/merge step.
- `PreliminaryCheck/S3_extractGroupPeriodVariables.py`: extract additional DD
  variables for retained sites and common group periods.
- `PreliminaryCheck/S4_groupPeriodVariableQuality.py`: quality-check the
  retained-period DD variables.
- `PreliminaryCheck/S5_extractGroupPeriodVariables_HH.py`: extract additional
  HH variables for retained sites and common group periods.
- `PreliminaryCheck/S6_groupPeriodVariableQuality_HH.py`: quality-check the
  retained-period HH variables.
- `PreliminaryCheck/S7_extractSWCDepthMetadata.py`: extract soil-water-content
  measurement depths from BIF metadata.
- `PreliminaryCheck/test.py`: small manual diagnostic for inspecting HH
  sensible-heat quality results; it is not a production step.

### Statistics and input preprocessing

- `Statistics/S0_cropERA5_t2m_US_2001_2025.slurm`: crop daily ERA5 2-m
  temperature for the North American analysis.
- `Statistics/S0_cropGLEAM_SMrz_US_2001_2024.slurm`: merge and crop daily
  GLEAM root-zone soil moisture.
- `Statistics/S0_daymean_cropERA5_Z500_NorthAmerica_1979_2021.slurm`: create
  the daily wide-domain North American ERA5 Z500 file.
- `Statistics/S0_daymean_cropERA5_Z500anomaly_NorthAmerica.slurm`: create the
  daily wide-domain North American ERA5 Z500-anomaly file.
- `Statistics/S1_sitePairs.py`: form cross-land-cover site pairs and groups.
- `Statistics/S2_0basis_identifyHeatwaves.py`: shared heatwave-analysis
  implementation used by S2a-S2c.
- `Statistics/S2a_FLUXNET_groupClimatology.py`: FLUXNET group-climatology
  heatwave experiment.
- `Statistics/S2a_jobsubmit.slurm`: submit S2a.
- `Statistics/S2b_FLUXNET_siteClimatology.py`: FLUXNET site-climatology
  heatwave experiment.
- `Statistics/S2b_jobsubmit.slurm`: submit S2b.
- `Statistics/S2c_ERA5_groupClimatology.py`: ERA5 group-climatology heatwave
  experiment.
- `Statistics/S2c_jobsubmit.slurm`: submit S2c.
- `Statistics/S3_MJJAS_temperaturePDF.py`: compare site MJJAS temperature
  distributions.

### Composite analysis

- `Composite/S1_DD_heatwaveComposite.py`: site-event daily composites.
- `Composite/S2_DD_groupHeatwaveComposite.py`: common group-event daily
  composites.
- `Composite/S3_extractGLEAM_SMrz.py`: extract site GLEAM soil moisture.
- `Composite/S3_extractGLEAM_SMrz.slurm`: submit the GLEAM extraction.
- `Composite/S3_GLEAM_SMrz_groupHeatwaveComposite.py`: GLEAM soil-moisture
  composites around group heatwaves.
- `Composite/S4_Z500anom_groupHeatwaveCenterComposite.py`: Z500-anomaly
  composites around group heatwave centers.
- `Composite/S4_Z500anom_groupHeatwaveCenterComposite.slurm`: submit the Z500
composite analysis.
- `Composite/plot_Z500_group3_4_7_individual_evolution.py`: create separate
  Z500 evolution figures for Groups 3, 4, and 7 from the saved composite.
- `Composite/S5_groupEventMeanScatter.py`: event-mean temperature, EF, and
  antecedent soil-moisture scatterplots.

### Result comparison figures

- `Result_comparison_figures/plot_group3_4_7_MJJAS_temperature_PDF.py`: make
  separate MJJAS temperature-distribution figures for Groups 3, 4, and 7.
- `Result_comparison_figures/plot_group_6panel_DD_composites_no_EF.py`: make
  six-panel DD composites for Groups 3, 4, and 7.
- `Result_comparison_figures/plot_group_events_extended_day8.py`: extend the
  Group 4 and 7 group-event composites through Day +8.
- `Result_comparison_figures/plot_landcover_delta_group_events.py`: compare
  land-cover differences during Group 3 and 4 heatwaves.
- `Result_comparison_figures/plot_peak_day_HH_flux_composites.py`: make
  peak-day half-hourly energy-flux composites for Groups 3, 4, and 7.
- `Result_comparison_figures/plot_all_groups_pairwise_landcover_delta_T_EF.py`:
  calculate pairwise land-cover temperature and EF composites for all groups.
- `Result_comparison_figures/plot_first_three_pairs_all_event_processes.py`:
  plot individual-event adjusted temperature and EF trajectories for the
  first three pairs.
- `Result_comparison_figures/plot_pairwise_adjusted_deltaT_deltaLE_colored_by_climatology_deltaLE.py`:
  compare Day 0-3 adjusted temperature and latent-heat differences across
  pairs.

## tmp

Temporary code and outputs. This folder is ignored by Git.

Files ending in `.tmp`, `.err`, `.out`, and `.log` are also ignored by Git.
