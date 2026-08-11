#!/bin/bash
#SBATCH -A ccrc
#SBATCH --partition=cpu
#SBATCH --job-name=crop_era5_t2m
#SBATCH --output=./logs/S0_crop_era5_t2m_%j.out
#SBATCH --error=./logs/S0_crop_era5_t2m_%j.err
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=1
#SBATCH --cpus-per-task=1
#SBATCH --mem=16G
#SBATCH --time=2:00:00

set -euo pipefail

module load gcc/11.1.0
module load openmpi/4.1.6
module load cdo

input_file="/scratch/bell/hu1029/Data/processed/ERA5_t2m/ERA5_t2m_global_1979_2025_daily.nc"
output_file="/scratch/bell/hu1029/Data/processed/ERA5_t2m/ERA5_t2m_NorthAmerica_2001_2025_daily.nc"

# All 51 grouped sites lie within 31.59--46.24 N and 121.77--74.38 W.
# The wider box below retains a margin around every site. The input longitude
# convention is 0--360 E, so 230--295 E corresponds to 130--65 W.
cdo -O \
    -sellonlatbox,230,295,25,55 \
    -seldate,2001-01-01,2025-12-31 \
    "$input_file" \
    "$output_file"

cdo sinfo "$output_file"
ls -lh "$output_file"

echo "###########DONE###########"
