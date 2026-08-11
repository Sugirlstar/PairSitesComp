#!/bin/bash
#SBATCH -A ccrc
#SBATCH --partition=cpu
#SBATCH --job-name=z500_daymean_wide
#SBATCH --output=/home/hu1029/FluxNet_LAHW/Statistics/logs/S0_z500_daymean_wide_1979_2021_%j.out
#SBATCH --error=/home/hu1029/FluxNet_LAHW/Statistics/logs/S0_z500_daymean_wide_1979_2021_%j.err
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=32G
#SBATCH --time=4:00:00

set -euo pipefail

module load gcc/11.1.0
module load openmpi/4.1.6
module load cdo

input_file="/scratch/bell/hu1029/Data/processed/ERA5_Z500_6hr_1979_2021_1dg.nc"
output_dir="/scratch/bell/hu1029/Data/processed"
output_file="${output_dir}/ERA5_Z500_daily_NorthAmericaWide_1979_2021_1dg.nc"
expected_days=15706

mkdir -p "$output_dir" /home/hu1029/FluxNet_LAHW/Statistics/logs

if [[ ! -f "$input_file" ]]; then
    echo "ERROR: missing input file: $input_file" >&2
    exit 1
fi

echo "Input:  $input_file"
echo "Output: $output_file"

# The widened domain is 160 W--35 W and 5 N--75 N. In the source's
# 0--359-degree convention, the longitude limits are 200--325 E.
# Calculate daily means from the four 6-hourly fields before cropping.
cdo -O -P "${SLURM_CPUS_PER_TASK}" -f nc4 \
    -sellonlatbox,200,325,5,75 \
    -daymean \
    "$input_file" \
    "$output_file"

# Check variable, grid, dates, and the complete 1979--2021 daily record.
cdo sinfo "$output_file"
cdo showname "$output_file"
cdo showdate "$output_file"
actual_days=$(cdo -s ntime "$output_file")
echo "Daily time steps: $actual_days"

if [[ "$actual_days" -ne "$expected_days" ]]; then
    echo "ERROR: expected $expected_days daily steps, found $actual_days" >&2
    exit 1
fi

ls -lh "$output_file"
echo "###########DONE###########"
