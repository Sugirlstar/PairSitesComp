#!/bin/bash
#SBATCH -A ccrc
#SBATCH --partition=cpu
#SBATCH --job-name=crop_gleam_smrz
#SBATCH --output=./logs/S0_crop_gleam_smrz_%j.out
#SBATCH --error=./logs/S0_crop_gleam_smrz_%j.err
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=32G
#SBATCH --time=4:00:00

set -euo pipefail

module load gcc/11.1.0
module load openmpi/4.1.6
module load cdo

input_dir="/depot/wanglei/data/GLEAM/v4.2"
output_dir="/scratch/bell/hu1029/Data/processed/GLEAM"
output_file="${output_dir}/GLEAM_v4.2a_SMrz_NorthAmerica_2001_2024_daily.nc"
grid_file="/home/hu1029/FluxNet_LAHW/Statistics/GLEAM_v4.2_global_grid.txt"

start_year=2001
end_year=2024
input_files=()

mkdir -p "$output_dir"

if [[ ! -f "$grid_file" ]]; then
    echo "ERROR: missing CDO grid description: $grid_file" >&2
    exit 1
fi

# Build an explicit, chronologically ordered input list and stop immediately
# if any expected annual file is unavailable.
for year in $(seq "$start_year" "$end_year"); do
    annual_file="${input_dir}/SMrz_${year}_GLEAM_v4.2a.nc"
    if [[ ! -f "$annual_file" ]]; then
        echo "ERROR: missing input file: $annual_file" >&2
        exit 1
    fi
    input_files+=("$annual_file")
done

echo "Merging ${#input_files[@]} annual SMrz files"
echo "Output: $output_file"

# GLEAM uses -180--180 longitude, but its lat/lon variables lack the CF
# attributes CDO needs to recognize them as a geographic grid. Assign the
# known native 0.1-degree grid before cropping to the ERA5-equivalent domain.
cdo -O -P "${SLURM_CPUS_PER_TASK}" -f nc4 \
    -sellonlatbox,-130,-65,25,55 \
    -setgrid,"$grid_file" \
    -mergetime "${input_files[@]}" \
    "$output_file"

# Verify the variable, grid, dates, and number of daily time steps.
cdo sinfo "$output_file"
cdo showname "$output_file"
cdo showdate "$output_file"
cdo ntime "$output_file"
ls -lh "$output_file"

echo "###########DONE###########"
