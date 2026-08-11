#!/bin/bash
#SBATCH -A ccrc
#SBATCH --partition=cpu
#SBATCH --job-name=heatwave_era5raw
#SBATCH --output=./logs/S2c_era5raw_%j.out
#SBATCH --error=./logs/S2c_era5raw_%j.err
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=1
#SBATCH --cpus-per-task=1
#SBATCH --mem=32G
#SBATCH --time=2:00:00

/home/hu1029/.conda/envs/mybase/bin/python \
    /home/hu1029/FluxNet_LAHW/Statistics/S2c_ERA5_groupClimatology.py

echo "###########DONE###########"
