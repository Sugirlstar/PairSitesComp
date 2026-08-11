#!/bin/bash
#SBATCH -A ccrc
#SBATCH --partition=cpu
#SBATCH --job-name=z500anom_hwcenter
#SBATCH --output=/home/hu1029/FluxNet_LAHW/Composite/logs/S4_z500anom_hwcenter_%j.out
#SBATCH --error=/home/hu1029/FluxNet_LAHW/Composite/logs/S4_z500anom_hwcenter_%j.err
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=1
#SBATCH --cpus-per-task=1
#SBATCH --mem=32G
#SBATCH --time=3:00:00

set -euo pipefail

mkdir -p /home/hu1029/FluxNet_LAHW/Composite/logs

/home/hu1029/.conda/envs/mybase/bin/python \
    /home/hu1029/FluxNet_LAHW/Composite/S4_Z500anom_groupHeatwaveCenterComposite.py

echo "###########DONE###########"
