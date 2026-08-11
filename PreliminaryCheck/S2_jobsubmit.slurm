#!/bin/bash
#SBATCH -A ccrc
#SBATCH --partition=cpu
#SBATCH --job-name=datapreprocess
#SBATCH --output=debugresult_%j.out
#SBATCH --error=debugerror_%j.err
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=1
#SBATCH --cpus-per-task=1
#SBATCH --mem=32G
#SBATCH --time=3:00:00


/home/hu1029/.conda/envs/mybase/bin/python \
    /home/hu1029/FluxNet_LAHW/PreliminaryCheck/S2_filterMerge.py

echo "###########DONE###########"

