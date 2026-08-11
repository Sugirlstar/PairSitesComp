#!/bin/bash
#SBATCH -A ccrc
#SBATCH --partition=cpu
#SBATCH --job-name=datapreprocess
#SBATCH --output=./logs/debugresult_%j.out
#SBATCH --error=./logs/debugerror_%j.err
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=1
#SBATCH --cpus-per-task=1
#SBATCH --mem=32G
#SBATCH --time=1:00:00


/home/hu1029/.conda/envs/mybase/bin/python \
    /home/hu1029/FluxNet_LAHW/Statistics/S2b_FLUXNET_siteClimatology.py

echo "###########DONE###########"
