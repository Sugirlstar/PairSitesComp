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
#SBATCH --time=6:00:00

cd /scratch/bell/hu1029/Data/raw/AmeriFlux/FLUXNET

for f in *.zip

do
    d="${f%.zip}"
    if [ -d "$d" ]; then
        echo "Skipping $f (directory $d already exists)"
        continue
    fi

    echo "Extracting $f ..."
    mkdir "$d"
    unzip -q "$f" -d "$d"

done