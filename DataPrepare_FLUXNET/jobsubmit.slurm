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


module load conda
export PYTHONPATH=/home/hu1029/Nature_Serendipity:$PYTHONPATH

python S1_filterSites.py

echo "###########DONE###########"


