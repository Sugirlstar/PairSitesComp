#!/bin/bash
#SBATCH -A ccrc
#SBATCH --partition=cpu
#SBATCH --job-name=jupyter_job
#SBATCH --output=jupyter-%J.log
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=64
#SBATCH --cpus-per-task=1
#SBATCH --time=3:00:00

module load conda

PORT=$(shuf -i 8000-9999 -n 1)
HOSTNAME=$(hostname -f)
BIND_IP=127.0.0.1      # bind Jupyter to localhost on the compute node (safer)

echo "=================================================================="
echo " VS Code on LOGIN NODE -> connect to Jupyter on COMPUTE NODE"
echo
echo "1) In a terminal on the LOGIN NODE (where your VS Code Remote-SSH session runs),"
echo "   create a local tunnel to the compute node:"
echo "   ssh -N -L ${PORT}:${BIND_IP}:${PORT} ${USER}@${HOSTNAME}"
echo
echo "   (Leave this tunnel running.)"
echo
echo "2) In VS Code (already connected to the LOGIN NODE), open Command Palette:"
echo "   Jupyter: Specify Jupyter Server for Connections"
echo "   Choose 'Existing' and paste:"
echo "   http://127.0.0.1:${PORT}/?token=<copy token from Jupyter output below>"
echo "=================================================================="

# Start Jupyter bound to localhost ONLY on the compute node
jupyter lab --no-browser --ip=${BIND_IP} --port=${PORT}
