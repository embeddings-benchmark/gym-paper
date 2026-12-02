#!/bin/bash
#SBATCH -J trecdl-sub
#SBATCH -p guest
#SBATCH -c 16
#SBATCH --mem=160G
#SBATCH -t 4:00:00
#SBATCH --exclude=slinky-1
#SBATCH -o /data/home/niklas/adnan/rcp-baseline/trecdl/build_subcorpus.%j.out
cd /data/home/niklas/adnan/rcp-baseline/trecdl
/data/home/niklas/adnan/MTEB-gym/.venv/bin/python -u build_subcorpus.py 1000
