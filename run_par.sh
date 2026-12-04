#!/bin/bash
cd "$(dirname "$0")"
export ROOT="$PWD"; mkdir -p results/_parts
tr '\n' '\0' < par_jobs.txt | xargs -0 -P 8 -I CMD bash -c CMD
echo PAR DONE
