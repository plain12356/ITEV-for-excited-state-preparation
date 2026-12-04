#!/bin/bash
cd "$(dirname "$0")"
ls jobs_noise/*.sh | xargs -n1 -P 8 bash
echo NOISE DONE
