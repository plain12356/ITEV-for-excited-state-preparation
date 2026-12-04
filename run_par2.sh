#!/bin/bash
cd "$(dirname "$0")"
ls jobs/*.sh | xargs -n1 -P 8 bash
echo PAR2 DONE
