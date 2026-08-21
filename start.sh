#!/bin/bash

# go into local folder of the bash script
cd "$(dirname "$0")"

source .venv/bin/activate
python3 main.py