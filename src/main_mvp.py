# -*- coding: utf-8 -*-
"""
Created on Fri Jun 20 15:41:21 2025

@author: Gabriel Lundin
"""

import os, sys, subprocess

# Change the working directory in case it was messed up
os.chdir(os.path.dirname(os.path.abspath(__file__)))

# Generate dataset
subprocess.run([sys.executable, "Create_Dataset.py"], check=True)

# Run dummy UCTP
from libraries.dummy_uctp import dummy as UCTP
UCTP("./data/truth_obs.csv", "")

# Run evaluation
subprocess.run([sys.executable, "Evaluation.py"], check=True)