# -*- coding: utf-8 -*-
"""
Created on Wed Jul  2 13:36:10 2025

@author: Gabriel Lundin
"""

#                                             #
# UCTP Benchmarker Skeleton: Dataset Creation #
#                                             #

# to be run before sending data to the UCTP. 
# Does not need to be run every time UCTP is evaluated

# === Import Required Libraries ===
import numpy as np
import os

# === Import Local Dependencies ===
import libraries.apiIntegration as apiI
from libraries.propagator import TLEpropagator
from libraries.orbitAssociation import orbitAssociation

# import 

# === Define Functions ===

# Function to authenticate access to UDL
# Function to get Obs according to selections
# Function to get Reference State Vectors
# Function to verify occurance of satNo in both Obs and Reference State Vectors
# Function to select dataset
# Function to decorrelate Obs

# === Main Execution Block ===

# Fix potential current working dir issues
os.chdir(os.path.dirname(os.path.abspath(__file__)))

# Somehow select what kind of dataset user wants
# TODO: For now, we're just using default data/calibration satellites
satIDs = np.array([1328, 5398, 7646, 8820, 16908, 19751, 20026, 22195, 22314, 22824, 23613, 24876, 25544, 26360, 27566, 27944, 32711, 36508, 39070, 39086, 39504, 40730, 41240, 41335, 42915, 43476, 43477, 43873, 46826, 48859])

timeframe = 1
timeunit = 'days'
end_timestamp = 'now'

# Authenticate
# This is Gabriel's login, future pull from operator
UDL_token = "Z2FicmllbC5sdW5kaW46MjAyNVImY2sjdE1AbjA2MDI="
ESA_token = "ImUyZWM1M2ViLTRlM2UtNGYwYy05YjBkLTVkZGU2YTAxNzdjYyI.-lBJphYv0O3j0LTEJgU7pcycifQ" 
    
# Perform API call and obtain obs data, reference orbits, and decorrelated dataset
# This function already handles intersection conflicts
dataset, obsTruthData, orbitTruthData, satIDs, performance_info = apiI.generate_dataset(UDL_token, ESA_token, satIDs, timeframe, timeunit, endTime=end_timestamp, elset_mode=True)

if __name__ == "__main__":
    a_s, r, na_s = orbitAssociation(orbitTruthData, orbitTruthData, TLEpropagator, elset_mode=True)






