# -*- coding: utf-8 -*-
"""
Created on Wed Jul  2 13:36:10 2025

@author: Gabriel Lundin
"""

# === Import Required Libraries ===
import numpy as np
import os
import time

# === Import Local Dependencies ===
import libraries.apiIntegration as apiI
from libraries.propagator import TLEpropagator
from libraries.orbitAssociation import orbitAssociation
from libraries.stateMetrics import stateMetrics

from libraries.timerClass import Timer

# Fix potential current working dir issues
os.chdir(os.path.dirname(os.path.abspath(__file__)))

t = Timer()

t.mark('Start')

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
start_time = time.perf_counter()
dataset, obsTruthData, orbitTruthData, satIDs, performance_info = apiI.generate_dataset(UDL_token, ESA_token, satIDs, timeframe, timeunit, endTime=end_timestamp, elset_mode=True)

t.mark('Data Collection')

# Dummy data corruption

import pandas as pd
import numpy as np
import orekit
from orekit.pyhelpers import setup_orekit_curdir
from org.orekit.propagation.analytical.tle import TLE

# Initialize Orekit
vm = orekit.initVM()
setup_orekit_curdir()  # Assumes 'orekit-data.zip' in current dir

# Random COSPAR generator
def generate_random_cospar():
    year = np.random.randint(10, 100)       # YY
    launch = np.random.randint(1, 367)      # up to 366 launches
    piece = chr(np.random.randint(65, 91))  # 'A'-'Z'
    return year, launch, piece

# Function to add noise and randomize IDs
def add_noise_to_tle_orekit(line1, line2, noise_config):
    tle = TLE(line1, line2)

    # Extract orbital elements
    inc = tle.getI()
    ecc = tle.getE()
    raan = tle.getRaan()
    argp = tle.getPerigeeArgument()
    mean_anomaly = tle.getMeanAnomaly()
    bstar = tle.getBStar()
    epoch = tle.getDate()

    # Add noise with clamps / bounds
    inc += np.random.normal(0, noise_config.get("inc", 0.0))
    ecc += np.random.normal(0, noise_config.get("ecc", 0.0))
    raan += np.random.normal(0, noise_config.get("raan", 0.0))
    argp += np.random.normal(0, noise_config.get("argp", 0.0))
    mean_anomaly += np.random.normal(0, noise_config.get("mean_anomaly", 0.0))
    bstar += np.random.normal(0, noise_config.get("bstar", 0.0))
    epoch_shift = noise_config.get("epoch_days", 0.0)
    epoch = epoch.shiftedBy(np.random.normal(0, epoch_shift * 86400))

    # Clamp eccentricity to physically valid ranges
    ecc = np.clip(ecc, 1e-7, 0.9999999)

    # Clamp inclination [0, pi]
    inc = np.clip(inc, 0, np.pi)
    
    mean_anomaly = np.clip(mean_anomaly, 0, None)
    
    raan = np.clip(raan,0,2*np.pi)
    argp = np.clip(argp,0,2*np.pi)

    # Classification must be a single character string
    classification = tle.getClassification()
    if isinstance(classification, str):
        classification = classification.strip()[0]
    else:
        classification = 'U'  # fallback unclassified

    # Generate random NORAD ID and COSPAR
    sat_num = np.random.randint(1, 99999)
    launch_year = np.random.randint(0, 100)
    launch_number = np.random.randint(1, 367)
    launch_piece = chr(np.random.randint(65, 91))  # 'A' - 'Z'

    # Construct new TLE object
    new_tle = TLE(
        int(sat_num),
        str(classification)[0],
        int(launch_year),
        int(launch_number),
        str(launch_piece)[0],
        int(tle.getEphemerisType()),
        int(tle.getElementNumber()),
        epoch,
        tle.getMeanMotion(),
        float(tle.getMeanMotionFirstDerivative()),
        float(tle.getMeanMotionSecondDerivative()),
        float(ecc),
        float(inc),
        float(argp),
        float(raan),
        float(mean_anomaly),
        int(tle.getRevolutionNumberAtEpoch()),
        float(bstar),
    )

    return new_tle.getLine1(), new_tle.getLine2()

# Main function to apply to DataFrame
def generate_noisy_tles_orekit(df, noise_config=None):
    if noise_config is None:
        noise_config = {
            "inc": np.deg2rad(0.01),
            "ecc": 1e-6,
            "raan": np.deg2rad(0.01),
            "argp": np.deg2rad(0.01),
            "mean_anomaly": np.deg2rad(0.01),
            "mean_motion": 1e-4,
            "bstar": 1e-6,
            "epoch_days": 0.01
        }

    noisy_rows = df.apply(
        lambda row: add_noise_to_tle_orekit(row['line1'], row['line2'], noise_config),
        axis=1
    )

    df_noisy = df.copy()
    df_noisy[['line1', 'line2']] = pd.DataFrame(noisy_rows.tolist(), index=df.index)
    return df_noisy

orbitNoisyData = generate_noisy_tles_orekit(orbitTruthData)
orbitNoisyData["elset"] = orbitNoisyData.apply(lambda row: apiI.parseTLE(row['line1'], row['line2']), axis=1)

t.mark('Noise Injection')

# Association
if __name__ == "__main__":
    a_s, r, na_s = orbitAssociation(orbitTruthData, orbitNoisyData, TLEpropagator, elset_mode=True)
    
    t.mark("Orbit Association")
    
    state_results = stateMetrics(orbitTruthData, orbitNoisyData, TLEpropagator, elset_mode=True)
    
    t.mark("State Metrics")

    t.report()






