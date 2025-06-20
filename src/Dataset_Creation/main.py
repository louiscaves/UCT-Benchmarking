#                                             #
# UCTP Benchmarker Skeleton: Dataset Creation #
#                                             #

# to be run before sending data to the UCTP. 
# Does not need to be run every time UCTP is evaluated

# === Import Required Libraries ===
import numpy as np

# === Import Local Dependencies ===
import api_integration as api_i
# import 

# === Define Functions ===

# Function to authenticate access to UDL
# Function to get Obs according to selections
# Function to get Reference State Vectors
# Function to verify occurance of satNo in both Obs and Reference State Vectors
# Function to select dataset
# Function to decorrelate Obs

# === Main Execution Block ===

# Somehow select what kind of dataset user wants
api_options = {
    # Source
    "udl": True, 
    "esa": False, 
    "spacetrack": False,
    # incomplete <!>
    # Select Observation Data Type (EO, RF, RADAR) 
    "eo": True,
    "rf": False,
    "radar": False,
    # Select Orbital Plane (LEO, GEO, MEO, HEO)
    "leo": True,
    "meo": True,
    "geo": True,
    "heo": True,
    # Select Data Quality (Unknown Sensor Type, Unknown Calibration, Unknown Calibration, Small % of Orbit Tracked, Limited Obs, Long Period b/w tracks, Normal)
        #NOTE: for limited data, query for anything with more than minimum data amount
    "unknown_sensor_type": False,
    "unknown_calibration": False,
    "small_percent": False, #TODO: make the orbital parameter based on polygon area in great circle
    # Select Time Period (1 Day, 3 Days, 1 Week, 3 Weeks, Custom)
    #TODO: make preset time ranges for easy standard testing
    #NOTE: ALL TIMES AS JULIAN DATE 
    "time_start": 2460844.41142 - 1,
    "time_end": 2460844.41142 - 0,
    # Select Events (Maneuver b/w Obs, Breakup, Long Duration Low Thrust, None)
    "maneuver_bw_obs": False,
    "ldlt_maneuver": False,
    "breakup": False,
    # Select Satellite-Specific Data (HAMR, Close Proximity, Average Sat., Calibration Sat.)
    "hamr": True,
    "close_prox": True,
    "avg_sat": True,
    "calibration_sat": True
}

# Authenticate
username = input("Username: ")
password = input("Password: ")
if api_options['udl']:
    udl_token = api_i.UDL_token_gen(username, password)
if api_options['spacetrack']:
    spacetrack_token = api_i.spacetrack_token_gen()
    
dataset, obsTruthData, orbitTruthData, satIDs, time_info = api_i.generate_dataset(UDL_token, satIDs, timeframe, timeunit)

# Cull to optical only for now (done this way cause UDL doesn't allow filtering on type)
obsTruthData = obsTruthData[obsTruthData['type'] == 'OPTICAL']

# Save all generated dataframes
obsTruthData.to_csv("truth_obs.csv", index=False)
orbitTruthData.to_csv("truth_state_vectors.csv", index=False)
dataset.to_csv("dataset.csv", index=False)

# Gather state vector data on reference orbits


# Gather observation data on reference orbits
# Take intersection of data to ensure there are obs and reference state vectors for all included sats.
# Verify there is enough data for a full set
# Decorrelate data: remove NoradID / Satellite Number for data to send to UCTP
# Downsample: if data had a greater number of real obs than data quality selection, remove some at random
# Output Observations in the json format as follows:
'''
format here
'''
# UCTP takes output ...