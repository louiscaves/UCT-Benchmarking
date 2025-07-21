#                                             #
# UCTP Benchmarker Skeleton: Dataset Creation #
#                                             #

# to be run before sending data to the UCTP. 
# Does not need to be run every time UCTP is evaluated

# === Import Required Libraries ===
import numpy as np
import os
import json

# === Import Local Dependencies ===
import libraries.apiIntegration as apiI
from libraries.unitConversion import unitConversion
import libraries.dataManipulation as dataM

from libraries.timerClass import Timer

from libraries.dataManipulation import binTracks

from libraries.TLEGeneration import TLEGeneration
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

if __name__ == "__main__":

    t = Timer()
    
    t.mark('Start')
    
    # Somehow select what kind of dataset user wants
    # TODO: For now, we're just using default data/calibration satellites
    satIDs = np.array([1328, 5398, 7646, 8820, 16908, 19751, 20026, 22195, 22314, 22824, 23613, 24876, 25544, 26360, 27566, 27944, 32711, 36508, 39070, 39086, 39504, 40730, 41240, 41335, 42915, 43476, 43477, 43873, 46826, 48859])
    
    timeframe = 32
    timeunit = 'hours'
    end_timestamp = 'now'
    
    '''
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
    '''
    
    # Authenticate
    # This is Gabriel's login, future pull from operator
    UDL_token = "Z2FicmllbC5sdW5kaW46MjAyNVImY2sjdE1AbjA2MDI="
    ESA_token = "ImUyZWM1M2ViLTRlM2UtNGYwYy05YjBkLTVkZGU2YTAxNzdjYyI.-lBJphYv0O3j0LTEJgU7pcycifQ" 
    



    # Perform API call and obtain obs data, reference orbits, and decorrelated dataset
    # This function already handles intersection conflicts
    dataset, obsTruthData, svTruthData, elsetTruthData, satIDs, performance_info = apiI.generateDataset(UDL_token, ESA_token, satIDs, timeframe, timeunit, endTime=end_timestamp)
    t.mark('Data Collection')
    svTruthData = unitConversion(svTruthData)
    t.mark('Unit Conversion')


    binned, _ = binTracks(obsTruthData, svTruthData)
    print(binned)
    TLETruthData = TLEGeneration(obsTruthData, svTruthData)
    t.mark('TLE Generation')
    
    # Verify there's enough data for a full set
     # TODO
    
    # Downsample: if data had a greater number of real obs than data quality selection, remove some at random
    # TODO
    #obsTruthData, dataset, p_reached = dataM.downsampleData(obsTruthData, dataset, svTruthData, {'sats': None, 'p_bounds': (0.5,0.7), 'p_coverage': 0.25}, {'sats': None, 'p_bounds': (0.5,0.7), 'p_track': 2}, {'sats': None, 'p_bounds': (0.5,0.7), 'obs_max': 50}, bins=10, rand=None)
    #obsTruthData, dataset, p_reached = dataM.downsampleData(obsTruthData, dataset, svTruthData, {'sats': None, 'p_bounds': (0.0,0.7), 'p_coverage': 0.25}, {'sats': None, 'p_bounds': (0.0,0.7), 'p_track': 2}, {'sats': None, 'p_bounds': (0.0,0.7), 'obs_max': 50}, bins=10, rand=None)
    t.mark('Downsampling')
    
    # Save all data as csv (input into blackbox)
    # Output is in UDL format for now
    '''
    Insert format once we make changes
    '''
    #tr, m = dataM.binTracks(obsTruthData, svTruthData)
    t.mark('Track Binning')
    
    #output_json = apiI.saveDataset(obsTruthData, dataset, svTruthData, elsetTruthData, './data/output_dataset.json')
    t.mark('Save JSON')
    
    '''
    output_json = apiI.saveDataset(obsTruthData, dataset, svTruthData, elsetTruthData, './data/Patrick_answer_key.json')
    
    with open('./data/Patrick_obs_output_dataset.json', 'w') as f:
        json.dump(output_json['dataset_obs'], f)
    '''
    
    
    #o, d, s, e = apiI.loadDataset('./data/output_dataset.json')
    t.mark('Load JSON')
    
    t.report()
    
    #svTruthData['cov_matrix'] = svTruthData['cov_matrix'].apply(lambda arr: json.dumps(arr.tolist()))
    #obsTruthData.to_csv("./data/ref_obs.csv", index=False)
    #svTruthData.to_csv("./data/ref_orbits.csv", index=False)
    #dataset.to_csv("./data/dataset.csv", index=False)
    
    # Send to UCTP...