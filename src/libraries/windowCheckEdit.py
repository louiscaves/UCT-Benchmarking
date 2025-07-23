# %% [markdown]
# # Window Check Bin Search Script
# This script finds the highest-scoring window-sized bin within a dataset using bisection and sliding.

# %%
import math
import numpy as np
import pandas as pd
import random
import libraries.apiIntegration as UDL
import itertools as it
import datetime as dt
from libraries.basicScoringFunction import basicScoring

# %% [markdown]
# ### Helper Functions

    



def batchPull(code, start_epoch, end_epoch, UDL_token):

    ''' 
    code must be DatasetCode object class

    start/end epochs UDL date time format
    '''

    start_time=UDL.UDLToDatetime(start_epoch)
    end_time=UDL.UDLToDatetime(end_epoch)
    batchsize=end_time-start_time

    sensor_types = [key for key, value_list in code.sensor_superiors.items() if code.SensorType in value_list]
    print(sensor_types)
        
    if code.Regime in ['LEO','GEO','MEO']:
        regimes = code.Regime
    else:
        component_regimes = it.islice(code.regime_superiors.items,4)
        regimes = [key for key, value_list in component_regimes if code.Regime in value_list]
    print(regimes)

    time_window = int(code.TimeWindow)
    print(time_window)

    set_data = pd.DataFrame()
    param_dict={}
    data_list =list()
    if isinstance(sensor_types,str):
        sensor_types=[sensor_types]
    for sensor_type in sensor_types:
        service = code.sensor_type_queries[sensor_type]
        if isinstance(regimes,str):
            regimes=[regimes]
        
        for regime in regimes:
            param_dict={'range':code.regime_ranges[regime],
                        'uct':'false',
                        'dataMode':'REAL'}

            steps=dt.timedelta(minutes=0)
            while steps<batchsize:
            
                final_dict = param_dict.copy()
                final_dict['obTime']=UDL.datetimeToUDL(start_time+steps)+'..'+UDL.datetimeToUDL(start_time+dt.timedelta(minutes=10)+steps)
                steps +=dt.timedelta(minutes=10)
                data = UDL.UDLQuery(UDL_token,service,final_dict)
                if not data.empty:
                    data_list.append(data)
    data_compiled = pd.concat(data_list,ignore_index=True)
            


    return(data_compiled)



# %%
def normalizeTime(data):
    # Determine newest epoch
    tf = data["epoch"].max()

    # Apply new column containing normalized epochs 
    normalized_time = data["epoch"].apply(lambda t: (tf - t).total_seconds() / 86400.0)
    return normalized_time




# %%
def expFunc(window_size, batch_size, iteration, decay_rate=0.1):
    if batch_size <= window_size:
        return window_size
    return window_size + (batch_size - window_size) * math.exp(-decay_rate * iteration)




# %%
def thresholdCheck(batch_temp, thresh_des, code):
        
    # Call the scoring function to find the threshold for the data
    thresh_curr, _ = basicScoring(code, batch_temp, satData = pd.read_csv("data/satelliteData_Full.csv"))

    # Return boolean based on threshold
    if thresh_curr >= thresh_des:
        return True
    else:
        return False





# %%
def slide(bin, window_size, slide_res, thresh_des, code):

    # Ensure resolution is at most half the window width (no loss of information)
    if slide_res > window_size / 2:
        slide_res = window_size / 2

    # Initialize best bin variables for loop
    score_best = -1
    bin_best = None
    orbElems_best = None

    # Get time range of the current bin
    t_min = bin["epochNormalized"].min()
    t_max = bin["epochNormalized"].max()
    tc = t_min

    # Loop through window size sub bins within the bin
    while tc + window_size <= t_max:
        t0 = tc
        tf = tc + window_size
        sub_bin = bin[(bin["epochNormalized"] >= t0) & (bin["epochNormalized"] <= tf)]
        score_temp, orbElems_temp = basicScoring(code, sub_bin, satData = pd.read_csv("data/satelliteData_full.csv"))
        if score_temp > score_best:
            score_best = score_temp
            bin_best = sub_bin
        tc += slide_res

    # Force final bin (for no loss of information)
    t0_forced = t_max - window_size
    sub_bin = bin[(bin["epochNormalized"] >= t0_forced) & (bin["epochNormalized"] <= t_max)]
    score_temp, orbElems_temp = basicScoring(code, sub_bin, satData = pd.read_csv("data/satelliteData_full.csv"))
    if score_temp > score_best:
        score_best = score_temp
        bin_best = sub_bin
        orbElems_best = orbElems_temp

    # Return the best bin of size window size
    return bin_best, score_best, orbElems_best





# %%
def bisect(window_size, batch, thresh_des, slide_res, code):
    score_best = -1
    bin_best = None
    orbElems_best = None

    def recurse(bin):
        nonlocal score_best, bin_best

        # Get time range of the current bin
        t0 = bin["epochNormalized"].min()
        tf = bin["epochNormalized"].max()
        duration = tf - t0

        # Check threshold and if large enough
        check, _ = thresholdCheck(bin, thresh_des, code)
        if check and (duration / 2 >= 2.01 * window_size):

            print("Bin can be bisected and is valid!!")
            tm = (t0 + tf) / 2
            bin_left = bin[bin["epochNormalized"] >= (tm - 0.5 * window_size)]
            bin_right = bin[bin["epochNormalized"] < (tm + 0.5 * window_size)]

            print("Bisected Bin: LEFT")
            print(bin_left["epochNormalized"])
            recurse(bin_left)

            print("Bisected Bin: RIGHT")
            print(bin_right["epochNormalized"])
            recurse(bin_right)

        # Bin is valid but is minimum size and must be swept
        elif check:

            print("Bin cannot be bisected but is valid!!")
            print("Slide Entered")
            print(f"Initial bin size prior to slide: {duration}")
            bin_temp, score_temp, orbElems_temp = slide(bin, window_size, slide_res, thresh_des, code)

            print("BEST BIN FROM SLIDE")
            print(bin_temp["epochNormalized"], score_temp)
            print(f"Bin size after slide: {bin_temp["epochNormalized"].max() - bin_temp["epochNormalized"].min()}")

            if score_temp > score_best:
                score_best = score_temp
                bin_best = bin_temp
                orbElems_best = orbElems_temp

        else:
            print("Bin is not valid!!")

    recurse(batch)
    return bin_best, score_best, orbElems_best







# %%
def windowCheck(window_size, batch_size, slide_res, code, start_epoch, end_epoch, UDL_token, threshold_scores = [0, 4, 3, 3, 2, 2, 2, 1, 1, 1, 1]):
    
    # Initialize score, bin, and termination flag values for loop
    score_temp = 0
    score_best = -1
    bin_temp = None
    bin_best = None
    orbElems_temp = None
    
    # Loop through batches until end of thresholds
    for i in range(1, len(threshold_scores)):

        # Determine threshold to beat
        thresh_des = threshold_scores[i]
        
        # Convert to times to UDL format
        start_epoch_UDL = UDL.datetimeToUDL(start_epoch)
        end_epoch_UDL = UDL.datetimeToUDL(end_epoch)

        # Pull the initial data
        print("Pull entered")
        data = batchPull(code, start_epoch_UDL, end_epoch_UDL, UDL_token)
        print("Pull Complete")

        # Convert to datetime object
        data["epoch"] = pd.to_datetime(data["obTime"])
        
        # Sort the observations into chronological order
        data_sorted = data.sort_values(by="epoch").reset_index(drop=True)

        # Normalize the epochs
        data_sorted["epochNormalized"] = normalizeTime(data_sorted)

        print("-------------NEW BATCH-------------")
        print(data_sorted["epochNormalized"])
        
        # Initial threshold check
        data_sorted.to_csv("data_sorted.csv", index=False)
        if thresholdCheck(data_sorted, thresh_des, code):
            
            print("Bisect Entered")
            
            bin_temp, score_temp, orbElems_temp = bisect(window_size, data_sorted, thresh_des, slide_res, code)


            if score_temp > score_best:
                score_best = score_temp
                bin_best = bin_temp
                orbElems_best = orbElems_temp
        else:
            print("Bisect Skipped")

        # Exit loop if threshold corresponding to that iteration was exceeded
        if score_best >= thresh_des:
            break

        # Determine the new batch size based on iteration and exp func
        batch_size_current = max(expFunc(window_size, batch_size, i, 0.01), 2.01 * window_size)
        
        # Determine datetime epochs for new batch, allowing for overlap
        start_epoch = start_epoch - dt.timedelta(days = batch_size_current)
        end_epoch = start_epoch + dt.timedelta(days = window_size)

    # Print the saved best bin
    print("-------------BEST BIN----------------")
    if bin_best is not None:
        print(bin_best["epochNormalized"], score_best)
        print(f"Best Bin Size {bin_best["epochNormalized"].max() - bin_best["epochNormalized"].min()}")

    return bin_best, score_best, orbElems_best




# %%
def windowMain(codes, UDL_token):

    # Initialize list fo tuples
    bins = []

    for code in codes:

        print("Code entered")

        # Convert the code strings to int
        window_size = int(code.TimeWindow)
        window_size = 0.2

        # Define final epoch to start
        end_epoch = dt.datetime.now()

        # Define the slide resolution
        slide_res = window_size/10

        # Define the initial batch size
        initial_batch_size = 5*window_size

        # Define initial starting time based on the initial batch size
        start_epoch = end_epoch - dt.timedelta(days = initial_batch_size)
       
        # Call the windowCheck function to determine the best bin for the given code
        bin_best, score, orbElems = windowCheck(window_size, initial_batch_size, slide_res, code, start_epoch, end_epoch, UDL_token)
    
        # Convert score to threshold
        thresholds = ['T5', 'T4', 'T3', 'T2', 'T1']
        if score == -1: score = 0
        threshold = thresholds[score]

        # Append the list with current codes best bin
        bins.append((code, threshold, bin_best, orbElems))

    # Return the list of tuples
    return bins
