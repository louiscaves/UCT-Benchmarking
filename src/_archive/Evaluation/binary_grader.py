# imports
import numpy as np
import pandas as pd
import requests
import base64
import matplotlib.pyplot as plt
import urllib3
from sklearn import metrics
import json
import random
from collections import Counter

from sklearn.metrics import (
    accuracy_score,
    cohen_kappa_score,
    matthews_corrcoef,
    balanced_accuracy_score
)

urllib3.disable_warnings()

def binaryGrader(input_filename, truth_filename, ):
    #read output from dummy file and truthobs
    with open('dummy_output.json', 'r') as file:
        data = json.load(file)
    df = pd.DataFrame(data)
    truth=pd.read_csv('truth_obs.csv')


    truthPruned = truth[['id', 'satNo']]

    def map_obs_to_sats(obs_ids):
        sats = [truthPruned.loc[truthPruned['id'] == obs_id, 'satNo'].values[0] for obs_id in obs_ids if obs_id in truthPruned['id'].values]
        return sats

    def most_common(sats):
        return Counter(sats).most_common(1)[0][0] if sats else None

    # Step 3: Apply the function to your df_groups
    df['satNo'] = df['sourcedData'].apply(map_obs_to_sats)
    df['most_common_satellite'] = df['satNo'].apply(most_common)


    obs_to_sat = []  # Start with an empty list

    for _, row in df.iterrows():
        obs_ids = row['sourcedData']       # this is the list from the cell
        sat_no = row['most_common_satellite']      # the other value in the same row
        for obs_id in obs_ids:
            obs_to_sat.append({'id': obs_id, 'satNo': sat_no})


    ObsSatDf= pd.DataFrame(obs_to_sat)



    # Correct merge
    df_merged = pd.merge(truthPruned, ObsSatDf, on='id', how='left')

    # # Compare the satellite numbers
    df_merged['match'] = df_merged['satNo_x'] == df_merged['satNo_y']

    TotalObs = len(truth)
    totalCorrelated = len(obs_to_sat)
    TruePositives = df_merged['match'].sum()
    FalsePositives = totalCorrelated - TruePositives
    TrueNegatives = 0 # this definitely won't cause problems later on [LMK]
    FalseNegatives = TotalObs - totalCorrelated
        

    binaries = pd.DataFrame([{'tp': TruePositives, 'fp': FalsePositives, 'tn': TrueNegatives, 'fn': FalseNegatives}])
    binaries.to_csv('binaries.csv', index=False)

    y_true = df_merged['match'].astype(int)
    y_pred = df_merged['satNo_y'].notnull().astype(int)

    accuracy = accuracy_score(y_true, y_pred)
    cohen = cohen_kappa_score(y_true, y_pred)
    mcc = matthews_corrcoef(y_true, y_pred)
    balanced_acc = balanced_accuracy_score(y_true, y_pred)

    metrics_dict = {
        'TotalObs': [TotalObs],
        'TotalCorrelated': [totalCorrelated],
        'TruePositives': [int(TruePositives)],
        'FalsePositives': [int(binaries['fp'][0])],
        'TrueNegatives': [TrueNegatives],
        'FalseNegatives': [int(binaries['fn'][0])],
        'Accuracy': [accuracy],
        'BalancedAccuracy': [balanced_acc],
        'CohenKappa': [cohen],
        'MatthewsCorrCoef': [mcc]
    }

    metrics_df = pd.DataFrame(metrics_dict)
    metrics_df.to_csv('binary_metrics.csv', index=False)