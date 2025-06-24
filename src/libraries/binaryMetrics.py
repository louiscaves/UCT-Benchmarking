# imports
import pandas as pd
import urllib3
import json
from collections import Counter

from sklearn.metrics import (
    accuracy_score,
    cohen_kappa_score,
    matthews_corrcoef,
    balanced_accuracy_score
)
import ast
urllib3.disable_warnings()

def binaryGrader(input_candidates, ref_candidates):
    candidates = input_candidates
    ref=ref_candidates

# prunes all collumns except id and satNo
    refPruned = ref[['id', 'satNo']]

    
    # Convert stringified lists into actual lists
    candidates['sourcedData'] = candidates['sourcedData'].apply(ast.literal_eval)

    # # function from old version, if it breaks uncomment this
    # def map_obs_to_sats(obs_ids):
    #     id_to_sat = refPruned.set_index('id')['satNo'].to_dict()
    #     return [id_to_sat[obs_id] for obs_id in obs_ids if obs_id in id_to_sat]

    # # Apply the function
    # candidates['trueSatNo'] = candidates['sourcedData'].apply(map_obs_to_sats)

    obs_to_sat = []  # Start with an empty list

    for _, row in candidates.iterrows():
        # create collumns
        obs_ids = row['sourcedData']
        assoc_sat_no = row['satNo']
        #extract ob id lists from associated orbits and apped to list, add candidate sat no to next collumn
        for obs_id in obs_ids:
            obs_to_sat.append({'id': obs_id.strip(), 'satNo': assoc_sat_no})

    # Create the DataFrame once, after the loop
    ObsSatcandidates= pd.DataFrame(obs_to_sat)



    ##merge
    candidates_merged = pd.merge(refPruned, ObsSatcandidates, on='id', how='left')
    # # Compare the satellite numbers
    candidates_merged['match'] = candidates_merged['satNo_x'] == candidates_merged['satNo_y']
    merge_pruned = candidates_merged.dropna(axis=0)

#churn out metrics
    TotalObs = len(ref)
    totalCorrelated = len(obs_to_sat)
    TruePositives = merge_pruned['match'].sum()
    FalsePositives = totalCorrelated - TruePositives
    TrueNegatives = 0 # this definitely won't cause problems later on [LMK]
    FalseNegatives = TotalObs - totalCorrelated
        
        # make key and candidate lists, needed for the following scores, later do this for each category or satellite
    y_true = candidates_merged['match'].astype(int)
    y_pred = candidates_merged['satNo_y'].notnull().astype(int)

    accuracy = accuracy_score(y_true, y_pred)
    cohen = cohen_kappa_score(y_true, y_pred)
    mcc = matthews_corrcoef(y_true, y_pred)
    balanced_acc = balanced_accuracy_score(y_true, y_pred)

# reporting
    metrics_dict = {
        'TotalObs': [TotalObs],
        'TotalCorrelated': [totalCorrelated],
        'TruePositives': [int(TruePositives)],
        'FalsePositives': [int(FalsePositives)],
        'TrueNegatives': [TrueNegatives],
        'FalseNegatives': [int(FalseNegatives)],
        'Accuracy': [accuracy],
        'BalancedAccuracy': [balanced_acc],
        'CohenKappa': [cohen],
        'MatthewsCorrCoef': [mcc]
    }

    binary_results = pd.DataFrame(metrics_dict)
    return binary_results



candidates = pd.read_csv('associated_orbits.csv')
ref=pd.read_csv('ref_obs.csv')

binary_results = binaryGrader(candidates, ref)
print(binary_results)