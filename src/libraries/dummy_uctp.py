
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
from datetime import datetime

urllib3.disable_warnings()


def dummy(truth_data_filename, blind_data_filename): 
    #parse dataset and truthobs csv
    truth_obs = pd.read_csv(truth_data_filename)
    #blindObs = pd.read_csv(blind_data_filename) # don't need this unless we improve the dummy
    # print(inputData.head())
    # print(blindObs.head())

    satList = truth_obs.satNo.unique()
    obsSatDF = truth_obs[truth_obs['satNo'].isin(satList)]

    index_key = {value: idx for idx, value in enumerate(satList)}

    fake_obs_corrs = pd.DataFrame({'id': obsSatDF['id'].values})

    # Generate random probabilities
    random_vals = np.random.random(len(fake_obs_corrs)) # generates list of random of len fake_obs_corrs

    # conditions
    conditions = [
        (random_vals >= 0) & (random_vals < 0.6),      # 0.0 to 0.6
        (random_vals >= 0.6) & (random_vals < 0.7),    # 0.6 to 0.7
        (random_vals >= 0.7) & (random_vals <= 1.0),   # 0.7 to 1.0
    ]

    # Define corresponding choices
    choices = [
        obsSatDF['satNo'].values,                                    # True Positive
        np.zeros(len(fake_obs_corrs)).astype(int),                   # False Negative
        np.random.choice(satList)                                # False Positive (another sat)
    ]

    fake_obs_corrs['pred'] = np.select(conditions, choices)

    fake_obs_corrs['real'] = obsSatDF['satNo'].values

    



    prunedCorrs = fake_obs_corrs[fake_obs_corrs['pred'] != 0]  # Remove False Negatives

    grouped_obs = prunedCorrs.groupby('pred')['id'].apply(list)

    # write to dummy_output.json
    with open("./data/dummy_output.json","w") as json_out:
        to_json = []
        for i in range(len(grouped_obs)):
            to_json.append({
                "idStateVector": i,
                "sourcedData": grouped_obs.iloc[i],
                "sourcedDataTypes:": ["EO"] * len(grouped_obs.iloc[i]),
                "classificationMarking": "?? U//PR-LSAS-SV",
                "epoch": datetime.now().isoformat(),
                "uct": True,
                "xpos": random.uniform(-100,100),
                "ypos": random.uniform(-100,100),
                "zpos": random.uniform(-100,100),
                "xvel": random.uniform(-10,10),
                "yvel": random.uniform(-10,10),
                "zvel": random.uniform(-10,10),
                "referenceFrame": "J2000",
                "covReferenceFrame": "J2000",
                "cov": [
                    random.uniform(-300,300),
                    random.uniform(-300,300),
                    random.uniform(-300,300),
                    random.uniform(-300,300),
                    random.uniform(-10,10),
                    random.uniform(-10,10),
                    random.uniform(-10,10),
                    random.uniform(-10,10),
                    random.uniform(-10,10),
                    random.uniform(-10,10),
                    random.uniform(-10,10),
                    random.uniform(-10,10),
                    random.uniform(-10,10),
                    random.uniform(-10,10),
                    random.uniform(-10,10),
                    random.uniform(-10,10),
                    random.uniform(-10,10),
                    random.uniform(-10,10),
                    random.uniform(-10,10),
                    random.uniform(-10,10),
                    random.uniform(-10,10),
                ],
                "lunarSolar": True,
                "solarRadPress": True,
                "solidEarthTides": True,
                "inTrackThrust": False,
                "rms": random.uniform(0,10),
                "source": "FAKE",
                "dataMode": "TRASH",
                "algorithm": "NA"
            })
        json.dump(to_json, json_out, indent=4)
        