# -*- coding: utf-8 -*-
"""
Created on Mon Jun 23 13:12:25 2025

@author: Gabriel Lundin
"""

import numpy as np
import json
import pandas as pd
from datetime import datetime, timedelta

def evaluationReport(association_results, binary_results, regression_results, fit_ref_results, fit_cand_results):
    '''
    Generates and saves the PDF/JSON results files containing performance metrics.
    
    Args:
        association_results (Dict): Dict of association metrics.
        binary_results (Pandas DataFrame): Dataframe of binary metrics.
        regression_results (Pandas DataFrame): Dataframe of residual metrics.
        fit_ref_results (Pandas DataFrame): Dataframe of fit metrics WRT reference orbits.
        fit_cand_results (Pandas DataFrame): Dataframe of fit metrics WRT candidate orbits.
        
    Outputs:
        eval (Dict): The combined raw evaluation dict saved in raw_results.json.
    '''
    
    # Convert DataFrame cell arrays to nested lists
    def _convert_arrays(df):
        return df.applymap(lambda x: x.tolist() if isinstance(x, np.ndarray) else x)
    
    association_results.pop('Time Elapsed', None)
    
    fit_ref_results['epoch'] = fit_ref_results['epoch'].apply(
        lambda arr: [ts.isoformat() if hasattr(ts, "isoformat") else str(ts) for ts in arr]
    )
    
    fit_cand_results['epoch'] = fit_cand_results['epoch'].apply(
        lambda arr: [ts.isoformat() if hasattr(ts, "isoformat") else str(ts) for ts in arr]
    )
    
    combined_dict = {
        'association_results': association_results,
        'binary_results': _convert_arrays(binary_results).to_dict(orient='records'),
        'regression_results': _convert_arrays(regression_results).to_dict(orient='records'),
        'fit_ref_results': _convert_arrays(fit_ref_results).to_dict(orient='records'),
        'fit_cand_results': _convert_arrays(fit_cand_results).to_dict(orient='records'),
    }
    
    # Save to JSON
    with open('./data/raw_results.json', 'w') as f:
        json.dump(combined_dict, f, indent=2)
        
    return combined_dict