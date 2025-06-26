# -*- coding: utf-8 -*-
"""
Created on Thu Jun 26 14:30:16 2025

@author: Gabriel Lundin
"""

import numpy as np, ast, pandas as pd

def generateCov(vectors):
    '''
    Generates 6x6 covariance matrices for a dataframe of vectors. This modifies in place!
    
    Args:
        vectors (Pandas DataFrame): DataFrame of state vectors from UDL.
    
    Returns:
        Pandas DataFrame: The inputted DataFrame with an additional "cov_matrix" column.      
    '''
    
    def _safe_parse_array(x):
        if isinstance(x, (np.ndarray, list)):
            return x
        elif isinstance(x, str):
            return ast.literal_eval(x)
        return np.nan
    
    # Since UDL has 2 different methods of using covs, filter correctly
    try:
        eqCov = vectors['eqCov'].apply(_safe_parse_array)
        eqCov.name = 'cov'
    except KeyError:
        eqCov = pd.Series([None] * len(vectors), index=vectors.index, name='cov')
    
    try:
        cov = vectors['cov'].apply(_safe_parse_array)
    except KeyError:
        cov = pd.Series([None] * len(vectors), index=vectors.index)
    vectors['cov_matrix'] = cov.fillna(eqCov)
        
    
    def _columnwise_upper_to_symmetric(upper_vals):
        mat = np.zeros((6, 6))
        
        idx = 0
        for col in range(6):
            for row in range(col + 1):  # up to and including diagonal
                val = upper_vals[idx]
                mat[row, col] = val
                if row != col:
                    mat[col, row] = val
                idx += 1
        
        return mat
    
    vectors['cov_matrix'] = vectors['cov_matrix'].apply(_columnwise_upper_to_symmetric)
    
    return vectors