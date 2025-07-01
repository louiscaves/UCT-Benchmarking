# -*- coding: utf-8 -*-
"""
Created on Wed Jun 11 13:40:12 2025

@author: Gabriel Lundin
"""

import pandas as pd, numpy as np, ast
from scipy.stats import chi2

def generate_cov(vectors):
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

def PropagateToCandidate(referenceData,associatedCandidateData,propagationFunction):
    # Propagate Reference with covariance to epoch of assiciated Candidate
    # Inputs:
    #           referenceData: pandas dataframe with state vector/covariance at epoch, and satellite parameters
    #           candidateData: pandas dataframe with epoch of state vector
    # Outputs:
    #           propagatedReference: pandas dataframe with 2 columns, stateVector and cov_matrix



    #Extract relevant epochs
    candidateEpochs = pd.to_datetime(associatedCandidateData['epoch'].values)
    referenceEpochs = pd.to_datetime(referenceData['epoch'].values)

    # Extract reference state vector and covariance
    state_cols = ['xpos', 'ypos', 'zpos', 'xvel', 'yvel', 'zvel']
    referenceStates = referenceData[state_cols].values
    referenceCovariance = referenceData['cov_matrix'].values

    # Extract Phyical Parameters
    mass  = referenceData['mass'].values
    area  = referenceData['crossSection'].values
    drag  = referenceData['dragCoeff'].values
    solar = referenceData['solarRadPressCoeff'].values

    # Loop through each reference and propagate to candidate, values in array should be in order
    propagatedStates = []
    propagatedCovariance = []
    for j in range(len(referenceData)):
        satPars = [mass[j], area[j], drag[j], solar[j]]
        tempState, tempCov = propagationFunction(referenceStates[j],referenceCovariance[j],referenceEpochs[j],candidateEpochs[j],10,satPars)
        propagatedStates.append(tempState)
        propagatedCovariance.append(tempCov)
    propagatedReference = pd.DataFrame({
        'xpos': [float(vec[0]) for vec in propagatedStates],
        'ypos': [float(vec[1]) for vec in propagatedStates],
        'zpos': [float(vec[2]) for vec in propagatedStates],
        'xvel': [float(vec[3]) for vec in propagatedStates],
        'yvel': [float(vec[4]) for vec in propagatedStates],
        'zvel': [float(vec[5]) for vec in propagatedStates],
        'cov_matrix': propagatedCovariance
    })
    return propagatedReference

def compute_MD(truth, estimation):
    """
    Computes the Mahalanobis Distance for a set of state vectors.
    
    Args:
        truth (Pandas DataFrame): A dataframe of truth state vectors.
        estimation (Pandas DataFrame): A dataframe of estimated state vectors.
        Dataframes are assumed to be correlated and sorted in order, and have identical epochs for each pair.
        
    Returns:
        Numpy Array: List of **squared** Mahalanobis Distances keyed by index.
        
    Raises:
        ValueError: If truth and estimation have varying sizes.
        
    """
    
    if not (truth.shape[0] == estimation.shape[0]):
        raise ValueError("Inputs must have same number of vectors.")
    point_size = truth.shape[0]
        
    # Compute MD
    state_cols = ['xpos', 'ypos', 'zpos', 'xvel', 'yvel', 'zvel']
    x_true = truth[state_cols].values
    x_est = estimation[state_cols].values
    
    MD = np.zeros(point_size)
    for i in range(point_size):
        delta = x_est[i] - x_true[i]
        cov = truth['cov_matrix'].iloc[i] + estimation['cov_matrix'].iloc[i]
    
        try:
            cov_inv = np.linalg.pinv(cov)
            if not _is_psd(cov_inv):
                cov_inv = _safe_inverse_psd(cov)
            d2 = delta.T @ cov_inv @ delta
        except np.linalg.LinAlgError:
            d2 = np.nan
        
        MD[i] = d2
    
    return MD

def compute_NEES(truth, estimation):
    """
    Computes the Normalized Estimation Error Squared for a set of state vectors.
    
    Args:
        truth (Pandas DataFrame): A dataframe of truth state vectors.
        estimation (Pandas DataFrame): A dataframe of estimated state vectors.
        Dataframes are assumed to be correlated and sorted in order, and have identical epochs for each pair.
        
    Returns:
        Numpy Array: List of Normalized Estimation Error Squared keyed by index.
        
    Raises:
        ValueError: If truth and estimation have varying sizes.
        
    """
    
    if not (truth.shape[0] == estimation.shape[0]):
        raise ValueError("Inputs must have same number of vectors.")
    point_size = truth.shape[0]
        
    # Compute NEES
    state_cols = ['xpos', 'ypos', 'zpos', 'xvel', 'yvel', 'zvel']
    x_true = truth[state_cols].values
    x_est = estimation[state_cols].values
    
    NEES = np.zeros(point_size)
    for i in range(point_size):
        delta = x_est[i] - x_true[i]
        cov = estimation['cov_matrix'].iloc[i]
    
        try:
            cov_inv = np.linalg.pinv(cov)
            if not _is_psd(cov_inv):
                cov_inv = _safe_inverse_psd(cov)
            d2 = delta.T @ cov_inv @ delta
        except np.linalg.LinAlgError:
            d2 = np.nan
        
        NEES[i] = d2
    
    return NEES

def _safe_inverse_psd(cov, tol=1e-10):
    # Pseudo-inverse
    cov_inv = np.linalg.pinv(cov)
    
    # Enforce symmetry
    cov_inv = (cov_inv + cov_inv.T) / 2

    # Clip small negative eigenvalues to 0 (or tol)
    eigvals, eigvecs = np.linalg.eigh(cov_inv)
    eigvals_clipped = np.clip(eigvals, tol, None)  # ensure all ≥ tol
    cov_inv_psd = eigvecs @ np.diag(eigvals_clipped) @ eigvecs.T
    return cov_inv_psd

def _is_psd(matrix):
    eigvals = np.linalg.eigvalsh(matrix)  # faster for symmetric matrices
    return np.all(eigvals >= -1e-10)
    
def state_vector_analysis(truth, estimation):
    """
    Computes various useful statistical scores for state vector estimates.
    
    Args:
        truth (Pandas DataFrame): A dataframe of truth state vectors.
        estimation (Pandas DataFrame): A dataframe of estimated state vectors.
        Dataframes are assumed to be correlated and sorted in order, and have identical epochs for each pair.
        
    Returns:
        stats (Pandas DataFrame): Various statistical results for each vector.
        
    Raises:
        ValueError: If truth and estimation have varying sizes.
        
    """
    
    if not (truth.shape[0] == estimation.shape[0]):
        raise ValueError("Inputs must have same number of vectors.")
    point_size = truth.shape[0]
    
    stats = pd.DataFrame()

    MD = compute_MD(truth,estimation)
    stats['Mahalanobis Distance'] = MD
    stats['MD P-Score'] = 1 - chi2.cdf(MD, df=6)
    
    state_cols = ['xpos', 'ypos', 'zpos', 'xvel', 'yvel', 'zvel']
    pos_cols = ['xpos', 'ypos', 'zpos']
    vel_cols = ['xvel', 'yvel', 'zvel']
    
    delta = estimation[state_cols].values - truth[state_cols].values
    #stats[['XPos RMSE','YPos RMSE','ZPos RMSE','XVel RMSE','YVel RMSE','ZVel RMSE']] = np.sqrt(np.mean(delta**2, axis=0))
    stats['Total Error Norm'] = np.linalg.norm(delta, axis=1)
    delta = estimation[pos_cols].values - truth[pos_cols].values
    stats['Position Error Norm'] = np.linalg.norm(delta, axis=1)
    delta = estimation[vel_cols].values - truth[vel_cols].values
    stats['Velocity Error Norm'] = np.linalg.norm(delta, axis=1)
    
    
    stats[['XPos Bias','YPos Bias','ZPos Bias','XVel Bias','YVel Bias','ZVel Bias']] = 1/point_size*(estimation[state_cols] - truth[state_cols])
    
    stats['Total Bias'] = np.sum(1/point_size*(estimation[state_cols] - truth[state_cols]), axis=1)
    
    NEES = compute_NEES(truth, estimation)
    stats['NEES'] = NEES
    stats['NEES P-Score'] = 1 - chi2.cdf(NEES, df=6)
   
    return stats
    
def residual_analysis(obs, est_states, propagator):
    """
    Computes statistical scores for how well state vector estimates fit the given data.
    TODO: Accept non-EO obs
    
    Args:
        obs (Pandas DataFrame): A dataframe of optical observations. 
        est_states (Pandas DataFrame): A dataframe of estimated state vectors.
        Observations and states are correlated by 'satNo' column.
        propagator (function): An orbit propagator to propagate state vectors.
            Inputs: 6D state, 6x6 cov matrix, initial time, propagation length
            Outputs: 6D state, 6x6 cov matrix
        
    Returns:
        stats (Pandas DataFrame): Statistical results for each vector.
    """
    
    stats = est_states['satNo']
    stats = stats.reset_index()
    stats = stats.drop('index',axis=1)
    
    stats['RMS'] = None
    stats['Residuals'] = None

    # Drop NaN satNos and get unique list
    for sat_no in obs['satNo'].dropna().unique():
        sat_obs = obs[obs['satNo'] == sat_no]
        est = est_states[est_states['satNo'] == sat_no]

        if est.empty or len(est) > 1:
            continue  # Skip if no match or multiple matches

        state_cols = ['xpos', 'ypos', 'zpos', 'xvel', 'yvel', 'zvel']
        pos_cols = ['xpos', 'ypos', 'zpos']
        vel_cols = ['xvel', 'yvel', 'zvel']
        est_state = est[state_cols]
        est_cov = est['cov_matrix']
        epoch = est['epoch'].iloc[0]

        rms_obs = {}
        resid_obs = {}
        
        for _, ob in sat_obs.iterrows():
            ra_obs = ob['ra']
            dec_obs = ob['declination']
            
            ob_time = obs['obTime'].iloc[0]
            dt = (ob_time - epoch).total_seconds()

            # Propagate estimated state
            state, cov = propagator(est_state, est_cov, epoch, dt)
            x = state['xpos'].item()
            y = state['ypos'].item()
            z = state['zpos'].item()
            r = np.linalg.norm(np.array([x,y,z]))
            
            ra_state = np.degrees(np.arctan2(y, x))
            dec_state = np.degrees(np.arcsin(z/r))

            # Statistics
            cos_theta = (
                np.sin(dec_obs) * np.sin(dec_state) +
                np.cos(dec_obs) * np.cos(dec_state) * np.cos(ra_obs - ra_state)
                )
            cos_theta = np.clip(cos_theta, -1.0, 1.0)
            resid = np.degrees(np.arccos(cos_theta))
            rms = np.sqrt(np.mean(np.square(resid)))
            
            rms_obs[ob['id']] = rms
            resid_obs[ob['id']] = resid

        # Record data
        stats.loc[stats['satNo'] == sat_no, 'RMS'] = [rms_obs]
        stats.loc[stats['satNo'] == sat_no, 'Residuals'] = [resid_obs]
    
    return stats


    
    
    
    
    
    
    
    
    