# -*- coding: utf-8 -*-
"""
Created on Wed Jun 11 13:40:12 2025

@author: Gabriel Lundin
"""

import pandas as pd, numpy as np
from scipy.stats import chi2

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
    





