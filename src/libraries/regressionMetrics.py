# -*- coding: utf-8 -*-
"""
Created on Wed Jun 11 13:40:12 2025

@author: Gabriel Lundin
"""

import pandas as pd, numpy as np
from scipy.stats import chi2

def _propRef(ref_orbits,cand_orbits,propagator):
    '''
    Internal function to propagate reference orbits to candidate ones.
    Returns the propagated references.
    '''

    #Extract relevant epochs
    candidateEpochs = pd.to_datetime(cand_orbits['epoch'].values)
    referenceEpochs = pd.to_datetime(ref_orbits['epoch'].values)

    # Extract reference state vector and covariance
    state_cols = ['xpos', 'ypos', 'zpos', 'xvel', 'yvel', 'zvel']
    referenceStates = ref_orbits[state_cols].values
    referenceCovariance = ref_orbits['cov_matrix'].values

    # Extract Phyical Parameters
    mass  = ref_orbits['mass'].values
    area  = ref_orbits['crossSection'].values
    drag  = ref_orbits['dragCoeff'].values
    solar = ref_orbits['solarRadPressCoeff'].values

    # Loop through each reference and propagate to candidate, values in array should be in order
    propagatedStates = []
    propagatedCovariance = []
    for j in range(len(ref_orbits)):
        satPars = [mass[j], area[j], drag[j], solar[j]]
        tempState, tempCov = propagator(referenceStates[j],referenceCovariance[j],referenceEpochs[j],candidateEpochs[j],10,satPars)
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

def _compute_MD(truth, estimation):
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

def _compute_NEES(truth, estimation):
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
    
def regressionMetrics(ref, candidate, propagator):
    """
    Computes various useful statistical scores for state vector residuals.
    
    Args:
        ref (Pandas DataFrame): A dataframe of reference state vectors.
        candidate (Pandas DataFrame): A dataframe of candidate state vectors.
        Dataframes are assumed to be correlated by satellite number and equal length.
        propagator (function): An orbit propagator to propagate state vectors.
            Inputs: 6D state, 6x6 cov matrix, initial time, final time, satellite parameters (list of [mass,area,dragCoeff,solarRadPresCoeff])
            Outputs: 6D state, 6x6 cov matrix
        
    Returns:
        stats (Pandas DataFrame): Various statistical results for each vector.
        
    Raises:
        ValueError: If ref and candidate have varying sizes.
        
    """
    # Ensure the reference and candidate datasets have the same number of state vectors
    if ref.shape[0] < candidate.shape[0]:
        raise ValueError("Inputs must have same number of vectors.")
    elif ref.shape[0] > candidate.shape[0]:
        ref = ref[ref['satNo'].isin(candidate['satNo'])]
    
    # Number of state vectors
    point_size = ref.shape[0]
    
    # Propagate the reference states to the candidate epochs using the specified propagator
    prop_ref = _propRef(ref, candidate, propagator)
    
    # Initialize a DataFrame to store evaluation statistics
    stats = pd.DataFrame()
    
    # --- Mahalanobis Distance (MD) & p-score ---
    
    # Compute Mahalanobis Distance between propagated reference and candidate states
    MD = _compute_MD(prop_ref, candidate)
    
    # Add MD and its chi-squared p-score (for 6 DOF: 3 position + 3 velocity)
    stats['Mahalanobis Distance'] = MD
    stats['MD P-Score'] = 1 - chi2.cdf(MD, df=6)
    
    # --- Error Norms ---
    
    # Define state columns of the state vector
    state_cols = ['xpos', 'ypos', 'zpos', 'xvel', 'yvel', 'zvel']
    pos_cols = ['xpos', 'ypos', 'zpos']
    vel_cols = ['xvel', 'yvel', 'zvel']
    
    # Compute total Euclidean error norm over all state components
    delta = candidate[state_cols].values - prop_ref[state_cols].values
    stats['Total Error Norm'] = np.linalg.norm(delta, axis=1)
    
    # Compute position-only Euclidean error norm
    delta = candidate[pos_cols].values - prop_ref[pos_cols].values
    stats['Position Error Norm'] = np.linalg.norm(delta, axis=1)
    
    # Compute velocity-only Euclidean error norm
    delta = candidate[vel_cols].values - prop_ref[vel_cols].values
    stats['Velocity Error Norm'] = np.linalg.norm(delta, axis=1)
    
    # --- Bias Metrics ---
    
    # Compute component-wise bias (mean error) for each state dimension
    stats[['XPos Bias','YPos Bias','ZPos Bias','XVel Bias','YVel Bias','ZVel Bias']] = \
        1/point_size * (candidate[state_cols] - prop_ref[state_cols])
    
    # Compute total bias (summed across all dimensions) per vector
    stats['Total Bias'] = np.sum(
        1/point_size * (candidate[state_cols] - prop_ref[state_cols]), axis=1
    )
    
    # --- NEES & p-score ---
    
    # Compute NEES (Normalized Estimation Error Squared)
    NEES = _compute_NEES(ref, candidate)
    
    # Add NEES and its chi-squared p-score
    stats['NEES'] = NEES
    stats['NEES P-Score'] = 1 - chi2.cdf(NEES, df=6)
    
    # Return the DataFrame with all evaluation metrics
    return stats

    





