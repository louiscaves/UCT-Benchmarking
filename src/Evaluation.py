#                                       #
# UCTP Benchmarker Skeleton: Evaluation #
#                                       #

# to be run after running UCTP

# === Import Required Libraries ===
import pandas as pd
import os
import numpy as np
import json
import ast

# === Import Local Dependencies ==
from libraries.propagator import monteCarloPropagator
from libraries.apiIntegration import generateCov
from libraries.orbitAssociation import orbitAssociation
from libraries.residualMetrics import residualMetrics
#from libraries.binaryMetrics import binaryMetrics
from libraries.fitMetrics import fitMetrics
from libraries.evaluationReport import evaluationReport

# === Main Execution Block ===

# Fix potential current working dir issues
os.chdir(os.path.dirname(os.path.abspath(__file__)))

# Load reference df
ref_obs = pd.read_csv('./data/ref_obs.csv', dtype={'trackId': str, 'origin': str})
ref_obs['obTime'] = pd.to_datetime(ref_obs['obTime'])
ref_orbits = pd.read_csv('./data/ref_orbits.csv')
ref_orbits['epoch'] = pd.to_datetime(ref_orbits['epoch'])
ref_orbits['cov_matrix'] = ref_orbits['cov_matrix'].apply(lambda s: np.array(json.loads(s)))

# Load candidate state vector df
uctp_output = pd.read_json('./data/uctp_output.json')
uctp_output['epoch'] = pd.to_datetime(uctp_output['epoch'])
#uctp_output['sourcedData'] = uctp_output['sourcedData'].apply(lambda x: np.array(ast.literal_eval(x)))

# Get covariance matrix added
uctp_output = generateCov(uctp_output)

# Perform orbit association
associated_orbits, association_results, nonassociated_orbits = orbitAssociation(ref_orbits, uctp_output, monteCarloPropagator)

# Obtain binary metrics
# binary_results = binaryMetrics(ref_obs,associated_orbits)

# Obtain orbit residual metrics
residual_results = residualMetrics(ref_orbits, associated_orbits, monteCarloPropagator)

# Obtain fit metrics
fit_cand_results = fitMetrics(ref_obs, uctp_output, monteCarloPropagator, False)
fit_ref_results = fitMetrics(ref_obs, associated_orbits, monteCarloPropagator, True)

# Output metrics
# eval = evaluationReport(association_results, binary_results, residual_results, fit_ref_results, fit_cand_results)

