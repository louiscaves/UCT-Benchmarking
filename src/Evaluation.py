#                                       #
# UCTP Benchmarker Skeleton: Evaluation #
#                                       #

# to be run after running UCTP

# === Import Required Libraries ===
import pandas as pd
import os

# === Import Local Dependencies ==

#from libraries import residual_analysis
#import binary_grader

from libraries.propagator import monteCarloPropagator
from libraries.apiIntegration import generateCov
from libraries.orbitAssociation import orbitAssociation

# === Main Execution Block ===

# Change the working directory in case it was messed up
os.chdir(os.path.dirname(os.path.abspath(__file__)))

# Load reference df
ref_obs = pd.read_csv('./data/ref_obs.csv', dtype={'trackId': str, 'origin': str})
ref_obs['obTime'] = pd.to_datetime(ref_obs['obTime'])
ref_orbits = pd.read_csv('./data/ref_orbits.csv')
ref_orbits['epoch'] = pd.to_datetime(ref_orbits['epoch'])
ref_orbits = generateCov(ref_orbits)

# Load candidate state vector df
uctp_output = pd.read_json('./data/uctp_output.json')
uctp_output['epoch'] = pd.to_datetime(uctp_output['epoch'])

# Get covariance matrix added
uctp_output = generateCov(uctp_output)

# Perform orbit association
associated_orbits, association_results, nonassociated_orbits = orbitAssociation(ref_orbits, uctp_output, monteCarloPropagator)

# Obtain binary metrics


# Obtain orbit residual metrics


# Obtain fit metrics


# Output metrics

