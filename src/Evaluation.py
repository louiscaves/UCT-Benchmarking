#                                       #
# UCTP Benchmarker Skeleton: Evaluation #
#                                       #

# to be run after running UCTP

# === Import Required Libraries ===
import pandas as pd

# === Import Local Dependencies ==

#from libraries import residual_analysis
#import binary_grader

from libraries.propagator import MonteCarloPropagation as mc_prop
from libraries.orbit_association import orbit_association as orb_assoc
from libraries.orbit_metrics import generate_cov

# === Main Execution Block ===

# Load reference df
ref_obs = pd.read_csv('./data/truth_obs.csv')
ref_obs['obTime'] = pd.to_datetime(ref_obs['obTime'])
ref_sv = pd.read_csv('./data/truth_state_vectors.csv')
ref_sv['epoch'] = pd.to_datetime(ref_sv['epoch'])
ref_sv = generate_cov(ref_sv)

# Load candidate state vector df
cand_sv = pd.read_json('./data/dummy_output.json')
cand_sv['epoch'] = pd.to_datetime(cand_sv['epoch'])

# Get covariance matrix added
cand_sv = generate_cov(cand_sv)

# Perform orbit association
associated_sv, associated_results, bogus_sv = orb_assoc(ref_sv, cand_sv, mc_prop)

# Obtain binary metrics


# Obtain orbit residual metrics


# Obtain fit metrics


# Output metrics

