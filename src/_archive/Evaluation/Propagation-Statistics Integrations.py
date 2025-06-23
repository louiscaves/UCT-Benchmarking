# Propagation - statistical Analysis Integration

import pandas as pd
import statistical_analysis as s
import os
import time
import numpy as np

from PropagationFunction import MonteCarloPropagation

# Get the directory this script is in
script_dir = os.path.dirname(os.path.abspath(__file__))

# Build a full path to the CSV file
ref_path = os.path.join(script_dir, 'truth_state_vectors.csv')
cand_path = os.path.join(script_dir, 'associatedStates.csv')

referenceData = pd.read_csv(ref_path)
referenceData = s.generate_cov(referenceData)

candidateData = pd.read_csv(cand_path)
candidateData = s.generate_cov(candidateData)

# Propagate Reference with covariance to epoch of assiciated Candidate
propagatedReference =  s.PropagateToCandidate(referenceData,candidateData,MonteCarloPropagation)

# Compute Mahalanobis Distance
#mahaloanobisDistance = s.compute_MD(propagatedReference,candidateData)

# Compute NEES
#NEES = s.compute_NEES(propagatedReference,candidateData)

# Compute other state vector stats
stateVectorStats = s.state_vector_analysis(propagatedReference,candidateData)

stateVectorStats.to_csv('stateVectorStats.csv',index=False)
