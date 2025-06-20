# Integration of Propagation, Association, and state vector statistics
import pandas as pd
import statistical_analysis as s
import os 
import time
import numpy as np

from orbit_association import orbit_association
from PropagationFunction import MonteCarloPropagation

start = time.time()

# Get the directory this script is in
script_dir = os.path.dirname(os.path.abspath(__file__))

# Build a full path to the CSV file
ref_path = os.path.join(script_dir, 'truth_state_vectors.csv')
cand_path = os.path.join(script_dir, 'candidate_state_vectors.csv')

# Read it
referenceData = pd.read_csv(ref_path)
candidateData=pd.read_csv(cand_path)

# Generate full 6x6 covariance matrix
referenceData=s.generate_cov(referenceData)
candidateData=s.generate_cov(candidateData)

# Associate Candidate Orbits with Reference Orbits
associated_states, results, bogus_states = orbit_association(referenceData,candidateData,MonteCarloPropagation)
associated_states.to_csv('associatedStates.csv',index=False)
# Propagate Reference with covariance to epoch of assiciated Candidate
propagatedReference =  s.PropagateToCandidate(referenceData,candidateData,MonteCarloPropagation)

# Compute state vector stats
stateVectorStats = s.state_vector_analysis(propagatedReference,candidateData)

# Save states to .csv
stateVectorStats.to_csv('stateVectorStats.csv',index=False)

end = time.time()
print(end-start)
