# Propagation-Association Integration
# Integrate Propagator Function and Orbit Association Function

import pandas as pd
import statistical_analysis as s
import os
import time

from orbit_association import orbit_association
from PropagationFunction import MonteCarloPropagation

# Get the directory this script is in
script_dir = os.path.dirname(os.path.abspath(__file__))

# Build a full path to the CSV file
ref_path = os.path.join(script_dir, 'truth_state_vectors.csv')
cand_path = os.path.join(script_dir, 'candidate_state_vectors.csv')

# Read it
referenceData = pd.read_csv(ref_path)

referenceData=s.generate_cov(referenceData)
candidateData=pd.read_csv(cand_path)

start = time.time()
associated_states, results, bogus_states = orbit_association(referenceData,candidateData,MonteCarloPropagation)
end = time.time()
print(end-start)