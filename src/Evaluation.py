#                                       #
# UCTP Benchmarker Skeleton: Evaluation #
#                                       #

# to be run after running UCTP

# === Import Required Libraries ===
import time
import pandas as pd
import os
import sys
import numpy as np
import subprocess

# === Import Local Dependencies ==
from libraries.readData import readData
from libraries.propagator import monteCarloPropagator, ephemerisPropagator,TLEpropagator
#from libraries.ephermisPropagator import ephemerisPropagator
from libraries.orbitAssociation import orbitAssociation
from libraries.stateMetrics import stateMetrics
from libraries.binaryMetrics import binaryMetrics
from libraries.residualMetrics import residualMetrics
from libraries.evaluationReport import evaluationReport
#import libraries.reportGenerator


# === Main Execution Block ===
if __name__ == "__main__":

    start = time.perf_counter()

    # Fix potential current working dir issues
    os.chdir(os.path.dirname(os.path.abspath(__file__)))

    print("Reading data")
    ref_obs, ref_orbits, _, uctp_output = readData('./data/ref_obs.csv','./data/ref_orbits.csv','./data/dataset.csv', './data/uctp_output.json')

    # Perform orbit association
    print("Associating orbits")
    associated_orbits, association_results, nonassociated_orbits = orbitAssociation(ref_orbits, uctp_output, ephemerisPropagator)
    #associated_orbits.to_csv("associated_orbits.csv", index=False)

    # Obtain binary metrics
    print("Computing binary metrics")
    binary_results = binaryMetrics(ref_obs,associated_orbits)

    # Obtain orbit state metrics
    print("Computing state metrics")
    state_results = stateMetrics(ref_orbits, associated_orbits, monteCarloPropagator)

    # Obtain residual metrics
    print("Computing residual metrics")
    residual_cand_results = residualMetrics(ref_obs, uctp_output, ephemerisPropagator, False)
    residual_ref_results = residualMetrics(ref_obs, associated_orbits, ephemerisPropagator, True)

    # Output metrics
    print("Saving...")
    evals = evaluationReport(association_results, binary_results, state_results, residual_ref_results, residual_cand_results)

    # Output Report PDF
    print("Outputting to PDF")
    subprocess.run([sys.executable, "libraries/reportGenerator.py"])

    end = time.perf_counter()
    # Print time elapsed
    print(f"Elapsed time: {(end - start) / 60:.2f} minutes")
