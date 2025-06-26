#                                       #
# UCTP Benchmarker Skeleton: Evaluation #
#                                       #

# to be run after running UCTP

# === Import Required Libraries ===
import time
import pandas as pd
import os
import numpy as np

# === Import Local Dependencies ==
from libraries.readData import readData
from libraries.propagator import monteCarloPropagator
from libraries.ephermisPropagator import ephemerisPropagator
from libraries.orbitAssociation import orbitAssociation
from libraries.regressionMetrics import regressionMetrics
from libraries.binaryMetrics import binaryMetrics
from libraries.fitMetrics import fitMetrics
from libraries.evaluationReport import evaluationReport

# === Main Execution Block ===
if __name__ == "__main__":

    start = time.perf_counter()

    # Fix potential current working dir issues
    os.chdir(os.path.dirname(os.path.abspath(__file__)))

    print("Reading data")
    ref_obs, ref_orbits, _, uctp_output = readData('./data/ref_obs.csv','./data/ref_orbits.csv','./data/dataset.csv', './data/uctp_output.json')

    # Perform orbit association
    print("Associating orbits")
    associated_orbits, association_results, nonassociated_orbits = orbitAssociation(ref_orbits, uctp_output, monteCarloPropagator)
    associated_orbits.to_csv("associated_orbits.csv", index=False)

    # Obtain binary metrics
    print("Computing binary metrics")
    binary_results = binaryMetrics(ref_obs,associated_orbits)

    # Obtain orbit residual metrics
    print("Computing residual metrics")
    regression_results = regressionMetrics(ref_orbits, associated_orbits, monteCarloPropagator)

    # Obtain fit metrics
    print("Computing fit metrics")
    fit_cand_results = fitMetrics(ref_obs, uctp_output, ephemerisPropagator, False)
    fit_ref_results = fitMetrics(ref_obs, associated_orbits, ephemerisPropagator, True)

    # Output metrics
    print("Saving...")
    evals = evaluationReport(association_results, binary_results, regression_results, fit_ref_results, fit_cand_results)
    end = time.perf_counter()

    # Print time elapsed
    print(f"Elapsed time: {(end - start) / 60:.2f} minutes")
