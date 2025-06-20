#                                       #
# UCTP Benchmarker Skeleton: Evaluation #
#                                       #

# to be run after running UCTP

# === Import Required Libraries ===
import os

# === Import Local Dependencies ==
import residual_analysis
import orbit_association
import binary_grader
import dummy_uctp

# === Main Execution Block ===
os.chdir(os.path.dirname(os.path.abspath(__file__)))
dummy_uctp.dummy('../data/truth_obs.csv','../data/dataset.csv') # only use if no real uctp in process
binary_grader('')