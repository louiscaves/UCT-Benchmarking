#                                       #
# UCTP Benchmarker Skeleton: Evaluation #
#                                       #

# to be run after running UCTP

# === Import Required Libraries ===

# === Import Local Dependencies ==
import residual_analysis
import orbit_association
import binary_grader
import dummy_uctp

# === Main Execution Block ===

dummy_uctp.dummy('truth_obs.csv','dataset.csv') # only use if no real uctp in process
binary_grader('')