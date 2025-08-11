# === Import Required Libraries ===
import numpy as np
import os
import json
import pandas as pd


os.chdir(os.path.dirname(os.path.abspath(__file__)))


# === Import Local Dependencies ===
import libraries.apiIntegration as apiI
from libraries.unitConversion import unitConversion
import libraries.dataManipulation as dataM
import libraries.windowTools as windowTools
from libraries.timerClass import Timer
import libraries.windowCheck as windowCheck

from libraries.dataManipulation import binTracks

from libraries.TLEGeneration import TLEGeneration

# === Define Functions ===

# === Main Execution Block ===

# Fix potential current working dir issues



print( apiI.UDLTokenGen('Binyamin.stivi', 'PleaseG1veMeMoreData'))