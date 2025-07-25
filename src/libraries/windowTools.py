#imports
import pandas as pd
import numpy as np
import ast
from itertools import product

def codeGenerator(parameters):
    '''create list of combination of user selected dataset parameters'''
    #parse target object parameters
    target_mask = []
    targ_ob_dict = ast.literal_eval(parameters.at[0,'Value'])

    for key in targ_ob_dict:
        if bool(targ_ob_dict[key]):
            target_mask.append(True)
        else:
            target_mask.append(False)

    target_objects = ["H","C","A","U","N"]
    targ_ob_comb = np.array(target_objects)[target_mask]
    print(targ_ob_comb)

    #parse object distribution parameters
    obj_dist_comb = [str(x) for x in ast.literal_eval(parameters.at[1, 'Value'])]
    print(obj_dist_comb)

    #parse regime parameters
    regime_dict = ast.literal_eval(parameters.at[2,'Value'])
    regime_mask = []

    for key in regime_dict:
        if bool(regime_dict[key]):
            regime_mask.append(True)
        else:
            regime_mask.append(False)

    regimes = ['LEO','MEO','GEO','HEO','ALL','LMO','LGO','LHO','MGO','MHO','GHO','LMG','LMH','LGH','MGH']
    regime_comb = np.array(regimes)[regime_mask]
    print(regime_comb)

    #parse event parameters
    event_dict = ast.literal_eval(parameters.at[3,'Value'])
    event_mask = []

    for key in event_dict:
        if bool(event_dict[key]):
            event_mask.append(True)
        else:
            event_mask.append(False)

    events= ['MB','BU','LL','NE']
    event_comb = np.array(events)[event_mask]
    print(event_comb)

    #parse sensor type parameters
    sensor_dict = ast.literal_eval(parameters.at[4,'Value'])
    sensor_mask = []

    for key in sensor_dict:
        if bool(sensor_dict[key]):
            sensor_mask.append(True)
        else:
            sensor_mask.append(False)

    sensor_types = ['OP','RA','RF','FU','OR','RO','RR']
    sensor_comb = np.array(sensor_types)[sensor_mask]
    print(sensor_comb)

    #parse percent orbit tracked parameters
    percent_dict = ast.literal_eval(parameters.at[5,'Value'])
    percent_mask = []

    for key in percent_dict:
        if bool(percent_dict[key]):
            percent_mask.append(True)
        else:
            percent_mask.append(False)

    percents = ['A','S','L']
    percent_comb = np.array(percents)[percent_mask]
    print(percent_comb)

    #parse period between tracks parameters
    period_dict = ast.literal_eval(parameters.at[6,'Value'])
    period_mask = []   

    for key in period_dict:
        if bool(period_dict[key]):
            period_mask.append(True)
        else:
            period_mask.append(False)

    periods = ['A','S','L']
    period_comb = np.array(periods)[period_mask]
    print(period_comb)

    #parse observation count parameters
    obs_count_dict = ast.literal_eval(parameters.at[7,'Value'])
    obs_count_mask = []

    for key in obs_count_dict:
        if bool(obs_count_dict[key]):
            obs_count_mask.append(True)
        else:
            obs_count_mask.append(False)

    obs_counts = ['A','S','L']
    obs_count_comb = np.array(obs_counts)[obs_count_mask]
    print(obs_count_comb)

    #parse total object count parameters
    total_obj_count_dict = ast.literal_eval(parameters.at[8,'Value'])
    total_obj_count_mask = []

    for key in total_obj_count_dict:
        if bool(total_obj_count_dict[key]):
            total_obj_count_mask.append(True)
        else:
            total_obj_count_mask.append(False)

    total_obj_counts = ['H','S','L']
    total_obj_count_comb = np.array(total_obj_counts)[total_obj_count_mask]
    print(total_obj_count_comb)

    #parse time window parameters
    time_comb = [str(x) for x in ast.literal_eval(parameters.at[9, 'Value'])]
    print(time_comb)

    dataset_codes = []
    for combo in product(targ_ob_comb,obj_dist_comb,regime_comb,event_comb,sensor_comb,percent_comb,period_comb,obs_count_comb,total_obj_count_comb,time_comb):
        code = ''.join(str(part) for part in combo)
        dataset_codes.append(code)
    return(dataset_codes)

def setRecycler(desired_sets, existing_sets):
        
        #return redundant sets and remove redundancies from desired sets
    redundant_sets = desired_sets[desired_sets['Dataset Code'].isin(existing_sets['Dataset Code'])]
    desired_sets.drop(index=(desired_sets[desired_sets['Dataset Code'].isin(redundant_sets['Dataset Code'])]).index, inplace=True)

    #create dataset code class object
    class DatasetCode:
        regime_ranges = { #in kilometers
            'LEO':'<2000',
            'MEO':'2000..35786',
            'GEO':'>35786'
        }
        
        #dict of regime and all regimes containing that regime
        regime_superiors = {
            'LEO':['LMO','LGO','LHO','LMG','LMH','LGH','ALL'],
            'MEO':['LMO','MGO','MHO','LMG','LMH','MGH','ALL'],
            'GEO':['LGO','MGO','GHO','LMG','LGH','MGH','ALL'],
            'HEO':['LHO','MHO','GHO','LMH','LGH','MGH','ALL'],
            'LMO':['LMG','LMH','ALL'],
            'LGO':['LMG','LGH','ALL'],
            'LHO':['LMH','LGH','ALL'],
            'MGO':['LMG','MGH','ALL'],
            'MHO':['LMH','MGH','ALL'],
            'GHO':['LGH','MGH','ALL'],
            'ALL':[]}
        
        #sensor param and sensor param that contains them
        sensor_superiors = {
            'OP': ['OR','RO'],
            'RA': ['RR','RO'],
            'RF': ['OR','RR']}
        
        #UDL service names
        sensor_type_queries = {
            'OP': 'eoobservation',
            'RA': 'radarobservation',
            'RF': 'rfobservation'
        }
        
        #dicts of params in order of least to most data required
        obs_count_hierarchy = {'A':0,'S':1,'N':2}

        coverage_hierarchy = {'A':0,'S':1,'N':2}

        obj_count_hierarchy = {'L':0,'S':1,'H':2}

        track_gap_hierarchy = {'A':0,'S':1,'N':2}

        #less than function that compares two dataset codes for if one could be recycled from another
        def __lt__(self, other):
            if ((self.ObjType==other.ObjType or self.ObjType=='U')
            and (self.ObjDist<=other.ObjDist or self.ObjDist=='UN')
            and (self.Regime==other.Regime or other.Regime in self.regime_superiors[self.Regime])
            and (self.Event==other.Event or self.Event=='NE')
            and (self.SensorType==other.SensorType or other.SensorType=='FU' or other.SensorType in self.sensor_superiors[self.SensorType])
            and (self.coverage_hierarchy[self.PercentOrb] <= self.coverage_hierarchy[other.PercentOrb])
            and (self.track_gap_hierarchy[self.TrackGapPer] <= self.track_gap_hierarchy[other.TrackGapPer])
            and (self.obs_count_hierarchy[self.ObsCount]<=self.obs_count_hierarchy[other.ObsCount])
            and (self.obj_count_hierarchy[self.ObjCount] <= self.obj_count_hierarchy[other.ObjCount])
            and (self.TimeWindow <= other.TimeWindow)):
                return True
            else: return False
            
        def __init__(self,ObjType,ObjDist,Regime,Event,SensorType,PercentOrb,TrackGapPer,
                    ObsCount,ObjCount,TimeWindow):
            self.ObjType = ObjType
            self.ObjDist = ObjDist
            self.Regime = Regime
            self.Event = Event
            self.SensorType = SensorType
            self.PercentOrb = PercentOrb
            self.TrackGapPer = TrackGapPer
            self.ObsCount = ObsCount
            self.ObjCount = ObjCount
            self.TimeWindow = TimeWindow
        def __str__(self):
            return f"{self.ObjType}{self.ObjDist}{self.Regime}{self.Event}{self.SensorType}" \
                f"{self.PercentOrb}{self.TrackGapPer}{self.ObsCount}{self.ObjCount}{self.TimeWindow}"
        def __repr__(self):
            return self.__str__()
        
        #turn list into DatasetCode objects
    desired_DatasetCodes = []
    for dscode in desired_sets['Dataset Code']:
        dscode = DatasetCode(dscode[0],dscode[1:3],dscode[3:6],dscode[6:8],dscode[8:10],dscode[10],dscode[11],dscode[12],
                        dscode[13],dscode[14:16])
        desired_DatasetCodes.append(dscode)

    existing_DatasetCodes = []
    for dscode in existing_sets['Dataset Code']:
        dscode = DatasetCode(dscode[0],dscode[1:3],dscode[3:6],dscode[6:8],dscode[8:10],dscode[10],dscode[11],dscode[12],
                        dscode[13],dscode[14:16])
        existing_DatasetCodes.append(dscode)

        
    #return dict of downsampleable sets
    recyclable_sets = dict()
    for dscode in desired_DatasetCodes:
        for existing_dscode in existing_DatasetCodes:
            if dscode < existing_dscode:
                print(f"Dataset Code {dscode} can be recycled from {existing_dscode}")
                recyclable_sets[dscode] = existing_dscode
                break

    desired_DatasetCodes = [code for code in desired_DatasetCodes if code not in recyclable_sets]

    #return list of remaining sets that cannot be downsampled internally, socre by whar can be recycled from the most other sets
    unrecyclable_sets = []
    scores_dict = dict()
    for dscode in desired_DatasetCodes:
        score = -1
        for dscode2 in desired_DatasetCodes:
            if dscode < dscode2:
                score += 1
        scores_dict[dscode] = score

    #sort by lowest score
    scores_sorted = np.array(sorted(scores_dict.items(), key=lambda x: x[1]))

    #unrecyclable sets are those with score of zero
    unrecyclable_sets = []
    for s in np.unique(scores_sorted[:,1]):
        
        unrecyclable_sets.extend(scores_sorted[scores_sorted[:,1]==s,0])
        desired_DatasetCodes = [code for code in desired_DatasetCodes if code not in unrecyclable_sets]

        #check if all others can be generated if unrecyclable set can be
        internal_recyclable_sets = dict()
        for dscode in desired_DatasetCodes:
            for unrec_dscode in unrecyclable_sets:
                if dscode < unrec_dscode:
                    print(f"Dataset Code {dscode} can be recycled from {unrec_dscode} internally")
                    internal_recyclable_sets[dscode] = unrec_dscode
                    break
        
        if len(internal_recyclable_sets) == len(desired_DatasetCodes):
            break

    #return redundant sets, internally recyclable sets, and unrecyclable sets, also save for debugging
    return(redundant_sets, internal_recyclable_sets, unrecyclable_sets,recyclable_sets)


