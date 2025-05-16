import numpy as np
from numpy import linalg

import math
import json

import pyagrum as gum
import pyagrum.clg as gclg

from pgmpy.models import BayesianNetwork
from pgmpy.factors.discrete.CPD import TabularCPD

def sigma_to_K(Beta, sd, mean):
    '''
    Takes CLG coefficients and returns in canonical form
    NOTE: might not work, function  note used in the main code
    '''
    if Beta:
        n = Beta.size()
        mu = np.zeros(n)
        mu[0] = mean

        K = np.zeros(n, n)
        h = np.zeros(n)

        sd_inv = linalg.inv(sd)
        K_1 = np.transpose(Beta) * sd_inv * Beta
        K_2 = -np.transpose(Beta) * sd_inv
        K_3 = - sd_inv * Beta
        K_4 = sd_inv

        K[:n,:n] = K_1
        K[:n,n:] = K_2
        K[n:,:n] = K_3
        K[n:,n:] = K_4

        h = K * mu
    else:
        mu = np.array([mean])
        sd_inv = linalg.inv(sd)
        K = np.array( sd_inv )
    
    g = - (0.5 * np.transpose(mu) * K * mu) - np.log( ((2 * math.PI) ** (n / 2)) * ( np.abs(sd) ** 0.5 ) )
    
    return K, h, g

def canon_from_file(filepath: str):
    data = json.load(open(filepath))    
    model=gclg.CLG()

    for var in data:
        mean = data[var]['coefficients'][0]
        sd = data[var]['sd']
        assert sd >= 0.0
        model.add(gclg.GaussianVariable(var,mean,sd))
        
    for var in data:
        for idx, parent in enumerate(data[var]['parents']):
            model.addArc(parent, var, data[var]['coefficients'][idx + 1])

    return model
                         
def discrete_from_file(filepath: str, num_breaks=3, debug=False):
    '''
    Loads a discrete BN from a JSON file
    '''
    data = json.load(open(filepath))
    
    model = BayesianNetwork()
    
    parents = {}
    
    for var in data:
        model.add_node(var)
        parents[var] = []
    
    for var in data:
        for idx, parent in enumerate(data[var]['parents']):
            parents[var].append(parent)
            model.add_edge(parent, var)
            
    for var in data:
        DEBUG = (True) and debug
        
        states = {}
        states[var] = data[var]['state names'][0]
        variable_card = len(states[var])
        if len(parents[var]) > 0:
            
            evidence_card = [
                len(data[var]['state names'][i+1]) for i in range(len(parents[var]))
            ]
        else:
            evidence_card = None
            parents[var] = None
        
        for idx, parent in enumerate(data[var]['parents']):
            states[parent] = data[var]['state names'][idx + 1]
        if evidence_card is not None:
            cpd_table = np.array(data[var]['cpd']).reshape(np.prod(evidence_card), variable_card).transpose()
        else:
            cpd_table = np.array(data[var]['cpd']).reshape(variable_card, 1)
        
        for idx, row in enumerate(cpd_table):
            for jdx, el in enumerate(row):
                if cpd_table[idx][jdx] == 'NA' or float(cpd_table[idx][jdx]) == 0.0:
                    cpd_table[idx][jdx] = np.float64(0.0001)
                    
        cpd_table = np.array(cpd_table, dtype=np.float64)
        for idx, row in enumerate(cpd_table):
            for jdx, el in enumerate(row): 
                cpd_table[idx][jdx] = np.float64(el)
                

        if DEBUG:
            print(cpd_table)
            print(np.sum(cpd_table))
        # for j in range(len(cpd_table[0])):
        #     tot = (np.sum([cpd_table[i][j] for i in range(num_breaks)]))
        #     # print(tot)
        #     if tot <= 0.99 or tot >= 1.01:
        #         for i in range(num_breaks):
        #             if tot >= 0.01:    
        #                 cpd_table[i][j] = cpd_table[i][j] / tot
        #             else:
        #                 cpd_table[i][j] = 1.0 / num_breaks
        
        var_cpd = TabularCPD(
            var,
            variable_card,
            cpd_table,
            evidence=parents[var],
            evidence_card=evidence_card,
            state_names=states
        )
        
        model.add_cpds(var_cpd)
        
    return model
            
        
                