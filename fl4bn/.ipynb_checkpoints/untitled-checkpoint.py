import pyagrum as gum

import pyagrum.clg as gclg

import json
import random 
import math

from utils import canon_from_file, discrete_from_file
from experiment import _get_inf_res

from CLGJT import combine_clgjt
from CCJunctionTreeParty import combine_jt
from CCBNetParty import combine

from var_elim_heurs import MinWeightVEH
from pgmpy.inference.EliminationOrder import MinWeight
from disc_fact import DiscFactCfg

from pgmpy.inference import VariableElimination

import numpy as np
import matplotlib.pyplot as plt

from itertools import product

import time

def ccjt_map(model, target, evidence):
    fact = model.query([target], evidence)
    hi = -1
    
    for state_comb in product(*fact.state_names.values()):
        name_to_state = dict(zip(ref_fact.state_names.keys(), state_comb))
        ref_val = cast(float, ref_fact.get_value(**name_to_state))
        
        if ref_val > hi:
            hi = ref_val
            map_pred = name_to_state[target]
    
    return map_pred
    
def canon_to_state(mean, discrete_model, var):
    for state in discrete_model.node_to_states[var]:
        lo, hi = state[1:-1].split(',')
        lo = float(lo)
        hi = float(hi)
        if mean >= lo and mean <= hi:
            return state        
        
def canon_to_ref_state(mean, discrete_model, var):
    cpd = discrete_model.get_cpds(var)
    for state in cpd.state_names[var]:
        lo, hi = state[1:-1].split(',')
        lo = float(lo)
        hi = float(hi)
        if mean >= lo and mean <= hi:
            return state
        
def ref_canon_to_state(mean, discrete_model, var):
    cpd = discrete_model.get_cpds(var)
    for state in cpd.state_names[var]:
        lo, hi = state[1:-1].split(',')
        lo = float(lo)
        hi = float(hi)
        if mean >= lo and mean <= hi:
            return state
        
    
def single_experiment(
    ref_model,
    ref_discrete,
    canon_model,
    discrete_model,
    solo_model,
    samples
):
    count = 0
    
    canon_count = 0
    discrete_count = 0
    discrete_error = 0
    errors = []
    errors_full = []
    
    solo_errors = []
    solo_errors_full = []
    
    ve = VariableElimination(ref_discrete)
    ref_counter = 0
    
    canon_time = 0
    discrete_time = 0
    
    for n, (evidence, target) in enumerate(samples):
        if n % 50 == 0 and n > 0:
            print(n)
        # if target not in discrete_model.node_to_states:
        #     continue
        ie = gclg.CLGVariableElimination(ref_model)
        ie.updateEvidence(evidence)
        ref_result = ie.canonicalPosterior(target)
        mean = ref_result._h * np.linalg.inv(ref_result._K)
    
        ref_mean = mean[0][0]
        
        # canon_out = canon_model.query(evidence, [target])[0]
        
        # mean = canon_out._h * np.linalg.inv(canon_out._K)
        start = time.time_ns()
        canon_mean = canon_model.query_mean_avg(evidence, [target])[0][0]
        end = time.time_ns()
        
        canon_time += end - start
        
        discrete_evidence = {}
        distr_discrete_evidence = {}
        for var in evidence:
            if var in discrete_model.local_bn.nodes:
                discrete_evidence[var] = ref_canon_to_state(evidence[var], ref_discrete, var)
                distr_discrete_evidence[var] = canon_to_state(evidence[var], discrete_model, var)
            for model in discrete_model.peers:
                if var in model.local_bn.nodes:
                    discrete_evidence[var] = ref_canon_to_state(evidence[var], ref_discrete, var)
                    distr_discrete_evidence[var] = canon_to_state(evidence[var], model, var)
#         discrete_pred = discrete_model.query([target], distr_discrete_evidence)
        
#         discrete_pred = ve.map_query([target], evidence=discrete_evidence, show_progress=False)[target]
        
        discrete_mean = 0
        start = time.time_ns()
        discrete_distr = discrete_model.query([target], evidence=distr_discrete_evidence)
        end = time.time_ns()
        discrete_time += end - start
        
        max_so_far = 0
        for state_comb in product(*discrete_distr.state_names.values()):
            lo, hi = state_comb[0][1:-1].split(',')
            lo = float(lo)
            hi = float(hi)
            name_to_state = dict(zip(discrete_distr.state_names.keys(), state_comb))
            val = float(discrete_distr.get_value(**name_to_state))
            if math.isnan(val):
                break
            discrete_mean += val * ((lo + hi) / 2) 
            if val > max_so_far:
                max_so_far = val
                discrete_map_lo, discrete_map_hi = lo, hi
            
        if math.isnan(val):
            continue
        ref_counter += 1
            
        lo = float(lo)
        hi = float(hi)
        if ref_mean >= discrete_map_lo and ref_mean <= discrete_map_hi:
            discrete_count += 1
        discrete_error += abs(discrete_mean - ref_mean) ** 2
            
        if canon_to_ref_state(ref_mean, ref_discrete, target) == canon_to_ref_state(canon_mean, ref_discrete, target):
            canon_count += 1
        
        errors.append(abs(canon_mean - ref_mean) ** 2)
        errors_full.append(abs(canon_mean - ref_mean) ** 2)
        if errors[-1] > 5 or errors[-1] < -5:
            errors = errors[:-1]
            count += 1
            
#         solo_errors.append(abs(solo_canon_mean[0][0] - ref_mean) ** 2)
#         solo_errors_full.append(abs(solo_canon_mean[0][0] - ref_mean) ** 2)
#         if solo_errors[-1] > 5 or solo_errors[-1] < -5:
#             solo_errors = solo_errors[:-1]
#             count += 1
    print('BREAKS: 3')
    print('total samples ' + str(ref_counter))
    print('discrete bin: ' + str(float(discrete_count) / ref_counter))
    print('discrete MSE: ' + str(discrete_error / ref_counter))
    print('canon bin:: ' + str(float(canon_count) / ref_counter))
    print('merged MSE: ' + str(np.sum(errors_full) / len(errors_full)))
    
    print('Discrete time: ' + str(discrete_time / len(samples)))
    print('Continuous time: ' + str(canon_time / len(samples)))
#     print('>5: ' + str(count))
    
#     print('solo MSE: ' + str(np.sum(solo_errors_full) / len(errors_full)))
    # print('CANONICAL ACCURACY: ' + str(canon_count / len(samples)))
    # print('DISCRETE ACCURACY: ' + str(discrete_count / len(samples)))
    
#     plt.hist(errors, color='lightgreen', ec='black', bins=np.arange(-5, 5, step=0.1), density=False)
#     plt.xlim(0, 10)
#     plt.xticks(np.arange(0, 10, step=1))  # Set label locations.
#     plt.savefig('canon-merged.png')
    
#     plt.clf()
    
#     plt.hist(solo_errors, color='lightgreen', ec='black', bins=np.arange(-5, 5, step=0.1), density=False)
#     plt.xlim(0, 10)
#     plt.xticks(np.arange(0, 10, step=1))  # Set label locations.
#     plt.savefig('canon-solo.png')
    
def generate_samples(n_samples, network, overlap_vars, party_networks, canon_net = None):
    samples = []
    all_nodes = network.names()
    ie = gclg.CLGVariableElimination(network)
    
    for _ in range(n_samples):
        target = overlap_vars[random.randrange(len(overlap_vars))]
        evidences = {}
        
        # size = random.randrange(5, 15)
        size = 6
        # canon_net_nodes = canon_net.names() if canon_net is not None else network.names()
        for party_id, party_net in enumerate(party_networks):
            canon_net_nodes = party_net.names()
            for idx in range(size):
                var = target
                while (var in evidences) or (var == target) or (var not in canon_net_nodes) or (var in overlap_vars):
                    var = canon_net_nodes[random.randrange(len(canon_net_nodes))]

                var_mean = ie.posterior(var).mu()
                var_sd = ie.posterior(var).sigma()
                    

                value = random.gauss(var_mean, var_sd)
                if idx == 0 and party_id == 0:
                    # value = random.uniform(-10, 10)
                    value = random.gauss(var_mean, var_sd * 2)

                evidences[var] = value
                ie.updateEvidence({var: value})

        samples.append( (evidences, target) )
    
    return samples

random.seed(0)
ref_model = canon_from_file("models/ecoli70.json")

ref_discrete = discrete_from_file("models/ecoli70disc3.json", num_breaks=3, debug=False)
# ref_discrete = None

canon_nets = []
discrete_nets = []
for i in range(4):
    canon_nets.append(canon_from_file("models/ecoli70p" + str(i) + ".json"))
    discrete_nets.append(discrete_from_file("models/ecoli70dp" + str(i) + "3.json", debug=False))

weights = [0.25, 0.25, 0.25, 0.25]
    
canon_model = combine_clgjt(canon_nets, weights)
print(canon_model.identifier)
dfc = DiscFactCfg(False, np.float64)
veh = MinWeightVEH()
# weights = [0.5, 0.5]
discrete_model = combine(discrete_nets, weights, True, dfc, veh)
# discrete_model = None
print("CABN done")

overlap = [v for v in set(canon_nets[0].names()) & set(canon_nets[1].names())]
samples = generate_samples(1000, ref_model, overlap, canon_nets, None)
print('Queries generated')

single_experiment(
    ref_model,
    ref_discrete,
    canon_model,
    discrete_model,
    canon_nets[3],
    samples
)