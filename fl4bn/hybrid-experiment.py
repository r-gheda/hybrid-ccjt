from HybridCLGBayesianNetwork import HybridCLGBayesianNetwork
from HybridJTParty import combine_hybrid_jt
from CCJunctionTreeParty import combine_jt
from CCBNetParty import combine

from var_elim_heurs import MinWeightVEH
from disc_fact import DiscFactCfg

from utils import canon_from_file, discrete_from_file

import numpy as np
import random

from itertools import product
from typing import cast
import math
import json

DATASET = "healthcare"
BREAKS = 3
N_PARTIES = 2
N_SAMPLES = 1000
OVERLAP = 10
N_EVIDENCE = 1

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
        
    if mean < float(cpd.state_names[var][0][1:-1].split(',')[0]):
        return cpd.state_names[var][0]
    else:
        return cpd.state_names[var][-1]
        
def _calc_brier(
        ref_facts,
        pred_facts):
    acc = []
    nans = []
    val_err = []
    for i, ref_fact in enumerate(ref_facts):
        # print(ref_fact)
        for state_comb in product(*ref_fact.state_names.values()):
            name_to_state = dict(zip(ref_fact.state_names.keys(), state_comb))
            ref_val = cast(float, ref_fact.get_value(**name_to_state))
            if math.isnan(ref_val):
                # print(ref_fact)
                # nans.append(i)
                break
            try:
                # print(pred_facts[i])
                pred_val = cast(float, pred_facts[i].get_value(**name_to_state))
                # print(pred_val)
                if math.isnan(pred_val):
                    # print(pred_facts[i])
                    pred_val = 1.0 / len(*ref_fact.state_names.values())
                    # print(len(*ref_fact.state_names.values()))
                    pred_val = 0.0
                    # print(ref_val)
                    nans.append(i)
                    continue
                    # continue
            except ValueError:
                val_err.append(0)
                continue
                
            acc.append((ref_val - pred_val) ** 2)
        # print("++++++")
    print("======")
    print('acc: ' + str(len(acc)))
    print('nans: ' + str(len(nans)))
    print('val err: ' + str(len(val_err)))
    return sum(acc) / len(acc), nans

def experiment(ref_model, hybrid_ccjt, discrete_ccjt, ccbnet_model, samples):
    tot_brier_score = 0
    ref_res = []
    ccjt_res = []
    disc_res = []
    ccbnet_res = []
    
    c_ref_res = []
    c_ccjt_res = []
    c_disc_res = []
    c_ccbnet_res = []
    
    hybrid_msgs = 0
    disc_msgs = 0
    ccbnet_msgs = 0
    
    c_hybrid_msgs = 0
    c_disc_msgs = 0
    c_ccbnet_msgs = 0

    ccjt_mses = []
    dccjt_mse = []
    dccbnet_mse = []
    
    for n, (evidence, d_target, c_target) in enumerate(samples):
        if n % 10 == 0 and n > 0:
            print(n)
            
        # print("=======")
        # print(evidence)
        # print(d_target)
        # print(c_target)
        
        
        ref_res.append(ref_model.strong_marginalization(evidence, {d_target}, False))
        c_ref_res = ref_model.weak_marginalization(evidence, c_target, False)
        
        ccjt_res.append(hybrid_ccjt.query(evidence, d_target))
        hybrid_msgs += hybrid_ccjt.last_nr_comm_vals
        
        c_ccjt_res.append(hybrid_ccjt.query(evidence, c_target))
        mse = (c_ccjt_res[-1] - c_ref_res) ** 2
        if not math.isnan(mse):
            ccjt_mses.append(mse)
        c_hybrid_msgs += hybrid_ccjt.last_nr_comm_vals
        
        disc_evidence = {}
        for var in evidence:
            if ref_model.is_node_continuous[var]:
                if var in discrete_ccjt.local_bn.nodes():
                    disc_evidence[var] = ref_canon_to_state(evidence[var], discrete_ccjt.local_bn, var)
                    continue

                for party in discrete_ccjt.peers:
                    if var in party.local_bn.nodes():
                        disc_evidence[var] = ref_canon_to_state(evidence[var], party.local_bn, var)
                        break
                
            else:
                disc_evidence[var] = evidence[var]
                
        # print(disc_evidence)
        disc_res.append(discrete_ccjt.query([d_target], disc_evidence))
        ccbnet_res.append(ccbnet_model.query([d_target], disc_evidence))
        disc_msgs += discrete_ccjt.last_nr_comm_vals
        ccbnet_msgs += ccbnet_model.last_nr_comm_vals
        
        c_disc_res.append(discrete_ccjt.query([c_target], disc_evidence))
        c_ccbnet_res.append(ccbnet_model.query([c_target], disc_evidence))
        c_disc_msgs += discrete_ccjt.last_nr_comm_vals
        c_ccbnet_msgs += ccbnet_model.last_nr_comm_vals
        
        
        discrete_mean = 0
        nan = False
        for state_comb in product(*c_disc_res[-1].state_names.values()):
            lo, hi = state_comb[0][1:-1].split(',')
            lo = float(lo)
            hi = float(hi)
            name_to_state = dict(zip(c_disc_res[-1].state_names.keys(), state_comb))
            val = float(c_disc_res[-1].get_value(**name_to_state))
            if math.isnan(val) or math.isnan(c_ref_res):
                nan = True
                break
            discrete_mean += val * ((lo + hi) / 2) 
        if not nan:
            dccjt_mse.append(abs(discrete_mean - c_ref_res) ** 2)

        discrete_mean = 0
        nan = False
        for state_comb in product(*c_ccbnet_res[-1].state_names.values()):
            lo, hi = state_comb[0][1:-1].split(',')
            lo = float(lo)
            hi = float(hi)
            name_to_state = dict(zip(c_ccbnet_res[-1].state_names.keys(), state_comb))
            val = float(c_ccbnet_res[-1].get_value(**name_to_state))
            if math.isnan(val) or math.isnan(c_ref_res):
                nan = True
                break
            discrete_mean += val * ((lo + hi) / 2) 
        if not nan:
            dccbnet_mse.append(abs(discrete_mean - c_ref_res) ** 2)
    
        
    print('Hybrid CCJT MSE: ' + str(sum(ccjt_mses) / len(ccjt_mses)))
    print('D-CCJT MSE: ' + str(sum(dccjt_mse) / len(dccjt_mse)))
    print('CCBNet MSE: ' + str(sum(dccbnet_mse) / len(dccbnet_mse)))
    
    h_acc, nans = _calc_brier(ref_res, ccjt_res)
    print('Hybrid Brier score: ' + str(h_acc))
    print('Hybrid AvgCommVals: ' + str(hybrid_msgs / len(samples)))
    
    acc, nans = _calc_brier(ref_res, disc_res)
    print('Delta-CCJT Brier score: ' + str(acc))
    print('Delta-CCJT AvgCommVals: ' + str(disc_msgs / len(samples)))
    
    acc, nans = _calc_brier(ref_res, ccbnet_res)
    print('CCBNet Brier score: ' + str(acc))
    print('CCBNet AvgCommVals: ' + str(ccbnet_msgs / len(samples)))
        

def generate_samples(n_samples, variables, discrete_vars, cont_vars, datapath):
    samples = []
    size = N_EVIDENCE
    data = json.load(open(datapath))

    tot_samples = len(data['value'][0]['value'])
    
    for qid in range(1, n_samples+1):
        d_target = discrete_vars[random.randrange(len(discrete_vars))]
        c_target = cont_vars[random.randrange(len(cont_vars))]
        evidence = {}
        for vid in range(size):
            var = d_target
            while (var in evidence) or (var == d_target) or (var == c_target):
                var_idx = random.randrange(len(variables))
                var = data['attributes']['names']['value'][var_idx]

            val = data['value'][var_idx]['value'][tot_samples - qid]
            if 'levels' in data['value'][var_idx]['attributes']:
                val = data['value'][var_idx]['attributes']['levels']['value'][val-1]
            evidence[var] = val

        samples.append((evidence, d_target, c_target))
        
    return samples


ref_model = HybridCLGBayesianNetwork()
ref_model.parse_from_json('hybrid-models/' + DATASET + '.json')
print('parsed main net')
hybrid_nets = []
discrete_nets = []
for i in range(1, N_PARTIES+1):
    hybrid_nets.append(HybridCLGBayesianNetwork())
    hybrid_nets[-1].parse_from_json("hybrid-models/" + str(N_PARTIES) + "-parties/" + str(OVERLAP) + 'ov/' + DATASET + "-p" + str(i) + ".json")
    print('parsed hybrid net')
    discrete_nets.append(discrete_from_file("discretized-models/" + str(N_PARTIES) + "-parties/" + str(OVERLAP) + 'ov/' + DATASET + "-p" + str(i) + "-" + str(BREAKS) + ".json", debug=False))
    print('parsed discrete net')

dfc = DiscFactCfg(False, np.float64)
veh = MinWeightVEH()
print('combine jt')
discrete_model = combine_jt(discrete_nets, [1.0 / N_PARTIES for _ in range(N_PARTIES)], True, dfc, veh)

ccbnet_model = combine(discrete_nets, [1.0 / N_PARTIES for _ in range(N_PARTIES)], True, dfc, veh)

# overlap = [v for v in bn[0].nodes & bn[1].nodes]
target_variables = [node for node in ref_model.nodes if not ref_model.is_node_continuous[node]]
print(target_variables)
cont_vars = [node for node in hybrid_nets[0].nodes if ref_model.is_node_continuous[node]]
# target_variables = ["A"]
party_vars = [net.nodes for net in hybrid_nets]

samples = generate_samples(N_SAMPLES, list(ref_model.nodes), target_variables, cont_vars, 'sample-queries/' + DATASET + '.json')
# samples = [({'C': 'none'}, 'A')]

print('combining hybrid')
hybrid_ccjt = combine_hybrid_jt(
    hybrid_nets,
    [1.0 / N_PARTIES for _ in range(N_PARTIES)],
    False,
    DiscFactCfg(False, np.float64),
    MinWeightVEH()
)
print('experimenting...')
experiment(
    ref_model,
    hybrid_ccjt,
    discrete_model,
    ccbnet_model,
    samples
)

print(hybrid_nets[0].avg_weight / N_SAMPLES)
print(ref_model.avg_weight / N_SAMPLES)