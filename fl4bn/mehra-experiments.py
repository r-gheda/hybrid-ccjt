from HybridCLGBayesianNetwork import HybridCLGBayesianNetwork
from MehraHybridJTParty import mehra_combine_hybrid_jt
from CCJunctionTreeParty import combine_jt
from CCBNetParty import combine

from var_elim_heurs import MinWeightVEH
from disc_fact import DiscFactCfg

from utils import canon_from_file, discrete_from_file

import numpy as np
import random

from pgmpy.factors.discrete.CPD import TabularCPD

from itertools import product
from typing import cast
import math
import json
    
state_names = {
    'Region': ['East Midlands', 'East of England', 'Greater London Authority', 'North East', 'North West',  'South East', 'South West', 'West Midlands', 'Yorkshire and The Humber' ],
    'Zone': ["Birkenhead Urban Area","Blackpool Urban Area","Bournemouth Urban Area","Brighton/Worthing/Littlehampton","Bristol Urban Area","Coventry/Bedworth","Eastern","East Midlands","Greater London Urban Area","Greater Manchester Urban Area","Kingston upon Hull","Leicester Urban Area","Liverpool Urban Area","North East","North West & Merseyside","Nottingham Urban Area","Portsmouth Urban Area","Preston Urban Area","Reading/Wokingham Urban Area","Sheffield Urban Area","Southampton Urban Area","South East","Southend Urban Area","South West","Teesside Urban Area","The Potteries","Tyneside","West Midlands","West Midlands Urban Area","West Yorkshire Urban Area","Yorkshire & Humberside"],
    'Type': ["Background Rural","Background Suburban","Background Urban","Industrial Suburban","Industrial Urban","Traffic Urban"],
    'Year': ["1981","1982","1983","1984","1985","1986","1987","1988","1989","1990","1991","1992","1993","1994","1995","1996","1997","1998","1999","2000"],
    'Season': ["Fall","Spring","Summer","Winter"],
    'Month': ["01","02","03","04","05","06","07","08","09","10","11","12"],
    'Day': ["01","02","03","04","05","06","07","08","09","10","11","12","13","14","15","16","17","18","19","20","21","22","23","24","25","26","27","28","29","30","31"],
    'Hour': ["00","01","02","03","04","05","06","07","08","09","10","11","12","13","14","15","16","17","18","19","20","21","22","23"]
}


DATASET = "mehra"
BREAKS = 3
N_PARTIES = 8
N_SAMPLES = 10
OVERLAP = 30
N_EVIDENCE = 2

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
                    # pred_val = 0.0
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

def experiment(hybrid_ccjt, discrete_ccjt, ccbnet_model, evidences, targets):
    ref_res = [ [tg[0][var] for var in tg[0]][0] for tg in targets ]
    ccjt_res = []
    disc_res = []
    ccbnet_res = []
    
    c_ref_res = [ [tg[1][var] for var in tg[1]][0] for tg in targets ]
    c_ccjt_res = []
    c_disc_res = []
    c_ccbnet_res = []
    
    hybrid_msgs = 0
    disc_msgs = 0
    ccbnet_msgs = 0
    
    c_disc_msgs = 0
    c_ccbnet_msgs = 0

    ccjt_mses = []
    dccjt_mse = []
    dccbnet_mse = []
    
    for n in range(N_SAMPLES):
        if n % 10 == 0 and n > 0:
            print(n)
        
        evidence = evidences[n]
        
        d_target = [ v for v in targets[n][0]][0]
        c_target = [ v for v in targets[n][1]][0]
        
#         print(evidence)
        
        ccjt_res.append(hybrid_ccjt.query(evidence, d_target))
        hybrid_msgs += hybrid_ccjt.last_nr_comm_vals
        
        c_ccjt_res.append(hybrid_ccjt.query(evidence, c_target))
        mse = (c_ccjt_res[-1] - c_ref_res[-1]) ** 2
        if not math.isnan(mse):
            ccjt_mses.append(mse)
        
#         disc_evidence = {}
#         for var in evidence:
#             if not var in state_names:
#                 if var in discrete_ccjt.local_bn.nodes():
#                     disc_evidence[var] = ref_canon_to_state(evidence[var], discrete_ccjt.local_bn, var)
#                     continue

#                 for party in discrete_ccjt.peers:
#                     if var in party.local_bn.nodes() and (party.local_bn.get_cpds(var) != None):
#                         disc_evidence[var] = ref_canon_to_state(evidence[var], party.local_bn, var)
#                         break
                
#             else:
#                 disc_evidence[var] = evidence[var]
        
#         print(disc_evidence)
                
#         disc_res.append(discrete_ccjt.query([d_target], disc_evidence))
#         ccbnet_res.append(ccbnet_model.query([d_target], disc_evidence))
#         disc_msgs += discrete_ccjt.last_nr_comm_vals
#         ccbnet_msgs += ccbnet_model.last_nr_comm_vals
        
#         c_disc_res.append(discrete_ccjt.query([c_target], disc_evidence))
#         c_ccbnet_res.append(ccbnet_model.query([c_target], disc_evidence))
#         c_disc_msgs += discrete_ccjt.last_nr_comm_vals
#         c_ccbnet_msgs += ccbnet_model.last_nr_comm_vals
        
#         discrete_mean = 0
#         nan = False
#         for state_comb in product(*c_disc_res[-1].state_names.values()):
#             lo, hi = state_comb[0][1:-1].split(',')
#             lo = float(lo)
#             hi = float(hi)
#             name_to_state = dict(zip(c_disc_res[-1].state_names.keys(), state_comb))
#             val = float(c_disc_res[-1].get_value(**name_to_state))
#             if math.isnan(val) or math.isnan(c_ref_res[n]):
#                 nan = True
#                 break
#             discrete_mean += val * ((lo + hi) / 2) 
#         if not nan:
#             dccjt_mse.append(abs(discrete_mean - c_ref_res[n]) ** 2)

#         discrete_mean = 0
#         nan = False
#         for state_comb in product(*c_ccbnet_res[-1].state_names.values()):
#             lo, hi = state_comb[0][1:-1].split(',')
#             lo = float(lo)
#             hi = float(hi)
#             name_to_state = dict(zip(c_ccbnet_res[-1].state_names.keys(), state_comb))
#             val = float(c_ccbnet_res[-1].get_value(**name_to_state))
#             if math.isnan(val) or math.isnan(c_ref_res[n]):
#                 nan = True
#                 break
#             discrete_mean += val * ((lo + hi) / 2) 
#         if not nan:
#             dccbnet_mse.append(abs(discrete_mean - c_ref_res[n]) ** 2)
    
    
        
    print('Hybrid CCJT MSE: ' + str(sum(ccjt_mses) / len(ccjt_mses)))
    # print('D-CCJT MSE: ' + str(sum(dccjt_mse) / len(dccjt_mse)))
    # print('CCBNet MSE: ' + str(sum(dccbnet_mse) / len(dccbnet_mse)))
    h_acc, nans = _calc_brier(ref_res, ccjt_res)
    print('Hybrid Brier score: ' + str(h_acc))
    print('Hybrid AvgCommVals: ' + str(hybrid_msgs / N_SAMPLES))
    
#     acc, nans = _calc_brier(ref_res, disc_res)
#     print('Delta-CCJT Brier score: ' + str(acc))
#     print('Delta-CCJT AvgCommVals: ' + str(disc_msgs / N_SAMPLES))
    
#     acc, nans = _calc_brier(ref_res, ccbnet_res)
#     print('CCBNet Brier score: ' + str(acc))
#     print('CCBNet AvgCommVals: ' + str(ccbnet_msgs / N_SAMPLES))
        

def retrieve_samples(n_samples, evidences_vars_f, evidences_vals_f, c_target_vars_f, c_target_vals_f, d_target_vars_f, d_target_vals_f): 
    evidences = []
    targets = []
    
    ev_vars = json.load(open(evidences_vars_f))
    ev_vals = json.load(open(evidences_vals_f))
    
    d_tg_vars = json.load(open(d_target_vars_f))
    d_tg_vals = json.load(open(d_target_vals_f))
    
    c_tg_vars = json.load(open(c_target_vars_f))
    c_tg_vals = json.load(open(c_target_vals_f))
    
    idx = 0
    for n in range(n_samples):
        ev = {}
        for i in range(N_EVIDENCE):
            e_idx = n*N_EVIDENCE + i
            if ev_vars['value'][e_idx] in state_names:
                ev[ev_vars['value'][e_idx]] = state_names[ev_vars['value'][e_idx]][ev_vals['value'][e_idx] - 1]
            else:
                ev[ev_vars['value'][e_idx]] = ev_vals['value'][e_idx]
            
        evidences.append(ev)
        
        tg = []
        d_tg = d_tg_vars['value'][n]
        values = [ [d_tg_vals['value'][i]] for i in range(idx,idx+len(state_names[d_tg])) ]
        idx += len(state_names[d_tg])
        
        cpd = TabularCPD(
            d_tg,
            len(state_names[d_tg]),
            values,
            state_names={d_tg: state_names[d_tg]}
        )

        d_var = {d_tg: cpd }
        c_var = {c_tg_vars['value'][n]: c_tg_vals['value'][n]}
        
        tg.append(d_var)
        tg.append(c_var)
        targets.append(tg)
        
    print(targets[0])
    print(evidences)
    print("+++++++++++++")
    return evidences, targets
        

# ref_model = HybridCLGBayesianNetwork()
# ref_model.parse_from_json('hybrid-models/' + DATASET + '.json')
print('parsed main net')
hybrid_nets = []
discrete_nets = []
for i in range(1, N_PARTIES+1):
    hybrid_nets.append(HybridCLGBayesianNetwork())
    hybrid_nets[-1].parse_from_json("hybrid-models/" + str(N_PARTIES) + "-parties/" + str(OVERLAP) + 'ov/' + DATASET + "-p" + str(i) + ".json")
    print('parsed hybrid net')
    # discrete_nets.append(discrete_from_file("discretized-models/" + str(N_PARTIES) + "-parties/" + str(OVERLAP) + 'ov/' + DATASET + "-p" + str(i) + "-" + str(BREAKS) + ".json", debug=False))
    print('parsed discrete net')

dfc = DiscFactCfg(False, np.float64)
veh = MinWeightVEH()

# print('combine jt')
# discrete_model = combine_jt(discrete_nets, [1.0 / N_PARTIES for _ in range(N_PARTIES)], True, dfc, veh)
discrete_model = None

# print('combine ccbnet')
# ccbnet_model = combine(discrete_nets, [1.0 / N_PARTIES for _ in range(N_PARTIES)], True, dfc, veh)
ccbnet_model = None

# overlap = [v for v in bn[0].nodes & bn[1].nodes]
# print(target_variables)
# target_variables = ["A"]
# party_vars = [net.nodes for net in hybrid_nets]

evidences, targets = retrieve_samples(
    N_SAMPLES,
    "sample-queries/" + DATASET + "-evidence-vars.json",
    "sample-queries/" + DATASET + "-evidence-vals.json",
    "sample-queries/" + DATASET + "-target-c-vars.json",
    "sample-queries/" + DATASET + "-target-c-vals.json",
    "sample-queries/" + DATASET + "-target-d-vars.json",
    "sample-queries/" + DATASET + "-target-d-vals.json"
)

print('combining hybrid')
hybrid_ccjt = mehra_combine_hybrid_jt(
    hybrid_nets,
    [1.0 / N_PARTIES for _ in range(N_PARTIES)],
    False,
    DiscFactCfg(False, np.float64),
    MinWeightVEH()
)
print('experimenting...')
experiment(
    hybrid_ccjt,
    discrete_model,
    ccbnet_model,
    evidences,
    targets
)
