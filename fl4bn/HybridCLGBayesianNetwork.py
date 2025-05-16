from pgmpy.models import BayesianNetwork
from pgmpy.factors.discrete.CPD import DiscreteFactor, TabularCPD

import pyagrum as gum
import pyagrum.clg as gclg

from typing import cast

import numpy as np
import itertools
import json
import ast
import math

class HybridCLGBayesianNetwork():
    
    def __init__(self, ebunch=None, latents=set()):
        '''
        Initialization of the Hybrid CLG BN
        '''
        # super(HybridCLGBayesianNetwork, self).__init__(ebunch=ebunch, latents=latents)
        self.is_node_continuous: dict[str, bool] = {}
        self.discrete_net = BayesianNetwork()
        self.cont_nets = {}
        self.threshold_vars = list()
        self.node_to_states: dict[str, list[str]] = {}
        
        self.nodes = set()
        self.avg_weight = 0
        
    def add_disc_node(self, node: str, states: list[str], is_threshold=False):
        '''
        Adds a discrete node to the model.
        Recall that a discrete variable is a threshold variable if it has at least one continuous child
        NOTE: It is not possible to add a discrete node if a continuous node is already present in the model.
        '''
        if len(self.cont_nets) != 0:
            raise('Trying to add a discrete variable but a continuous one is already in the model.')
        self.is_node_continuous[node] = False
        self.discrete_net.add_node(node)
        self.node_to_states[node] = states
        self.nodes.add(node)
        if is_threshold:
            self.threshold_vars.append(node)
            self.threshold_vars = sorted(self.threshold_vars)
            
    def add_cont_node(self, node: str, coefficients: dict[str, float], sd: dict[str, float]):
        '''
        Adds a CLG node to the network.
        coefficients and standard deviation shall be a mapping of [possible threshold state combination -> value]
        '''
        self.nodes.add(node)
        self.is_node_continuous[node] = True
        if len(self.cont_nets) == 0:
            '''
            Initialize CLG sub-networks
            '''
            
            threshold_states = {var: self.node_to_states[var] for var in self.threshold_vars}
            keys = list(threshold_states.keys())
            values = list(threshold_states.values())

            state_combinations = [repr(dict(zip(keys, combination))) for combination in itertools.product(*values)]

            for comb in state_combinations:
                self.cont_nets[comb] = gclg.CLG()
        
        # remaining_combs is used only to verify correctness of the process
        remaining_combs = list(self.cont_nets.keys()) 
        for state_comb in coefficients:
            matching = []
            state_comb_dict = ast.literal_eval(state_comb)
            for key, inner_dict in self.cont_nets.items():
                key_dict = ast.literal_eval(key)
                
                if all(key_dict[k] == v for k, v in state_comb_dict.items()):
                    matching.append(key)
                    
            for sc in matching:
                self.cont_nets[sc].add(gclg.GaussianVariable(node, coefficients[state_comb], sd[state_comb]))
                remaining_combs.remove(sc)
        
        if len(remaining_combs) != 0:
            print(remaining_combs)
        
    def add_cont_edge(self, u: str, v: str, coeff: dict[str, float]):
        '''
        Adds and edge from continuous variableu to continuous variable v. 
        coefficients shall be a mapping of [possible threshold state combination -> value]
        '''
        assert u != v
        for state_comb in coeff:
            matching = []
            state_comb_dict = ast.literal_eval(state_comb)
            for key, inner_dict in self.cont_nets.items():
                key_dict = ast.literal_eval(key)
                if all(key_dict[k] == v for k, v in state_comb_dict.items()):
                    matching.append(key)
                    
            for sc in matching:
                c = coeff[state_comb] if coeff[state_comb] != 0.0 else 0.001
                self.cont_nets[sc].addArc(u, v, c)
                
    def strong_marginalization(self, evidence: dict[str, str], target: set[str], debug: bool=False) -> DiscreteFactor:
        '''
        Finds strong marginals of discrete variables given evidence
        '''
        self.values = []

        for state_comb in self.cont_nets:
            sc = ast.literal_eval(state_comb)
            if len(sc.keys()) != len(self.threshold_vars):
                # del state_comb[sc]
                print("====")
                print(sc.keys())
                print(self.threshold_vars)
                raise('The number of threshold variables in the state combination does not match the number of threshold variables in the network.')
            local_cont_bn = self.cont_nets[state_comb]
            self.ie = gclg.CLGVariableElimination(local_cont_bn)
            cont_evidence = {var: evidence[var] for var in set(evidence) & set(local_cont_bn.names())}
            self.ie.updateEvidence(cont_evidence)
                            
            self.values.append(max(math.exp(self.ie.canonicalPosterior([], normalized=False)._g), 0.0001))
            
        cardinality = [ len(self.node_to_states[node]) for node in self.threshold_vars ]
        state_names = { node: self.node_to_states[node] for node in self.threshold_vars }
        
        ###
        ### Leaky approach to avoid NaN results
        ###
        for idx, val in enumerate(self.values):
            if val == float('NaN') or val == 0.0:
                val = 0.00001
        
        # print(self.values)
        threshold_belief = DiscreteFactor(
            self.threshold_vars,
            cardinality,
            self.values,
            state_names
        )
        
        node_to_cpd: dict[str, TabularCPD] = {
            cpd.variable: cpd for cpd in cast(list[TabularCPD], self.discrete_net.get_cpds())}
        
        node_to_fact: dict[str, DiscreteFactor] = {
            node: cast(DiscreteFactor, cpd) for node, cpd in node_to_cpd.items()}
               
        final_factor = threshold_belief
        for node in node_to_fact:
            fact = node_to_fact[node]
            final_factor *= fact
            
        final_factor.reduce([(var, evidence[var]) for var in evidence if not self.is_node_continuous[var]])
        
        nodes_to_marg = set()
        for fact in [final_factor]:
            nodes_to_marg.update(fact.variables)
        nodes_to_marg = nodes_to_marg - set(self.threshold_vars)
        
        self.threshold_belief = final_factor.marginalize(nodes_to_marg, inplace=False)
        self.threshold_belief.normalize(inplace=True)

        assert set(self.threshold_belief.variables) == (set(self.threshold_vars) - set(evidence.keys()))
        if debug:
            print("++++++++++++++++++++++++++++++++++++")
            print(self.threshold_belief.variables)
        # print the sum of the values in the final factor
        # print(self.threshold_belief)
        
        nodes_to_marg = set()
        for fact in [final_factor]:
            nodes_to_marg.update(fact.variables)
        nodes_to_marg = nodes_to_marg - target
        # print({target})
        
        # print(nodes_to_marg)
        # print(evidence)
        # print(target)
        # print('before')
        final_factor.marginalize(nodes_to_marg, inplace=True)
        final_factor.normalize(inplace=True)
        # print(final_factor)
        # print the sum of the values in the final factor
        # print(sum(final_factor.values))
        # print('after')
        return final_factor
    
    def weak_marginalization(self, evidence, target, debug=False):
        '''
        performs weak marginalization (i.e., computes mean and sd of posterior of continuous variable target)
        '''
        mean = 0
        # print(self.threshold_belief)
        weight_sum = 0
        
        for sc in self.cont_nets:
            # if not "A" in evidence:
            #     weight_sum = 1
            #     break
            
            state_comb = ast.literal_eval(sc)

            # skip if the state combination does not match the evidence
            if any([state_comb[var] != evidence[var] for var in evidence if var in state_comb]):
                continue
            if debug:
                print(state_comb)
            thresh_state_comb = {var: state_comb[var] for var in state_comb if var in self.threshold_belief.variables}

            try:
                weight = self.threshold_belief.get_value(**thresh_state_comb)
            except:
                raise('The state combination does not match the evidence.')
                if debug:
                    print("====")
                    print(self.threshold_belief.variables)
                    print(thresh_state_comb)
                    print(evidence)
                for ev_var in evidence:
                    if ev_var in self.threshold_vars:
                        thresh_state_comb[ev_var] = evidence[ev_var]
                if debug:
                    print(thresh_state_comb)
                    print("+++++")
                # weight = self.threshold_belief.get_value(**thresh_state_comb)
                continue
            
            # for var in evidence:
            #     if var in self.nodes:
            #         state_comb[var] = evidence
            
            # state_comb = repr(state_comb)
            ie = gclg.CLGVariableElimination(self.cont_nets[sc])
            weight_sum += weight
            mean += weight * ie.posterior(target).mu()

        self.avg_weight += weight_sum
            
        if weight_sum != 1.0:
            mean /= weight_sum
        return mean
       
    
    def parse_from_json(self, filepath: str):
        '''
        Parses a Hybrid CLG network from a JSON.
        '''
        data = json.load(open(filepath))

        parents = {}
        
        ### split discrete and continuous domain
        
        disc_data = []
        cont_data = {}
                
        for var in data:
            if 'cpd' in data[var]:
                disc_data.append(var)
            else:
                cont_data[var] = data[var]
        disc_data = sorted(disc_data)
        print(disc_data)
        ### parse discrete domain of the network
        
        for var in disc_data:
            self.discrete_net.add_node(var)
            parents[var] = []

        for var in disc_data:
            for idx, parent in enumerate(data[var]['parents']):
                parents[var].append(parent)
                self.discrete_net.add_edge(parent, var)

        for var in disc_data:
            print(var)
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
                        cpd_table[idx][jdx] = np.float64(0.001)

            cpd_table = np.array(cpd_table, dtype=np.float64)
            for idx, row in enumerate(cpd_table):
                for jdx, el in enumerate(row): 
                    cpd_table[idx][jdx] = np.float64(el)

            var_cpd = TabularCPD(
                var,
                variable_card,
                cpd_table,
                evidence=parents[var],
                evidence_card=evidence_card,
                state_names=states
            )

            self.discrete_net.add_cpds(var_cpd)
            self.add_disc_node(var, states[var])
            
        ### parse continuous domain
        for var in cont_data:
            if 'dparents' in data[var]:
                for d_par in data[var]['dparents']:
                    if d_par not in self.threshold_vars:
                        self.threshold_vars.append(d_par)
                        self.threshold_vars = sorted(self.threshold_vars)
                        
        ### initialize clg networks
        threshold_states = {var: self.node_to_states[var] for var in self.threshold_vars}
        keys = list(threshold_states.keys())
        values = list(threshold_states.values())

        state_combinations = [repr(dict(zip(keys, combination))) for combination in itertools.product(*values)]

        for comb in state_combinations:
            self.cont_nets[comb] = gclg.CLG()
        
        for var in cont_data:

            coeffs = {}
            sds = {}
            if 'dparents' in data[var]:
                for idx in range(len(data[var]['sd'])):
                    state_comb = {}
                    tmp_idx = idx
                    for dp_idx, dp in enumerate(data[var]['dparents']):
                        state_idx = tmp_idx % len(data[var]['dlevels'][dp_idx])
                        state_comb[dp] = data[var]['dlevels'][dp_idx][state_idx]
                        tmp_idx = int(tmp_idx / len(data[var]['dlevels'][dp_idx]))

                    coeffs[repr(state_comb)] = data[var]['coeff'][idx][0]
                    sds[repr(state_comb)] = data[var]['sd'][idx]
                self.add_cont_node(var, coeffs, sds)
            else:
                for sc in self.cont_nets:
                    coeffs[sc] = data[var]['coeff'][0]
                    sds[sc] = data[var]['coeff'][0]
                self.add_cont_node(var, coeffs, sds)

        for var in cont_data:
            for par_idx, parent in enumerate(data[var]['gparents']):
                coeffs = {}
                if 'dparents' in data[var]:
                    for idx in range(len(data[var]['sd'])):
                        state_comb = {}
                        tmp_idx = idx
                        for dp_idx, dp in enumerate(data[var]['dparents']):
                            state_idx = tmp_idx % len(data[var]['dlevels'][dp_idx])
                            state_comb[dp] = data[var]['dlevels'][dp_idx][state_idx]
                            tmp_idx = int(tmp_idx / len(data[var]['dlevels'][dp_idx]))

                        coeffs[repr(state_comb)] = data[var]['coeff'][idx][par_idx+1]
                    self.add_cont_edge(parent, var, coeffs)
                else:
                    for sc in self.cont_nets:
                        coeffs[sc] = data[var]['coeff'][par_idx+1]
                    self.add_cont_edge(parent, var, coeffs)

                
