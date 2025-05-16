import pyagrum.clg as gclg
from pyagrum import JunctionTreeGenerator

import HybridCLGBayesianNetwork

import itertools
from collections import defaultdict
from collections.abc import Collection
from operator import attrgetter
from typing import cast

import networkx as nx
import numpy as np
import numpy.typing as npt
# import private_set_intersection.python as psi
import tenseal as ts
from disc_fact import DiscFact, DiscFactCfg
from model import Model
from pgmpy.factors.discrete import DiscreteFactor, TabularCPD
from pgmpy.models import BayesianNetwork
from var_elim_heurs import VarElimHeur

import math
import ast

REVEAL_INTERSECTION = True
FPR = 0.0
# DS = psi.DataStructure.RAW
PMD_TO_MAX_CM_BITS = {1024: 27, 2048: 54, 4096: 109, 8192: 218, 16384: 438, 32768: 881}
HE_DEC_BITS = 40
MIN_VAL = 0.1

class MehraHybridJTParty(Model):
    
    def __init__(
        self, identifier: int, local_bn: HybridCLGBayesianNetwork, weight: float, split_ov: bool,
        dfc: DiscFactCfg, veh: VarElimHeur
    ) -> None:
        super().__init__(dfc, veh)
        self.identifier = identifier
        self.local_bn = local_bn
        self.weight = weight
        self.split_ov = split_ov
        self.node_to_cpd: dict[str, TabularCPD] = {
            cpd.variable: cpd for cpd in cast(list[TabularCPD], local_bn.discrete_net.get_cpds())}
        self.node_to_fact = {
            node: DiscFact.from_cpd(cpd, self.dfc) for node, cpd in self.node_to_cpd.items()}
        self.node_to_nr_states = {n: len(s) for n, s in self.local_bn.discrete_net.states.items()}
        self.peers: list[MehraHybridJTParty] = []
        self.node_to_neighbors: dict[str, list[MehraHybridJTParty]] = defaultdict(list)
        self.solved_overlaps: set[str] = set()
        self.rand_gen = np.random.default_rng(seed=self.identifier)
        self.no_marg_nodes: list[str] = []
        self.values: dict[str, npt.NDArray[np.float64]] = {}
        self.cont_node_to_neighbors = {}

        self.norm_factors_map = {}

        self.column_sums: dict[str, list[float]] = {}
        self.node_to_states:dict[str, list[str]] = {}
        for node in self.local_bn.discrete_net:
            self.node_to_states.update(self._get_node_to_states([node], [self]))
        
        self.node_to_norm_cpd: dict[str, TabularCPD] = {}
        self.node_to_norm_fact: dict[str, DiscFact] = {}

                
    def distributed_strong_marginalization(self, evidence: dict[str, float]) -> DiscreteFactor:
        '''
        Performs collaborative continuous inference as explained in the paper.
        Given evidences of continuous variable, finds strong marginals of threshold variables (i.e., discrete variables with continuous children).
        '''
        self.values = {}
        for party in self.peers:
            party.values = {}
            
        for state_comb in self.super_state_comb:
            # print(state_comb)
            # sc = ast.literal_eval(state_comb)
            # if len(sc.keys()) != len(self.local_bn.threshold_vars):
            #     # del state_comb[sc]
            #     continue
            
            # local_cont_bn = self.local_bn.cont_nets[state_comb]
            # self.ie = gclg.CLGVariableElimination(local_cont_bn)
            # for party in self.peers:
            #     party.ie = gclg.CLGVariableElimination(party.local_bn.cont_nets[state_comb])
            overlap_vars = set(self.cont_node_to_neighbors)

            # party_evidence = {var: evidence[var] for var in set(evidence) & set(local_cont_bn.names())}
            # self.ie.updateEvidence(party_evidence)
            overlap_evidence = {}

            for var in (overlap_vars - set(evidence)):
                # self.last_nr_comm_vals += len(self.peers)
                # mean = self.weight * self.ie.posterior(var).mu()
                mean = 0
                for party in self.parties:
                    party_mean = 0
                    # print("========")
                    # print(party.identifier)
                    # print(party.local_bn.cont_nets.keys())
                    
                    for p_state_comb in party.super_state_comb[state_comb]:
                        # print(p_state_comb)
                        party_cont_bn = party.local_bn.cont_nets[p_state_comb]
                        party_ie = gclg.CLGVariableElimination(party_cont_bn)

                        party_evidence = {var: evidence[var] for var in set(evidence) & set(party_cont_bn.names())}
                        party_ie.updateEvidence(party_evidence)
                        party_mean += party_ie.posterior(var).mu() / len(party.super_state_comb[state_comb])
                    
                    # party_remote_posterior = party_ie.canonicalPosterior(list(overlap_vars - set(evidence)))
                    self.last_nr_comm_vals += len(party.peers)
                    mean += party.weight * party_mean
                
                overlap_evidence[var] = mean
            
            for party in self.parties:
                for p_state_comb in party.super_state_comb[state_comb]:
                    party_cont_bn = party.local_bn.cont_nets[p_state_comb]
                    party_ie = gclg.CLGVariableElimination(party_cont_bn)
                    party_ie.updateEvidence(overlap_evidence)
                    # party.ie.updateEvidence({var: evidence[var] for var in set(evidence) & set(party.local_bn.cont_nets[state_comb].names())})
                    val = max(math.exp(party_ie.canonicalPosterior([], normalized=False)._g), 0.0001)
                    if p_state_comb not in party.values:
                        party.values[p_state_comb] = 0
                    party.values[p_state_comb] += val / len( party.super_state_comb[state_comb] )
            
        for party in self.parties:
            cardinality = [ len(party.node_to_states[node]) for node in party.local_bn.threshold_vars ]
            state_names = { node: party.node_to_states[node] for node in party.local_bn.threshold_vars }
            
            party.vals = []
            
            for state_comb in party.local_bn.cont_nets:
                if state_comb in party.values:
                    # print(state_comb)
                    party.vals.append( party.values[state_comb] )
                else:
                    print("==========")
                    print(party.identifier)
                    print(party.super_state_comb)
                    print(state_comb)
                    print(party.values)
                    print(evidence)
                    print("----------")
                    party.vals.append( 0.0 )
            
            # print(party.values)
            # print(party.vals)
            party.threshold_belief = DiscreteFactor(
                party.local_bn.threshold_vars,
                cardinality,
                party.vals,
                state_names
            )
            # print(party.threshold_belief)
            
    def discrete_federated_query(self, evidence: dict[str, str], target):
        '''
        Performs discrete collaborative inference as described in the paper.
        Given evidences on discrete variables, we find strong marginals of discrete variables.
        '''
        overlap_vars = set(self.node_to_neighbors) & set(self.local_bn.nodes)

        # Querying party inserts evidence into remote clique potential
        remote_facts = [
            cast(
                DiscreteFactor,
                self.node_to_norm_fact[node].reduce(
                    [(var, evidence[var]) for var in self.node_to_norm_fact[node].variables if var in evidence],
                    inplace=False,
                    show_warnings=False
                )
            )
            for node in self.node_to_norm_fact if node in overlap_vars
        ]

        for party in self.peers:
            # Every other party inserts evidence into remote clique potential
            party_remote_facts = [
                cast(
                    DiscreteFactor,
                    party.node_to_fact[node].reduce(
                        [(var, evidence[var]) for var in party.node_to_fact[node].variables if var in evidence],
                        inplace=False,
                        show_warnings=False
                    )
                )
                for node in party.node_to_neighbors if node in overlap_vars
            ]

            # Every other party inserts evidence into local clique potential
            party_local_facts = [
                cast(
                    DiscreteFactor,
                    party.node_to_fact[node].reduce(
                        [(var, evidence[var]) for var in party.node_to_fact[node].variables if var in evidence],
                        inplace=False,
                        show_warnings=False
                    )
                )
                for node in party.node_to_fact if not node in overlap_vars
            ]
            
            
            party.threshold_belief = [
                cast(
                    DiscreteFactor,
                    party.threshold_belief.reduce(
                        [(var, evidence[var]) for var in party.threshold_belief.variables if var in evidence],
                        inplace=False,
                        show_warnings=False
                    )
                )
            ]
            
            party_remote_facts.extend(party_local_facts)
            party_remote_facts.extend(party.threshold_belief)
            
            nodes_to_marg: set[str] = set()
            node_to_nr_states: dict[str, int] = {}

            for fact in party_remote_facts:
                # if len(fact.cardinality) == 1:
                #     fact.cardinality = np.ones(int(math.log(fact.cardinality[0], 3)), dtype=np.int8) * 3
                #     fact.values = fact.values.reshape(fact.cardinality)
                nodes_to_marg.update(fact.variables)
                node_to_nr_states.update((n, len(s)) for n, s in fact.state_names.items())

            # Do NOT marginalize variables in the overlap and target variables

            nodes_to_marg.difference_update(overlap_vars)
            nodes_to_marg.difference_update(set(target))
            
            res = party.var_elim(party_remote_facts, nodes_to_marg, node_to_nr_states, True)
            
            # print(len(res))
            # for i in res:
            #     print(i)
            
            # Count number of communicated values (message size)
            self.last_nr_comm_vals += sum(f.values.size for f in res)

            # The querying party receives the message
            remote_facts.extend(res)

        local_facts = [
            cast(
                DiscreteFactor,
                self.node_to_fact[node].reduce(
                    [(var, evidence[var]) for var in self.node_to_fact[node].variables if var in evidence],
                    inplace=False,
                    show_warnings=False
                )
            )
            for node in self.node_to_fact if not node in overlap_vars
        ]
        
        local_facts.extend(remote_facts)
        local_facts.extend([self.threshold_belief])

        # Local inference preprox
        # Gather variables present in intermediary factors and their state counts
        nodes_to_marg: set[str] = set()
        node_to_nr_states: dict[str, int] = {}

        for fact in local_facts:
            node_to_nr_states.update((n, len(s)) for n, s in fact.state_names.items())
        
        # Do NOT marginalize target variables
        return local_facts
    
    def query(self, evidence: dict[str, str], target: str):
        '''
        Main function of the collaborative hybrid query.
        Inference starts here. The party instance running this query will leverage parties evidences to find the posterior probability of a target variable
        '''
        self.last_nr_comm_vals = 0
        
        cont_evidence = {var: evidence[var] for var in self.local_bn.is_node_continuous if self.local_bn.is_node_continuous[var] and var in evidence}
        for party in self.peers:
            for var in evidence:
                if var in party.local_bn.is_node_continuous and party.local_bn.is_node_continuous[var]:
                    cont_evidence[var] = evidence[var]
                
        discrete_threshold = self.distributed_strong_marginalization(cont_evidence)
        discrete_evidence = {var: evidence[var] for var in evidence if not var in cont_evidence}        
        local_discrete_clique = self.discrete_federated_query(discrete_evidence, [target])
        is_node_continuous = False
        if target in self.local_bn.is_node_continuous:
            is_node_continuous = self.local_bn.is_node_continuous[target]
        
        for party in self.peers:
            if is_node_continuous:
                break
            if target in party.local_bn.is_node_continuous:
                is_node_continuous = party.local_bn.is_node_continuous[target]
                break
            
        if not is_node_continuous:
            # If target is discrete we don't need to do weak marginalization
            nodes_to_marg: set[str] = set()
            node_to_nr_states: dict[str, int] = {}

            for fact in local_discrete_clique:
                nodes_to_marg.update(fact.variables)
                node_to_nr_states.update((n, len(s)) for n, s in fact.state_names.items())

            # Do NOT marginalize target variables
            # print(nodes_to_marg)
            nodes_to_marg.difference_update({target})
            # return local_discrete_clique[0]
            # print(nodes_to_marg)
            # print("OEHHHH======")
            tmp = self.var_elim(local_discrete_clique, nodes_to_marg, node_to_nr_states)
            # print(tmp)
            return tmp
        else:                
            # If target variable is continuous we propagate belief and do weak marginalization
            nodes_to_marg: set[str] = set()
            node_to_nr_states: dict[str, int] = {}

            for fact in local_discrete_clique:
                nodes_to_marg.update(fact.variables)
                node_to_nr_states.update((n, len(s)) for n, s in fact.state_names.items())

            # Do NOT marginalize target variables
            nodes_to_marg.difference_update(self.local_bn.threshold_vars)
            self.local_bn.threshold_belief = self.var_elim(local_discrete_clique, nodes_to_marg, node_to_nr_states)
            
            self.local_bn.threshold_belief.reduce(
                [(var, evidence[var]) for var in (set(evidence) & set(self.local_bn.threshold_belief.variables)) - set(self.local_bn.nodes)]
            )
            # print(evidence)
            # evidence = { var: evidence[var] for var in evidence if var in self.local_bn.nodes}
            return self.local_bn.weak_marginalization(evidence, target)
        
    def as_dig(self) -> nx.DiGraph:
        # Returns the directed graph that would result from putting all parties together
        dig = nx.DiGraph()

        for party in [cast(MehraHybridJTParty, self), *self.peers]:
            dig.add_edges_from(
                [(p, n) for n, f in party.node_to_cpd.items() for p in f.get_evidence()])

        return dig
                
    def add_peers(self, parties: list['MehraHybridJTParty']) -> None:
        '''
        Add a peer ot the list of peeers
        '''
        # Ensures multiple peers with the same identifier can no exists
        self.peers.extend(p for p in parties if p.identifier != self.identifier)
        # Sorts peers based on identifier, only for easier inspection
        self.peers = sorted(set(self.peers), key=attrgetter("identifier"))
        self.parties = [p for p in self.peers]
        self.parties.append(self)

    def combine(self) -> None:
        '''
        Combine the overlaps (i.e., find common variables and resolve alignment)
        '''
        for party in cast(MehraHybridJTParty, self), *self.peers:
            party.find_overlaps()

        for party in cast(MehraHybridJTParty, self), *self.peers:
            party.solve_overlaps()
        
        # solved_hybrid_expansion = []
        # for party in cast(MehraHybridJTParty, self), *self.peers:
        #     party.expand_hybrid_factor(solved_hybrid_expansion)
        for party in cast(MehraHybridJTParty, self), *self.peers:
            party.threshold_overlap = set(party.node_to_neighbors).intersection(set(party.local_bn.threshold_vars))
            print(party.threshold_overlap)
            party.super_state_comb = {}
            for state_comb in party.local_bn.cont_nets:
                sc = ast.literal_eval(state_comb)
                sub_sc = {var: sc[var] for var in sc if var in party.threshold_overlap}
                
                sub_sc = repr(sub_sc)
                if sub_sc not in party.super_state_comb:
                    party.super_state_comb[sub_sc] = []
                party.super_state_comb[sub_sc].append(state_comb)
            print(party.super_state_comb.keys())
            
    def find_overlaps(self) -> None:
        own_nodes = set(self.local_bn.discrete_net.nodes)
        own_cont_nodes = set([ node for node in self.local_bn.nodes if self.local_bn.is_node_continuous[node] ])
        
        for party in self.peers:
            # Avoids running intersections between a pair of parties twice
            if party.identifier < self.identifier:
                continue

            party_nodes = set(party.local_bn.nodes)
            party_cont_nodes = set([ node for node in party.local_bn.nodes if party.local_bn.is_node_continuous[node] ])

            intersect = list(own_nodes & party_nodes)   
            cont_intersect = list(own_cont_nodes & party_cont_nodes)
            
            for node in cont_intersect:
                if not node in self.cont_node_to_neighbors:
                    self.cont_node_to_neighbors[node] = []
                if not node in party.cont_node_to_neighbors:
                    party.cont_node_to_neighbors[node] = []
                
                self.cont_node_to_neighbors[node].append(party)
                party.cont_node_to_neighbors[node].append(self)
            
            self.update_overlaps(party, intersect)
            party.update_overlaps(self, intersect)

        # After finding all overlaps for a party, they are sorted, only for easier inspection
        self.node_to_neighbors = {
            node: sorted(set(neighbors), key=lambda x: x.identifier)
            for node, neighbors in self.node_to_neighbors.items()
        }
        

    def update_overlaps(self, party: 'MehraHybridJTParty', intersect: list[str]) -> None:
        for node in intersect:
            self.node_to_neighbors[node].append(party)

    def solve_overlaps(self) -> None:
        '''
        Runs CABN protocol
        '''
        for node in self.node_to_neighbors:
            # Skip already solved overlaps
            if node in self.solved_overlaps:
                continue
            # print('solving ' + str(node))
            neighbors = self.node_to_neighbors[node]
            overlap_parties: list[MehraHybridJTParty] = [self, *neighbors]
            parents_union = self._get_parents_union(node, overlap_parties)
            nr_parties = len(overlap_parties)
            weight_sum = sum(p.weight for p in overlap_parties)
            # Get the states for all nodes involved in overlap from participating parties
            node_to_states = self._get_node_to_states([node, *parents_union], overlap_parties)
            # Set up homomorphic encryption
            context = None
            # context = self._gen_context(nr_parties, len(node_to_states[node]))
            # MehraHybridJTParty that initiated overlap solving calculates its updated CPD values
            self.set_vals_ret_enc(node, weight_sum, node_to_states, context)
            # Other overlap parties calcuate values for their updated CPDs
            # The encrypted transposed results are sent to the initiator
            enc_cols_parties = [
                party.set_vals_ret_enc(node, weight_sum, node_to_states, context)
                for party in neighbors
            ]
            # Initiator calculates normalization values for the columns
            self.column_sums[node] = self._calc_col_inner_prods(enc_cols_parties, nr_parties, node)
            # print('solving overlap...')
            for party in overlap_parties:
                party.node_to_states.update(node_to_states)
                # Parties form their local CPD object
                cpd, norm_cpd = party.get_combined_cpd(node, self.column_sums[node], parents_union, node_to_states)
                # Parties update their state after solving the overlap
                party.mark_overlap_solved(node, node_to_states, cpd)

                ###
                ### Keeps track of normalization at inference time
                ###
                party.node_to_norm_cpd[norm_cpd.variable] = norm_cpd
                party.node_to_norm_fact[norm_cpd.variable] = DiscFact.from_cpd(norm_cpd, self.dfc)
                party.node_to_nr_states.update((n, len(s)) for n, s in norm_cpd.state_names.items())
        
        # Sorting the nodes that should not be marginalized is only done for easier inspection
        self.no_marg_nodes = sorted(set(self.no_marg_nodes))

    def expand_hybrid_factor(self, solved_hybrid_expansion):
        ###
        ### Align hybrid factors across parties
        ###
        
        # print(self.local_bn.threshold_vars)
        self.global_threshold_vars = list(self.local_bn.threshold_vars)
        # node_states = [list(self.node_to_states[var]) for var in self.local_bn.threshold_vars]
        for party in self.peers:
            if party in solved_hybrid_expansion:
                continue

            # print(node_states)
            party_private_vars = set(party.local_bn.threshold_vars) - set(self.local_bn.threshold_vars)
            # print("#########")
            # print(party_private_vars)
            
            for var in party_private_vars:
                self.node_to_states[var] = party.node_to_states[var]
                # print(var)
            for var in set(self.local_bn.threshold_vars) - set(party.local_bn.threshold_vars):
                party.node_to_states[var] = self.node_to_states[var]
            # node_states.extend([list(party.node_to_states[var]) for var in party_private_vars])

            
            self.global_threshold_vars.extend(list(party_private_vars))
            
            self.global_threshold_vars = sorted(self.global_threshold_vars)
            node_states = [list(self.node_to_states[var]) for var in self.global_threshold_vars]

            
            combinations = list(itertools.product(*node_states))   
            state_combinations = [dict(zip(self.global_threshold_vars, combination)) for combination in combinations ]
        
            for state_comb in state_combinations:
                self_sub_state_comb = {var: state_comb[var] for var in self.local_bn.threshold_vars}
                party_sub_state_comb = {var: state_comb[var] for var in party.local_bn.threshold_vars}
                
#                 print("+++++")
#                 print(self.local_bn.threshold_vars)
#                 print(self_sub_state_comb)
                
#                 print(state_comb)
#                 print(party_sub_state_comb)
                
                self.local_bn.cont_nets[repr(state_comb)] = self.local_bn.cont_nets[repr(self_sub_state_comb)]
                party.local_bn.cont_nets[repr(state_comb)] = party.local_bn.cont_nets[repr(party_sub_state_comb)]
            
            for var in party.local_bn.threshold_vars:
                if var not in self.local_bn.threshold_vars:
                    self.local_bn.threshold_vars.append(var)
                    
            self.local_bn.threshold_vars = sorted(self.local_bn.threshold_vars)
            
            for var in self.local_bn.threshold_vars:
                if var not in party.local_bn.threshold_vars:
                    party.local_bn.threshold_vars.append(var)
                    
            party.local_bn.threshold_vars = sorted(party.local_bn.threshold_vars)
            
            # print(sorted(party.local_bn.threshold_vars))
            
            
            
            solved_hybrid_expansion.append(party)
        # print('done')

    def _get_parents_union(self, node: str, parties: list['MehraHybridJTParty']) -> list[str]:
        # Get the union of all parents across parties for the node
        # Sorting is not strictly required
        # However, other implementation parts assume order is the same for all parties
        return sorted(set().union(*[party.local_bn.discrete_net.get_parents(node) for party in parties]))

    def _get_node_to_states(
            self, nodes: list[str], parties: list['MehraHybridJTParty']) -> dict[str, list[str]]:
        node_to_val_dict: dict[str, dict[str, None]] = {node: {} for node in nodes}

        # Build a list of states for all nodes in the overlap
        for party in parties:
            for node in nodes:
                if node not in party.local_bn.discrete_net.states:
                    continue
                node_to_val_dict[node].update(dict.fromkeys(party.local_bn.discrete_net.states[node], None))

        return {node: list(values_dict) for node, values_dict in node_to_val_dict.items()}

    def _gen_context(self, nr_parties: int, nr_states: int) -> ts.Context:
        # Select a list of bit sizes for primes used during the computation knowing that
        # The outer (first and last) elements must be equal
        # The inner (other) elements must be equal
        # The number of inner elements is that of the max consecutive multplications
        # Result precision (bits) before decimal point is outer - inner
        # Result precision after decimal point is 2 * inner - outer
        # For calculating normalization values the following also holds
        # The number of parties gives the number of consecutive multiplications
        # All input CPD entries are <1
        # Consequently, the maximum normalization value is the number of states
        aux = nr_states.bit_length()
        inner_bits = HE_DEC_BITS + aux
        outer_bits = inner_bits + aux
        cmb_sizes = [outer_bits, *([inner_bits] * nr_parties), outer_bits]
        # The sum of the list elements gives the coefficient modulus bit count
        cm_bits = sum(cmb_sizes)
        pm_degree = 0
        # Find the smallest fitting polynomial modulus
        # Specifically its max coefficient modulus bit count should be greater than the current one
        for pmd, max_cm_bits in PMD_TO_MAX_CM_BITS.items():
            if cm_bits < max_cm_bits:
                pm_degree = pmd
                break
        context = ts.context(ts.SCHEME_TYPE.CKKS,
                             poly_modulus_degree=pm_degree, coeff_mod_bit_sizes=cmb_sizes)
        context.generate_galois_keys()
        # Multiplication scale should be 2 raised to the power of the inner bit count
        context.global_scale = 2**inner_bits
        return context

    def set_vals_ret_enc(
            self, node: str, weight_sum: float,
            node_to_states: dict[str, list[str]],
            context: ts.Context | None) -> list[ts.CKKSVector | npt.NDArray[np.float64]]:
        # Expand CPD shape to accomodate additional parents by repeating values
        values = self._get_expanded_values(node, node_to_states)
        # Partially apply geometric mean
        values **= self.weight / weight_sum
        # Transpose into columns and store in temporary variable
        self.values[node] = values.transpose()
        # Encrypt before returning if homomorphic encryption is set up
        return [ts.ckks_vector(context, col) if context else col for col in self.values[node]]

    def _calc_col_inner_prods(
            self, enc_cols_parties: list[list[ts.CKKSVector | npt.NDArray[np.float64]]],
            nr_parties: int, node: str) -> list[float]:
        col_ips: list[float] = []

        # Iterate through columns
        for col_ind, own_col in enumerate(self.values[node]):
            res = own_col.tolist()
            # Multiply the corresponding party columns element-wise
            for party in enc_cols_parties:
                res *= party[col_ind]
            # Decrypt after summing vector entries if dealing with encrypted data
            if isinstance(res, ts.CKKSVector):
                res_dec, *_ = cast(list[float], res.sum().decrypt())
            # If data is unencrypted, merely sum vector entries
            else:
                res_dec = res.sum()
            # Raise normalization value to the root of the number of parties
            # Allows parties to all apply it directly
            col_ips.append(res_dec)

        return col_ips

    def get_combined_cpd(
            self, node: str, column_sums: list[float],
            parents_union: list[str], node_to_states: dict[str, list[str]]) -> tuple[TabularCPD, TabularCPD]:
        
        # Apply normalization values to columns and transpose back from columns
        values = self.values[node].transpose()
        norm_values = np.array([v / column_sums[i] for i, v in enumerate(self.values[node])]).transpose()
        
        cpd = TabularCPD(
            variable=node,
            variable_card=len(node_to_states[node]),
            values=values,
            evidence=parents_union,
            evidence_card=[len(node_to_states[p]) for p in parents_union],
            state_names=node_to_states
        )

        norm_cpd = TabularCPD(
            variable=node,
            variable_card=len(node_to_states[node]),
            values=norm_values,
            evidence=parents_union,
            evidence_card=[len(node_to_states[p]) for p in parents_union],
            state_names=node_to_states
        )

        return cpd, norm_cpd
    
    def _get_expanded_values(
            self, node: str, node_to_states: dict[str, list[str]]) -> npt.NDArray[np.float64]:
        factor = cast(TabularCPD, self.local_bn.discrete_net.get_cpds(node)).to_factor()
        values: list[list[float]] = []
        parent_to_states = node_to_states.copy()
        del parent_to_states[node]
        # Get all possible state assignments for parents and child in expanded CPD
        parent_states_combinations = list(itertools.product(*list(parent_to_states.values())))

        # For each CPD row (i.e., child state)
        for node_state in node_to_states[node]:
            col: list[float] = []

            # For each CPD column (i.e., parent asisgnment)
            for parent_states_combination in parent_states_combinations:
                # Get corresponding entry from initial CPD
                # Assumes modeled variables have the same states in other parties
                get_value_dict = {
                    parent: parent_states_combination[i]
                    for i, parent in enumerate(parent_to_states)
                    if parent in factor.variables
                }
                get_value_dict[node] = node_state
                col.append(cast(float, factor.get_value(**get_value_dict)))
            values.append(col)

        return np.array(values)

    def share_values(
            self, vals: npt.NDArray[np.float64], n_shares: int) -> list[npt.NDArray[np.float64]]:
        shares: list[npt.NDArray[np.float64]] = []
        final_share = vals.copy()

        # For all but the last required share
        for _ in range(n_shares - 1):
            # Sample its entries
            share = self.rand_gen.uniform(low=MIN_VAL, high=1.0, size=vals.shape)
            shares.append(share)
            # Update the final share
            final_share /= share

        shares.append(final_share)

        return shares

    def mark_overlap_solved(self, node: str, ov_nodes: Collection[str],
                            cpd: TabularCPD | None) -> None:
        self.solved_overlaps.add(node)
        self.no_marg_nodes.extend(ov_nodes)

        # If storing a CPD, assign its new information to the corresponding node
        if cpd:
            self.node_to_cpd[cpd.variable] = cpd
            self.node_to_fact[cpd.variable] = DiscFact.from_cpd(cpd, self.dfc)
            self.node_to_nr_states.update((n, len(s)) for n, s in cpd.state_names.items())
        # If not storing a CPD, delete its old information for the corresponding node
        else:
            del self.node_to_cpd[node]
            del self.node_to_fact[node]

    def update_dfc(self, dfc: DiscFactCfg) -> None:
        for party in cast(MehraHybridJTParty, self), *self.peers:
            super(MehraHybridJTParty, party).update_dfc(dfc)
            for fact in party.node_to_fact.values():
                fact.set_cfg(dfc)

    def update_veh(self, veh: VarElimHeur) -> None:
        for party in cast(MehraHybridJTParty, self), *self.peers:
            super(MehraHybridJTParty, party).update_veh(veh)


def mehra_combine_hybrid_jt(
    bns: list[HybridCLGBayesianNetwork], weights: list[float], split_ov: bool,
    dfc: DiscFactCfg, veh: VarElimHeur) -> MehraHybridJTParty:
    if len(bns) != len(weights):
        raise ValueError("Length of bayesian network and weight lists should be equal.")
    parties = [MehraHybridJTParty(i, bn, weights[i], split_ov, dfc, veh) for i, bn in enumerate(bns)]

    for party in parties:
        party.add_peers(parties)

    # Take the first party in the list and initiate the inference preparation process (CABN)
    # Any other party could be chosen to initiate the procedure
    next(iter(parties)).combine()

    # Return the party with the lowest identifier
    # Any other party could be returned
    return min(parties, key=lambda x: x.identifier)