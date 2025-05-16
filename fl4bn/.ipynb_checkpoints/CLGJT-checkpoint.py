import pyagrum.clg as gclg
from pyagrum import JunctionTreeGenerator

from typing import cast
import numpy as np

class CLGJT():
    '''
    Junction Tree implementation for (continuous) CLG BNs
    '''
    def __init__(self, identifier, local_bn, weights):
        self.identifier = identifier
        self.local_bn = local_bn
        self.weights = weights
        self.peers = []
        self.ie = gclg.CLGVariableElimination(local_bn)
        self.node_to_neighbors = {}
        
    def query(self, evidence, target):
        '''
        This query runs inference averaging parties canonical factors.
        '''
        self.ie = gclg.CLGVariableElimination(self.local_bn)
        self.last_nr_comm_vals = 0
        overlap_vars = set(self.node_to_neighbors) & set(self.local_bn.names())
        
        remote_evidence = {var: evidence[var] for var in set(evidence) & overlap_vars}
        remote_facts = [cf[node] for node in self.ie._cf_dict if node in overlap_vars]
        remote_facts = self.ie._sum_product_ve([], remote_facts, remote_evidence)
        remote_facts = [fact * self.weights[self.identifier] for fact in remote_facts]

        for party in self.peers:
            party.ie = gclg.CLGVariableElimination(party.local_bn)
            
            for var in evidence:
                if var in party.local_bn.names():
                    party.ie.updateEvidence({var: evidence[var]})

            party_remote_facts = [
                    party.ie.canonicalPosterior(
                        list(set(party.node_to_neighbors) & set(self.local_bn.names()) - set(evidence))
                    )
                ]
            
            for fact in party_remote_facts:
                fact._K = fact._K *  party.weights[party.identifier]
                fact._h = fact._h *  party.weights[party.identifier]
                fact._g = fact._g *  party.weights[party.identifier]
            
            remote_facts.extend(party_remote_facts)
                
        non_overlap_vars = set(self.local_bn.names()) - overlap_vars
        local_evidence = {var: evidence[var] for var in set(evidence) & non_overlap_vars}
        local_facts = [self.ie._cf_dict[node] for node in self.ie._cf_dict if node not in overlap_vars]
        local_facts = self.ie._sum_product_ve([], local_facts, local_evidence)
        
        local_facts.extend(remote_facts)
        
        elim_order = self.generate_elimination_order(target)
        res =  [el for el in self.ie._sum_product_ve(elim_order, local_facts, {}) if len(el._scope) > 0 ]  
        self.ie.eraseAllEvidence()
        return res
    
    def query_mean_avg(self, evidence, target):
        '''
        Runs query doing a weighted average of the means (as in the final model)
        '''
        self.ie = gclg.CLGVariableElimination(self.local_bn)
        self.last_nr_comm_vals = 0
        overlap_vars = set(self.node_to_neighbors)# & set(self.local_bn.names())
        
        party_evidence = {var: evidence[var] for var in set(evidence) & set(self.local_bn.names())}
        self.ie.updateEvidence(party_evidence)
        overlap_evidence = {}

        for var in (overlap_vars - set(evidence)):
            mean = self.weights[self.identifier] * self.ie.posterior(var).mu()
        
            for party in self.peers:
                party.ie = gclg.CLGVariableElimination(party.local_bn)

                # party_remote_facts = [cf[node] for node in party.ie._cf_dict if node in overlap_vars]
                # party_remote_facts = party.ie._sum_product_ve([], party_remote_facts, remote_evidence)
                # party_remote_facts = [fact * party.weights[party.identifier] for fact in party_remote_facts]

                for evvar in evidence:
                    if evvar in party.local_bn.names():
                        party.ie.updateEvidence({evvar: evidence[evvar]})

                # party_remote_facts = [
                #         party.ie.canonicalPosterior(
                #             list(set(party.node_to_neighbors) & set(self.local_bn.names()) - set(evidence))
                #         )
                #     ]
                party_remote_posterior = party.ie.canonicalPosterior(list(overlap_vars - set(evidence)))
                mean += party.weights[party.identifier] * party.ie.posterior(var).mu()
            overlap_evidence[var] = mean
            
            # remote_facts.extend(party_remote_facts)
        if target[0] in overlap_evidence:
            return [[overlap_evidence[target[0]]]]
        
                                    
        self.ie = gclg.CLGVariableElimination(self.local_bn)
        
        self.ie.updateEvidence(overlap_evidence)
        res = [[ self.ie.posterior(target[0]).mu() ]]
        self.ie.eraseAllEvidence()
        return res
    
    def generate_elimination_order(self, variables):
        variables = [self.ie._clg._name2id[v] for v in variables]

        # Finding the elimination order
        jtg = JunctionTreeGenerator()
        elimination_order = jtg.eliminationOrder(self.ie._clg._graph)

        # Removing posterior variables from elimination order
        elimination_order_removed = []
        elimination_order_kept = []
        for var in elimination_order:
            if var not in variables:
                elimination_order_removed.append(var)
            else:
                elimination_order_kept.append(var)
        return elimination_order_removed
    
    def add_peers(self, peers):
        self.peers.extend([peer for peer in peers if peer.identifier != self.identifier])

    def combine(self):
        for party in cast(CLGJT, self), *self.peers:
            party.find_overlaps()

        for party in cast(CLGJT, self), *self.peers:
            party.solve_overlaps()  
        
        return
    
    def find_overlaps(self) -> None:
        own_nodes = set(self.local_bn.names())
        
        for party in self.peers:
            # Avoids running intersections between a pair of parties twice
            if party.identifier < self.identifier:
                continue

            party_nodes = set(party.local_bn.names())
            intersect = list(own_nodes & party_nodes)    
            
            self.update_overlaps(party, intersect)
            party.update_overlaps(self, intersect)

        # After finding all overlaps for a party, they are sorted, only for easier inspection
        # self.node_to_neighbors = {
        #     node: sorted(set(neighbors), key=lambda x: x.identifier)
        #     for node, neighbors in self.node_to_neighbors.items()
        # }
        
    def update_overlaps(self, party: 'CLGJT', intersect: list[str]) -> None:
        for node in intersect:
            if not node in self.node_to_neighbors:
                self.node_to_neighbors[node] = []
            self.node_to_neighbors[node].append(party)
        
    def solve_overlaps(self):
        # for node in self.node_to_neighbors:
        #     self.ie._cf_dict[node] = self.weights[self.identifier] * self.ie._cf_dict[node]
        return 
        
def combine_clgjt(
    bns,
    weights: list[float]
    ):
    parties = [CLGJT(i, bn, weights) for i, bn in enumerate(bns)]
    
    for party in parties:
        party.add_peers(parties)
        
    next(iter(parties)).combine()
    return parties[3]
    return min(parties, key=lambda x: x.identifier)