import pyagrum.clg as gclg
from pyagrum import JunctionTreeGenerator

class CLGJT():
    def _init_(self, identifier, local_bn, weights):
        self.identifier = identifier
        self.local_bn = local_bn
        self.weights = weights
        self.peers = []
        self.ie = gclg.CLGVariableElimination(local_bn)
        
    def query(self, evidence, target):
        self.last_nr_comm_vals = 0
        overlap_vars = set(self.node_to_neighbors) & set(self.local_bn.nodes)
        
        remote_facts = [cf[node] for node in self._cf_list if node in overlap_vars]
        remote_facts = self.ie._sum_product_ve([], remote_facts, remote_evidence)
        
        for party in self.peers:
            for var in evidence:
                if var in party.local_bn.nodes:
                    party.ie.updateEvidence({var: evidence[var]})
                    
            remote_facts.extend([party.ie.canonicalPosterior(party.overlap_vars & set(self.local_bn.nodes))])
        
        local_facts = [cf[node] for node in self.ie._cf_list if node not in overlap_vars]
        local_facts = self.ie._sum_product_ve([], local_facts, local_evidence)
        
        local_facts.extend(remote_facts)
        
        elim_order = self.generate_elimination_order(target)
        return self.ie._sum_product_ve(elim_order, local_facts, {})   
    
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
    
    def add_peers(self, peers: list[CLGJT]):
        self.peers.extend([peer for peer in peers if peer.identifier != self.identifier])

    def combine(self):
        for party in cast(CLGJT, self), *self.peers:
            party.find_overlaps()

        for party in cast(CLGJT, self), *self.peers:
            party.solve_overlaps()  
        
        return
    
    def find_overlaps(self) -> None:
        own_nodes = set(self.local_bn.nodes)
        
        for party in self.peers:
            # Avoids running intersections between a pair of parties twice
            if party.identifier < self.identifier:
                continue

            party_nodes = set(party.local_bn.nodes)
            intersect = list(own_nodes & party_nodes)    
            
            self.update_overlaps(party, intersect)
            party.update_overlaps(self, intersect)

        # After finding all overlaps for a party, they are sorted, only for easier inspection
        self.node_to_neighbors = {
            node: sorted(set(neighbors), key=lambda x: x.identifier)
            for node, neighbors in self.node_to_neighbors.items()
        }
        return
        
    def solve_overlaps(self):
        for node in self.node_to_neighbors:
            self.ie._cf_list[node] = self.weights[self.identifier] * self.ie._cf_list[node]
        return 
        
def combine_clgjt(
    bns: list[CLG],
    weights: list[float]
    ):
    parties = [CLGJT(i, bn, weights[i]) for i, bn in enumerate(bns)]
    
    for party in parties:
        party.add_peers(parties)
        
    next(iter(parties)).combine()
        
    return min(parties, key=lambda x: x.identifier)