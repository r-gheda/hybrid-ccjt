import networkx as nx
import numpy as np
import json
import math

from pgmpy.factors.distributions import CanonicalDistribution
from pgmpy.global_vars import logger
from pgmpy.models import BayesianNetwork
from pgmpy.factors.discrete import TabularCPD

import CLGTabular
from utils import sigma_to_K


class CLGBayesianNetwork(BayesianNetwork):
    
    def __init__(self, ebunch=None, latents=set()):
        super(CLGBayesianNetwork, self).__init__(ebunch=ebunch, latents=latents)
        self.variables = []

    def add_cpds(self, *cpds):
        for cpd in cpds:
            if not isinstance(cpd, (TabularCPD, CLGTabular, CanonicalDistribution)):
                raise ValueError("Only TabularCPD, CLGFactor or CanonicalDistribution can be added.")

            if set(cpd.scope()) - set(cpd.scope()).intersection(set(self.nodes())):
                raise ValueError("CPD defined on variable not in the model", cpd)

            for prev_cpd_index in range(len(self.cpds)):
                if self.cpds[prev_cpd_index].variable == cpd.variable:
                    logger.warning(f"Replacing existing CPD for {cpd.variable}")
                    self.cpds[prev_cpd_index] = cpd
                    break
            else:
                self.cpds.append(cpd)

    def load_cpds(self, filename, filetype="json", **kwargs):
        f = open(filename)
        data = json.load(f)

        idx = 0 
        for var in data:
            self.variables.append(var)
            self.var_to_idx[var] = idx

            # if the factor is CLG 
            if 'gparents' in data[var].keys(): 
                n_of_states = len(data[var]['sd'])
                dparents = len(data[var]['dlevels'])
                gparents = len(data[var]['gparents'])
                variables = [var] + data[var]['gparents']
                gfacts = []

                for state in range(len(n_of_states)):
                    Beta = data[var]['coefficients'][state * dparents + 1:(state + 1) * dparents]
                    
                    mu = np.zeros(gparents + 1)
                    mu[-1] = data[var]['coefficients'][state*dparents]

                    sd = data[var]['sd'][state]

                    K = sigma_to_K(Beta, sd, mu[-1])
                    h = K * mu
                    g = - math.log( (2 * math.PI) ** (gparents / 2) * (sd ** 0.5) )

                    gfacts.append(CanonicalDistribution(variables, K, h, g))

                state_names = {}

                for idx, parent in data[var]['dparents']:
                    state_names[parent] = data[var]['dimnames'][idx]

                self.add_cpds(CLGTabular(var, gfacts, state_names))

            # if the factor is purely gaussian
            elif 'sd' in data[var].keys():
                K = sigma_to_K(Beta, sd ,mu[-1])
                h = K * mu
                g = - math.log( (2 * math.PI) ** (gparents / 2) * (sd ** 0.5) )
                self.add_cpds(CanonicalDistribution(K, h, g))
            # if the factor is discrete 
            else:
                values = np.array(data[var]['prob']).reshape(data[var]['dim'])
                n_of_states = data[var]['dim'][0]
                state_names = {}

                state_names[var] = data[var]['dimnames'][0]
                for idx, parent in enumerate(data[var]['parents']):
                    state_names[parent] = data[var]['dimnames'][idx + 1]

                self.add_cpd(TabularCPD(var, n_of_states, values, state_names))

    def joint_gaussian(self):
        variables = list(nx.topological_sort(self))
        var_to_index = {var: i for i, var in enumerate(variables)}
        n_nodes = len(self.nodes())

        # Step 1: Compute the mean for each variable.
        mean = {}
        for var in variables:
            cpd = self.get_cpds(node=var)
            mean[var] = (
                cpd.mean * (np.array([1] + [mean[u] for u in cpd.evidence]))
            ).sum()
        mean = np.array([mean[u] for u in variables])

        # Step 2: Populate the adjacency matrix, and variance matrix
        B = np.zeros((n_nodes, n_nodes))
        omega = np.zeros((n_nodes, n_nodes))
        for var in variables:
            cpd = self.get_cpds(node=var)
            for i, evidence_var in enumerate(cpd.evidence):
                B[var_to_index[evidence_var], var_to_index[var]] = cpd.mean[i + 1]
            omega[var_to_index[var], var_to_index[var]] = cpd.variance

        # Step 3: Compute the implied covariance matrix
        I = np.eye(n_nodes)
        inv = np.linalg.inv((I - B))
        implied_cov = inv.T @ omega @ inv

        # Round because numerical errors can lead to non-symmetric cov matrix.
        return mean.round(decimals=8), implied_cov.round(decimals=8)
    
def params_to_K(Beta, mu, sd):
    inv_sd = sd ** -1
    Sigma = np([[ Beta.T * inv_sd * Beta, -Beta.T * inv_sd], [-inv_sd * Beta, inv_sd]])
    return Sigma.inverse()