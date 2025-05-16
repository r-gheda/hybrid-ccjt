import numpy as np
import math

import numpy.linalg

class CanonicalFactor():
    
    def __init__(self, variables: list[str], K, h, g):
        self.var_to_idx: dict[str, int] = {}
        self.idx_to_var: dict[int, str] = {}
        
        for idx, var in enumerate(variables):
            self.var_to_idx[var] = idx
            self.idx_to_var[idx] = var
        
        self.variables: set[str] = set(variables)
        self.K = K
        self.h = h
        self.g = g
        
    def marginalize(self, var_to_marh: set[str], inplace=True):
                
        res = self if inplace else self.copy()
        
        remaining_vars = res.variables - var_to_marg
        
        new_var_order = list(remaining_vars)
        new_var_order += list(var_to_marg)
        
        res.reoder_vars(new_var_order)
        
        N = len(remaining_vars)
        
        K_XX = res.K[:N, :N]
        K_XY = res.K[:N,N:]
        K_YX = res.K[N:, :N]
        inv_K_YY = linalg.inv(res.K[N:, N:])
        
        h_X = res.h[:N]
        h_Y = res.h[N:]
    
        res.K = K_XX - (K_XY * inv_K_YY * K_YX)
        res.h = h_X - (K_XY * inv_K_YY * h_Y)
        res.g = res.g + 0.5*((np.log(2*math.PI * inv_K_YY)) + (np.transpose(h_Y) * inv_K_YY * h_Y))
        
        if not inplace:
            return res
    
    def reduce(self, evidence: dict[str, float], inplace=True):
        
        res = self if inplace else self.copy()
        
        remaining_vars = res.variables - set(evidence)
        
        new_var_order = list(remaining_vars)
        new_var_order += list(evidence.keys())
        
        res.reoder_vars(new_var_order)
        
        N = len(remaining_vars)
        
        K_XX = res.K[:N, :N]
        K_XY = res.K[:N,N:]
        K_YY = res.K[N:, N:]
        
        h_X = res.h[:N]
        h_Y = res.h[N:]
        y = np.array(evidence_values)
    
        res.K = K_XX
        res.h = h_X + K_XY*y
        res.g = res.g + (np.transpose(h_Y) * y) - (0.5 * np.transpose(y) * K_YY * y)
        
        if not inplace:
            return res
    
    def product(self, fact: CanonicalFactor, inplace=True):
        res = self if inplace else self.copy()
        
        res.extend_parameters(fact, reorder_vars=False)
        fact.extend_parameters(res, reorder_vars=True)
        
        res.K += fact.K
        res.h += fact.h
        res.g += fact.g
        
        if not inplace:
            return res 
    
    def divide(self, fact: CanonicalFactor, inplace=True):
        res = self if inplace else self.copy()
        
        res.extend_parameters(fact)
        fact.extend_parameters(res, reorder_vars=True)
        
        res.K -= fact.K
        res.h -= fact.h
        res.g -= fact.g
        
        if not inplace:
            return res 
    
    def copy(self):
        return CanonicalFactor(self.variables, self.K, self.h, self.g)
    
    def extend_parameters(self, fact: CanonicalFactor, reorder_vars=False):
        missing_vars = fact.variables - self.variables
        # old size of the parameters
        N = self.variables
        
        self.variables.union(fact.variables)
        # new size of the parameters
        N_prime = len(self.variables)
        
        K_prime = np.zeros(N_prime, N_prime)
        K_prime[:N,:N] = self.K
        
        self.K = K_prime
        
        h_prime = np.zeros(N_prime)
        h_prime[:N] = self.h
        
        for var in missing_vars:
            self.var_to_idx[var] = len(self.var_to_idx)
        
        if reorder_vars:
            assert len(self.variables) == len(fact.variables)
            new_var_order = list(fact.idx_to_var.values())
            self.reorder_vars(new_var_order)
            
    def reorder_vars(self, new_variable_order: list[str]):
        for i, expected_var in enumerate(new_variable_order):
        # for i in range(len(self.variables)):
            var = self.idx_to_var[i]
        #     expected_var = new_idx_to_var[i]

            if var != expected_var:
                expected_var_idx = self.var_to_idx[expected_var]
                self.K[i, expected_var] = self.K[expected_var, i]
                self.K[:, [i, expected_var]] = self.K[:, [expected_var, i]]

                self.h[i, expected_var] = self.h[expected_var, i]

                self.var_to_idx[expected_var] = i
                self.var_to_idx[var] = expected_var_idx

                self.idx_to_var[i] = expected_var
                self.idx_to_var[expected_var_idx] = var
                    
            