from pgmpy.factors.discrete import DiscreteFactor, TabularCPD

import torch
import numpy as np
from pgmpy import config

from pgmpy.utils import compat_fns
from pgmpy.factors.distributions import CanonicalDistribution

class CLGFactor(DiscreteFactor):
    def __init__(self, variables, cardinality, values, state_names={}):
        if isinstance(variables, str):
            raise TypeError("Variables: Expected type list or array like, got string")

        if config.BACKEND == "numpy":
            values = np.array(values)
        else:
            values = (
                torch.Tensor(values).to(config.get_device())
            )

        if len(cardinality) != len(variables):
            raise ValueError(
                "Number of elements in cardinality must be equal to number of variables"
            )

        if compat_fns.size(values) != np.prod(cardinality):
            raise ValueError(f"Values array must be of size: {np.prod(cardinality)}")

        if len(set(variables)) != len(variables):
            raise ValueError("Variable names cannot be same")

        if not isinstance(state_names, dict):
            raise ValueError(
                f"state_names must be of type dict. Got {type(state_names)}."
            )

        self.variables = list(variables)
        self.cardinality = np.array(cardinality, dtype=int)
        self.values = values.reshape(tuple(self.cardinality))

        # Set the state names
        super(CLGFactor, self).store_state_names(
            variables, cardinality, state_names
        )

    def marginalize(self, dvariables, gvariables, inplace=True):
        if isinstance(dvariables, str):
            raise TypeError("variables: Expected type list or array-like, got type str")
        
        if isinstance(gvariables, str):
            raise TypeError("variables: Expected type list or array-like, got type str")
        
        phi = self if inplace else self.copy()

        for gfact in self.values:
            for var in gvariables:
                if not var in gfact.variables:
                    raise ValueError(f"{var} not in scope")
            gfact.marginalize(gvariables)

        for var in dvariables:
            if var not in phi.variables:
                raise ValueError(f"{var} not in scope.")

        var_indexes = [phi.variables.index(var) for var in dvariables]

        index_to_keep = sorted(set(range(len(self.variables))) - set(var_indexes))
        n_variables = len(self.variables)
        phi.variables = [phi.variables[index] for index in index_to_keep]
        phi.cardinality = phi.cardinality[index_to_keep]
        phi.del_state_names(dvariables)

        phi.values = compat_fns.einsum(phi.values, range(n_variables), index_to_keep)

        if not inplace:
            return phi