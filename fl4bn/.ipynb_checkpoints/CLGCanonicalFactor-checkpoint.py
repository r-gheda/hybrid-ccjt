import numpy as np

from pgmpy.factor.base import BaseFactor
from pgmpy.factor.distributions.CanonicalDistribution import CanonicalDistribution
from pgmpy.utils import compat_fns


class CLGCanonicalFactor(BaseFactor):
    def __init__(self, d_variables, g_variables, cardinality, values, state_names={}):
        if isinstance(d_variables, str):
            raise TypeError("Variables: Expected type list or array like, got string")

        # values = np.array(values, dtype=config.get_dtype())
    
        if len(cardinality) != len(d_variables):
            raise ValueError(
                "Number of elements in cardinality must be equal to number of variables"
            )

        if compat_fns.size(values) != np.prod(cardinality):
            raise ValueError(f"Values array must be of size: {np.prod(cardinality)}")

        if len(set(d_variables).extend(set(g_variables))) != len(d_variables)+len(g_variables):
            raise ValueError("Variable names cannot be same")

        if not isinstance(state_names, dict):
            raise ValueError(
                f"state_names must be of type dict. Got {type(state_names)}."
            )

        self.d_variables = list(d_variables)
        self.cardinality = np.array(cardinality, dtype=int)
        self.canonical_distr = values.reshape(tuple(self.cardinality))

        self.g_variables = list(g_variables)

        # Set the state names
        super(CLGCanonicalFactor, self).store_state_names(
            d_variables, cardinality, state_names
        )

    def _operate(self, other, operation, inplace=True):
        if not isinstance(other, CanonicalDistribution):
            raise TypeError(
                f"CanonicalDistribution object can only be multiplied or divided with an another CanonicalDistribution object. Got {type(other)}, expected CanonicalDistribution."
            )

        phi = self if inplace else self.copy()

        all_vars = self.variables + [
            var for var in other.variables if var not in self.variables
        ]
        no_of_var = len(all_vars)

        self_var_index = [all_vars.index(var) for var in self.variables]
        other_var_index = [all_vars.index(var) for var in other.variables]

        def _extend_K_scope(K, index):
            ext_K = np.zeros([no_of_var, no_of_var])
            ext_K[np.ix_(index, index)] = K
            return ext_K

        def _extend_h_scope(h, index):
            ext_h = np.zeros(no_of_var).reshape(no_of_var, 1)
            ext_h[index] = h
            return ext_h

        phi.variables = all_vars

        if operation == "product":
            phi.K = _extend_K_scope(self.K, self_var_index) + _extend_K_scope(
                other.K, other_var_index
            )
            phi.h = _extend_h_scope(self.h, self_var_index) + _extend_h_scope(
                other.h, other_var_index
            )
            phi.g = self.g + other.g

    def product(self, other, inplace=True):
        res = []
        for idx, canon_dist in enumerate(self.canonical_distr):
            other_canon_dist = other if isinstance(other, CanonicalDistribution) else other.canonical_distr[idx]
            res.append(canon_dist._operate(other_canon_dist, operation="product", inplace=inplace))
        return res if inplace else None

    def divide(self, other, inplace=True):
        res = []
        for idx, canon_dist in enumerate(self.canonical_distr):
            other_canon_dist = other if isinstance(other, CanonicalDistribution) else other.canonical_distr[idx]
            res.append(canon_dist._operate(other_canon_dist, operation="divide", inplace=inplace))
        return res if inplace else None
    
    def to_discrete(self, inplace=True):
        for canon_dist in self.canonical_distr:
            canon_dist.marginalize(self.g_variables)

        return self if inplace else None

    def __mul__(self, other):
        return self.product(other, inplace=False)

    def __rmul__(self, other):
        return self.__mul__(other)
