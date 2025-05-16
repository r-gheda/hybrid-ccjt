import networkx as nx
import numpy as np
import pandas as pd
import json

from sklearn.linear_model import LinearRegression

from pgmpy.factors.distributions import GaussianDistribution
from pgmpy.global_vars import logger
from pgmpy.models import BayesianNetwork

import CLGCanonicalFactor
from utils import sigma_to_K

class CanonicalGaussianBayesianNetwork(BayesianNetwork):
    """
    A Linear Gaussian Bayesian Network is a Bayesian Network, all
    of whose variables are continuous, and where all of the CPDs
    are linear Gaussians.

    An important result is that the linear Gaussian Bayesian Networks
    are an alternative representation for the class of multivariate
    Gaussian distributions.

    """
    
    def __init__(self, filepath: str):
        f = open(filepath)
        data = json.load(f)
        
        for var in data:
            variables = [var] + data['parents'].values()
            mean = data['coefficients'].values()[0]
            if len(data['coefficients'].values()) > 1:
                Beta = data['coefficients'].values()[1:]
            else:
                Beta = None
            K, h, g = sigma_to_K(Beta, sd, mean)
            self.add_cpds(CanonicalFactor(variables, K, h, g))

    def add_cpds(self, *cpds):
        """
        Add linear Gaussian CPD (Conditional Probability Distribution)
        to the Bayesian Network.

        Parameters
        ----------
        cpds  :  instances of CLGCanonicalFactor
            List of CLGCanonicalFactors which will be associated with the model

        Examples
        --------
        >>> from pgmpy.models import CanonicalGaussianBayesianNetwork
        >>> from pgmpy.factors.continuous import CLGCanonicalFactor
        >>> model = CanonicalGaussianBayesianNetwork([('x1', 'x2'), ('x2', 'x3')])
        >>> cpd1 = CLGCanonicalFactor('x1', [1], 4)
        >>> cpd2 = CLGCanonicalFactor('x2', [-5, 0.5], 4, ['x1'])
        >>> cpd3 = CLGCanonicalFactor('x3', [4, -1], 3, ['x2'])
        >>> model.add_cpds(cpd1, cpd2, cpd3)
        >>> for cpd in model.cpds:
        ...     print(cpd)

        P(x1) = N(1; 4)
        P(x2| x1) = N(0.5*x1_mu); -5)
        P(x3| x2) = N(-1*x2_mu); 4)

        """
        for cpd in cpds:
            if not isinstance(cpd, CanonicalFactor):
                raise ValueError("Only CanonicalFactor can be added.")

            if set(cpd.variables) - set(cpd.variables).intersection(set(self.nodes())):
                raise ValueError("CPD defined on variable not in the model", cpd)

            for prev_cpd_index in range(len(self.cpds)):
                if self.cpds[prev_cpd_index].variable == cpd.variable:
                    logger.warning(f"Replacing existing CPD for {cpd.variable}")
                    self.cpds[prev_cpd_index] = cpd
                    break
            else:
                self.cpds.append(cpd)

    def get_cpds(self, node=None):
        """
        Returns the cpd of the node. If node is not specified returns all the CPDs
        that have been added till now to the graph

        Parameter
        ---------
        node: any hashable python object (optional)
            The node whose CPD we want. If node not specified returns all the
            CPDs added to the model.

        Returns
        -------
        A list of linear Gaussian CPDs.

        Examples
        --------
        >>> from pgmpy.models import CanonicalGaussianBayesianNetwork
        >>> from pgmpy.factors.continuous import CLGCanonicalFactor
        >>> model = CanonicalGaussianBayesianNetwork([('x1', 'x2'), ('x2', 'x3')])
        >>> cpd1 = CLGCanonicalFactor('x1', [1], 4)
        >>> cpd2 = CLGCanonicalFactor('x2', [-5, 0.5], 4, ['x1'])
        >>> cpd3 = CLGCanonicalFactor('x3', [4, -1], 3, ['x2'])
        >>> model.add_cpds(cpd1, cpd2, cpd3)
        >>> model.get_cpds()
        """
        return super(CanonicalGaussianBayesianNetwork, self).get_cpds(node)

    def remove_cpds(self, *cpds):
        """
        Removes the cpds that are provided in the argument.

        Parameters
        ----------
        *cpds: CLGCanonicalFactor object
            A CLGCanonicalFactor object on any subset of the variables
            of the model which is to be associated with the model.

        Examples
        --------
        >>> from pgmpy.models import CanonicalGaussianBayesianNetwork
        >>> from pgmpy.factors.continuous import CLGCanonicalFactor
        >>> model = CanonicalGaussianBayesianNetwork([('x1', 'x2'), ('x2', 'x3')])
        >>> cpd1 = CLGCanonicalFactor('x1', [1], 4)
        >>> cpd2 = CLGCanonicalFactor('x2', [-5, 0.5], 4, ['x1'])
        >>> cpd3 = CLGCanonicalFactor('x3', [4, -1], 3, ['x2'])
        >>> model.add_cpds(cpd1, cpd2, cpd3)
        >>> for cpd in model.get_cpds():
        ...     print(cpd)

        P(x1) = N(1; 4)
        P(x2| x1) = N(0.5*x1_mu); -5)
        P(x3| x2) = N(-1*x2_mu); 4)

        >>> model.remove_cpds(cpd2, cpd3)
        >>> for cpd in model.get_cpds():
        ...     print(cpd)

        P(x1) = N(1; 4)

        """
        return super(CanonicalGaussianBayesianNetwork, self).remove_cpds(*cpds)

    def predict(self, data, distribution="joint"):
        """
        Predicts the distribution of the missing variable (i.e. missing columns) in the given dataset.

        Parameters
        ----------
        data: pandas.DataFrame
            The dataframe with missing variable which to predict.

        Returns
        -------
        variables: list
            The list of variables on which the returned conditional distribution is defined on.

        mu: np.array
            The mean array of the conditional joint distribution over the missing variables corresponding to each row of data.

        cov: np.array
            The covariance of the conditional joint distribution over the missing variables.
        Examples
        --------
        >>>
        """
        # Step 0: Check the inputs
        missing_vars = list(set(self.nodes()) - set(data.columns))

        if len(missing_vars) == 0:
            raise ValueError("No missing variables in the data")

        # Step 1: Create separate mean and cov matrices for missing and known variables.
        mu, cov = self.to_joint_gaussian()
        variable_order = list(nx.topological_sort(self))
        missing_indexes = [variable_order.index(var) for var in missing_vars]
        remain_vars = [var for var in variable_order if var not in missing_vars]

        mu_a = mu[missing_indexes]
        mu_b = np.delete(mu, missing_indexes)

        cov_aa = cov[missing_indexes, missing_indexes]
        cov_bb = np.delete(
            np.delete(cov, missing_indexes, axis=0), missing_indexes, axis=1
        )
        cov_ab = np.delete(cov[missing_indexes, :], missing_indexes, axis=1)

        # Step 2: Compute the conditional distributions
        cov_bb_inv = np.linalg.inv(cov_bb)
        mu_cond = (
            np.atleast_2d(mu_a)
            + (
                cov_ab
                @ cov_bb_inv
                @ (data.loc[:, remain_vars].values - np.atleast_2d(mu_b)).T
            ).T
        )
        cov_cond = cov_aa - cov_ab @ cov_bb_inv @ cov_ab.T

        # Step 3: Return values
        return ([variable_order[i] for i in missing_indexes], mu_cond, cov_cond)

