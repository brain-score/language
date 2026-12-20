import numpy as np
import pandas as pd
from scipy.stats import spearmanr

from brainscore_core.supported_data_standards.brainio.assemblies import DataAssembly, walk_coords, NeuroidAssembly
from brainscore_core.metrics import Metric, Score
from brainscore_language.utils.transformations import TestOnlyCrossValidation

class XarrayDefaults:
    expected_dims = ('presentation', 'neuroid')
    stimulus_coord = 'stimulus_id'
    neuroid_dim = 'neuroid'
    neuroid_coord = 'neuroid_id'


def _levels_are_coordinates(assembly):
    """True where the MultiIndex levels of `assembly` are coordinates of their own, as on xarray 2022.06 and later."""
    return any(isinstance(index, pd.MultiIndex) and any(level in assembly.coords for level in index.names)
               for index in assembly.indexes.values())


class RDMCrossValidated(Metric):
    """
    Computes a coefficient for the similarity between two `RDM`s, using the upper triangular regions

    Kriegeskorte et al., 2008 https://doi.org/10.3389/neuro.06.004.2008
    """

    def __init__(self, neuroid_dim=XarrayDefaults.neuroid_dim, comparison_coord=XarrayDefaults.stimulus_coord,
                 crossvalidation_kwargs=None):
        self._metric = RDMMetric(neuroid_dim=neuroid_dim, comparison_coord=comparison_coord)
        crossvalidation_defaults = dict(test_size=.9)  # leave 10% out
        # crossvalidation_defaults = dict(train_size=.9, test_size=None)
        crossvalidation_kwargs = {**crossvalidation_defaults, **(crossvalidation_kwargs or {})}
        self._cross_validation = TestOnlyCrossValidation(**crossvalidation_kwargs)

    def __call__(self, assembly1: NeuroidAssembly, assembly2: NeuroidAssembly) -> Score:
        return self._cross_validation(assembly1, assembly2, apply=self._metric)


class RDMMetric(Metric):
    """
    Computes a coefficient for the similarity between two `RDM`s, using the upper triangular regions

    Kriegeskorte et al., 2008 https://doi.org/10.3389/neuro.06.004.2008
    """

    def __init__(self, neuroid_dim=XarrayDefaults.neuroid_dim, comparison_coord=XarrayDefaults.stimulus_coord):
        self._neuroid_dim = neuroid_dim
        self._rdm = RDM(neuroid_dim=neuroid_dim)
        self._similarity = RDMSimilarity(comparison_coord=comparison_coord)

    def __call__(self, assembly1: NeuroidAssembly, assembly2: NeuroidAssembly) -> Score:
        rdm1 = self._rdm(assembly1)
        rdm2 = self._rdm(assembly2)
        similarity = self._similarity(rdm1, rdm2)
        return Score(similarity)


class RDM:
    """
    Representational Dissimilarity Matrix.
    Converts an assembly of `presentation x neuroid` into a `neuroid x neuroid` RDM.

    Kriegeskorte et al., 2008 https://doi.org/10.3389/neuro.06.004.2008
    """

    def __init__(self, neuroid_dim=XarrayDefaults.neuroid_dim):
        self._neuroid_dim = neuroid_dim

    def __call__(self, assembly):
        assert len(assembly.dims) == 2
        correlations = np.corrcoef(assembly) if assembly.dims[-1] == self._neuroid_dim else np.corrcoef(assembly.T).T
        if _levels_are_coordinates(assembly):  # later xarray: the levels as plain values, without those of neuroid
            coords = {coord: (dims, values) for coord, dims, values in walk_coords(assembly)
                      if self._neuroid_dim not in dims}
        else:
            coords = {coord: coord_value for coord, coord_value in assembly.coords.items()
                      if coord != self._neuroid_dim}
        dims = [dim if dim != self._neuroid_dim else assembly.dims[(i - 1) % len(assembly.dims)]
                for i, dim in enumerate(assembly.dims)]
        similarities = DataAssembly(correlations, coords=coords, dims=dims)
        return 1 - similarities


class RDMSimilarity:
    def __init__(self, comparison_coord=XarrayDefaults.stimulus_coord):
        self._comparison_coord = comparison_coord

    def __call__(self, rdm_assembly1, rdm_assembly2):
        if _levels_are_coordinates(rdm_assembly1) or _levels_are_coordinates(rdm_assembly2):
            # later xarray refuses most operations on the dimensions (presentation, presentation): sort plain values
            values1, comparison1 = self._sorted_values(rdm_assembly1)
            values2, comparison2 = self._sorted_values(rdm_assembly2)
            assert (comparison1 == comparison2).all()
        else:
            # align
            rdm_assembly1 = self.multishape_preserved_sort(rdm_assembly1)
            rdm_assembly2 = self.multishape_preserved_sort(rdm_assembly2)
            assert (rdm_assembly1[self._comparison_coord].values == rdm_assembly2[self._comparison_coord].values).all()
            values1, values2 = rdm_assembly1.values, rdm_assembly2.values

        triu1 = self._triangulars(values1)
        triu2 = self._triangulars(values2)
        corr, p = spearmanr(triu1, triu2)
        return corr

    def _triangulars(self, values):
        assert len(values.shape) == 2 and values.shape[0] == values.shape[1]
        # ensure diagonal is zero
        diag = np.diag(values)
        diag = np.nan_to_num(diag, nan=0, copy=True)  # we also accept nans in the diagonal from correlating zeros
        np.testing.assert_almost_equal(diag, 0)
        # index and retrieve upper triangular
        triangular_indices = np.triu_indices(values.shape[0], k=1)
        return values[triangular_indices]

    def _sorted_values(self, assembly):
        comparison_dims = assembly[self._comparison_coord].dims
        assert set(assembly.dims) == set(comparison_dims), "multi-dimensional case not implemented"
        comparison = assembly[self._comparison_coord].values
        indices = np.argsort(comparison)
        return assembly.values[np.ix_(indices, indices)], comparison[indices]

    def multishape_preserved_sort(self, assembly):
        comparison_dims = assembly[self._comparison_coord].dims
        assert set(assembly.dims) == set(comparison_dims), "multi-dimensional case not implemented"
        indices = np.argsort(assembly[self._comparison_coord].values)
        assembly = type(assembly)(assembly.values[np.ix_(indices, indices)],
                                  coords={coord: (dims, values[indices] if dims == comparison_dims else values)
                                          for coord, dims, values in walk_coords(assembly)},
                                  dims=assembly.dims)
        return assembly