"""Lossless publication subset of the fitted posterior."""
import numpy as np
import xarray as xr

def posterior_at(folder):
    fields = {}
    for name in ('power_exponent', 'rate', 'weight', 'log_level'):
        with np.load(folder / (name + '.npz')) as part:
            if fields:
                np.testing.assert_array_equal(movies, part['movie'])
            movies = part['movie']
            fields[name] = (('chain','draw','movie'), part['values'])
    return xr.Dataset(fields, coords={'movie':movies})
