# From dirt (MIT), https://github.com/aaronwalsman/dirt, commit c0889c7. What we changed: vendor/dirt/CHANGES.md
import jax
import jax.numpy as jnp
import jax.random as jrng

import chex

from tinyearth.vendor.dirt.static import static_functions

from tinyearth.vendor.dirt.constants import DEFAULT_FLOAT_DTYPE

def make_ou_process(
    sigma : jnp.ndarray,
    theta : jnp.ndarray,
    mu : jnp.ndarray,
    dtype : DEFAULT_FLOAT_DTYPE
):
    channels, = mu.shape
    unit_sigma = (2 * theta * sigma**2)**0.5
    
    @static_functions
    class OuProcess:
        def init(
            key : chex.PRNGKey,
        ):
            # step() keeps a spread of sigma, so start with the same
            x = mu + jrng.normal(key, (channels,), dtype=dtype) * sigma
            return x
        
        def step(
            key : chex.PRNGKey,
            x : jnp.array,
            step_size : float = 1.
        ):
            step_theta = theta * step_size
            step_sigma = unit_sigma * (step_size**0.5)
            
            step_reversion = step_theta * (mu - x)
            step_noise = jrng.normal(key, (channels,), dtype=dtype) * step_sigma
            x = x + step_reversion + step_noise
            
            return x
    
    return OuProcess
