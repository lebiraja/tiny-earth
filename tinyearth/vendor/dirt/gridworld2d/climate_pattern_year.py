# From dirt (MIT), https://github.com/aaronwalsman/dirt, commit c0889c7. What we changed: vendor/dirt/CHANGES.md
import jax.numpy as jnp

'''
Outside of the day!

We won't make a clear cut between the four seasons to match the real life better,
but make season an interpretation for the temperature change, modeled by:

T = Light Strength(LS) + Light Time(LT) (+ epsilon)

where the LS and LT are determined by the Earth's orbital revolution, and LT is also determined by the rain status of the region
epsilon is the perturbation to capture some unexplained weather phenomena
'''

def get_day_light_length(
    time: int,
    steps_per_day: int,
    steps_per_year: int,
) -> float:
    '''
    Steps of daylight in the day around this time: 14 hours in summer, 10 in
    winter, 12 on average.  The sign matches the season angle in landscape.py,
    where the sun is lowest a quarter into the year.
    '''
    hours = 12 - 2 * jnp.sin(2 * jnp.pi * time / steps_per_year)
    return hours * steps_per_day / 24

def get_day_light_strength(
    time: int,
    steps_per_year: int,
) -> float:
    '''
    Similar to the day light length
    We also model this into a triangular function, where the average day_light_strength would be 1
    With summer to be 1.2 and winter to be 0.8
    '''
    return 1 - 0.2 * jnp.sin(2 * jnp.pi * time / steps_per_year)
