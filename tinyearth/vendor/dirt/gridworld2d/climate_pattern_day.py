# From dirt (MIT), https://github.com/aaronwalsman/dirt, commit c0889c7. What we changed: vendor/dirt/CHANGES.md
from tinyearth.vendor.dirt.gridworld2d.geology import fractal_noise
from tinyearth.vendor.dirt.gridworld2d.water import flow_step_twodir
from tinyearth.vendor.dirt.gridworld2d.erosion import simulate_erosion_step, reset_erosion_status
#from tinyearth.vendor.dirt.gridworld2d.naive_weather_system import weather_step
import jax.random as jrng
import jax.numpy as jnp
import jax

'''
Then it's time for the climate system to work!
In expectation, Half time will have daylight while the other half...
Let's give some ambient lighting, likely from the moon!

And this is going to be shifted by the season parameter, since in summer we have longer days
The season shift will be accomplished in the climate_patter_year.py file

One day is accomplished of 240 steps, matching the 24 hrs * 10 steps per hour
'''

def get_day_status(
    day_length: int,
    day_light_length: int,
    time: int
) -> int:
    '''
    Based on the length of day light, determine the status of the day

    day_light_length: [0,240]
    
    1: Sun
    0: Moon
    '''
    edge = time % day_length
    return jnp.where(edge <= day_light_length, 1, 0)

def get_angle(
    day_length: int,
    day_light_length: int,
    time: int
) -> float:
    '''
    Based on the status of the day and the time now, determine the angle of the light

    angle is the one with positive right axis
    '''
    time %= day_length
    angle = jnp.where(
        time <= day_light_length,
        (time / day_light_length) * jnp.pi,
        ((time - day_light_length) / (day_length - day_light_length)) * jnp.pi
    )
    return angle
    
def terrain_gradient(
    terrain: jnp.ndarray
) -> jnp.ndarray:
    '''
    Get the terrain normals from the gradients
    '''
    dx, dy = jnp.gradient(terrain)
    normals = jnp.stack((-dx, -dy, jnp.ones_like(terrain)), axis=-1)

    magnitude = jnp.linalg.norm(normals, axis=-1, keepdims=True)
    magnitude = jnp.where(magnitude == 0, 1e-8, magnitude)

    return normals / magnitude

def get_normalize(
    array: jnp.ndarray
) -> jnp.ndarray:
    min_val = jnp.min(array)
    max_val = jnp.max(array)
    return (array - min_val) / (max_val - min_val + 1e-8)

def light_step(
    #day_length: int,
    terrain: jnp.ndarray,
    water: jnp.ndarray,
    light_strength: float,
    #day_light_length: int,
    #time: int,
    light_direction,
    night_effect = 0.1
) -> jnp.ndarray:
    '''
    light_strength: determined by the distance between the terrain and the Sun

    returns the light of every pixel

    Get the Idea from website: https://learnopengl.com/Lighting/Basic-Lighting
    '''
    #angle = get_angle(day_length, day_light_length, time)
    #light_direction = jnp.array([jnp.cos(angle), jnp.sin(angle), 0.0])
    final_terrain = terrain + water
    normals = terrain_gradient(final_terrain)
    light_direction = light_direction.reshape(1, 1, 3)
    dot_products = jnp.einsum('ijk,ijk->ij', normals, light_direction)
    #dot_products_norm = get_normalize(dot_products)
    light_intensity = jnp.clip(dot_products * light_strength, night_effect, 1)
    #return jnp.where(time % day_length <= day_light_length, light_intensity, night_effect * light_intensity)
    return light_intensity


def absorb_temp(
    light_intensity: jnp.ndarray,
    water: jnp.ndarray,
    temperature: jnp.ndarray,
    rain_status: jnp.ndarray,
    current_evaporation: jnp.ndarray,
    water_effect = 0.5,
    rain_effect = 0.1, 
    evaporation_effect = 0.5
) -> jnp.ndarray:
    '''
    Absorb temperature in the daylight

    Here we assume that the difference in terrain height won't affect the light intensity so much

    water_effetct: larger value means weaker effects, [0, infty]
    rain_effect: larger value means weaker effects, [0, 1]
    evaporation_effect : larger value means weaker effects, [0, infty]
    '''
    water_norm = get_normalize(water)
    current_evaporation_norm = get_normalize(current_evaporation)
    absorption_rate = light_intensity * (1 - (1 - rain_effect) * rain_status) * (1 + water_effect - water_norm) * (1 + evaporation_effect - current_evaporation_norm)
    return temperature + absorption_rate

def release_temp(
    light_intensity: jnp.ndarray,
    water: jnp.ndarray,
    temperature: jnp.ndarray,
    rain_status: jnp.ndarray,
    current_evaporation: jnp.ndarray,
    night_effect,
    water_effect,
    rain_effect, 
    evaporation_effect
) -> jnp.ndarray:
    '''
    Release temperature in the night
    '''
    water_norm = get_normalize(water)
    current_evaporation_norm = get_normalize(current_evaporation)
    release_rate = light_intensity/night_effect * (1 - (1 - rain_effect) * rain_status) * (1 + water_effect - water_norm) * (1 + evaporation_effect - current_evaporation_norm)
    return temperature - release_rate

def temperature_step(
    day_length: int,
    time: int,
    water: jnp.ndarray,
    temperature: jnp.ndarray,
    rain_status: jnp.ndarray,
    light_intensity: jnp.ndarray,
    current_evaporation: jnp.ndarray,
    day_light_length: int,
    night_effect: float, 
    water_effect: float, 
    rain_effect: float, 
    evaporation_effect: float
) -> jnp.ndarray:
    '''
    Simulate the per step light and temperature system
    '''
    return jnp.where(time % day_length <= day_light_length, absorb_temp(light_intensity, water, temperature, rain_status, current_evaporation, water_effect, rain_effect, evaporation_effect), release_temp(light_intensity, water, temperature, rain_status, current_evaporation, night_effect, water_effect, rain_effect, evaporation_effect)
)

