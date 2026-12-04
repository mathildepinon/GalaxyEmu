import numpy as np
import jax
import jax.numpy as jnp
from jax import jit, grad
import GalaxyEmu

jax.config.update("jax_enable_x64", True)

id = 2

emu = GalaxyEmu.GalaxyEmu(emulator_ID=id, emulator_version=2)

# fixed jax arrays
bounds_jax = jnp.asarray(emu.bounds)
mean_jax = jnp.asarray(emu.mean)
std_jax = jnp.asarray(emu.std)
r_jax = jnp.asarray(emu.r)

rng = np.random.default_rng(42)
unit_params = np.vstack([
    np.full(13, 0.5),
    rng.uniform(0.1, 0.9, size=(2, 13)),
])

unit_params_jax = jnp.asarray(unit_params)
params_jax = bounds_jax[:, 0] + unit_params_jax * (bounds_jax[:, 1] - bounds_jax[:, 0])

# One central point and two reproducible interior points.
bounds = emu.bounds
params = bounds[:, 0] + unit_params * (bounds[:, 1] - bounds[:, 0])
x = emu.transform_space(params)

def numpy_network(x, keras_model):
    """Evaluate the saved weights in float64 as a numerical reference."""
    x = np.asarray(x, dtype=np.float64)
    for layer in keras_model.layers:
        kernel, bias = layer.get_weights()
        x = x @ kernel.astype(np.float64) + bias.astype(np.float64)
        if layer.activation.__name__ == "relu":
            x = np.maximum(x, 0)
        elif layer.activation.__name__ != "linear":
            raise ValueError(f"Unsupported activation: {layer.activation.__name__}")
    return x

# Stage 2: float64 reference network output, before inverse normalization.
y = numpy_network(x, emu.emulator)

# Stage 3: float64 reference inverse normalization.
if id==0:
    xi = np.exp(y * np.asarray(emu.std, dtype=np.float64) + np.asarray(emu.mean, dtype=np.float64)) / np.asarray(emu.r, dtype=np.float64)**2
elif id==2:
    xi = (y * np.asarray(emu.std, dtype=np.float64) + np.asarray(emu.mean, dtype=np.float64)) / np.asarray(emu.r, dtype=np.float64)**1.5


# Test jax network output, before inverse normalization
def extract_dense_layers(keras_model):
    layers = []
    for layer in keras_model.layers:
        kernel, bias = layer.get_weights()
        layers.append((jnp.asarray(kernel), jnp.asarray(bias), layer.activation.__name__))
    return layers

layers = extract_dense_layers(emu.emulator)

def dense_network(x, layers):
    for kernel, bias, activation in layers:
        x = x @ kernel + bias
        if activation == "relu":
            x = jnp.maximum(x, 0)
        elif activation != "linear":
            raise ValueError(f"Unsupported activation: {activation}")
    return x

def predict_xi0(params):
    scaled_params = (params - bounds_jax[:, 0]) / (bounds_jax[:, 1] - bounds_jax[:, 0])
    network_output = dense_network(scaled_params, layers)
    prediction = jnp.exp(network_output * std_jax + mean_jax) / r_jax**2
    return prediction

def predict_xi2(params):
    scaled_params = (params - bounds_jax[:, 0]) / (bounds_jax[:, 1] - bounds_jax[:, 0])
    network_output = dense_network(scaled_params, layers)
    prediction = (network_output * std_jax + mean_jax) / r_jax**1.5
    return prediction

predict_xi0_jit = jit(predict_xi0)
predict_xi2_jit = jit(predict_xi2)

if id == 0:
    result = predict_xi0_jit(params_jax)
elif id == 2:
    result = predict_xi2_jit(params_jax)
print("Prediction shape:", result.shape)
np.testing.assert_allclose(np.asarray(result), xi, rtol=1e-5, atol=1e-6)

if id == 0:
    single = predict_xi0_jit(params_jax[0])
elif id == 2:
    single = predict_xi2_jit(params_jax[0])
print("Single prediction shape:", single.shape)
np.testing.assert_allclose(np.asarray(single), xi[0], rtol=1e-5, atol=1e-6)

if id == 0:
    gradient = grad(lambda p: jnp.sum(predict_xi0(p)))(params_jax[0])
elif id == 2:
    gradient = grad(lambda p: jnp.sum(predict_xi2(p)))(params_jax[0])
print("Gradient shape:", gradient.shape)
print("All finite:", bool(jnp.all(jnp.isfinite(gradient))))