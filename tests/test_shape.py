import numpy as np
import GalaxyEmu

emu = GalaxyEmu.GalaxyEmu(emulator_ID=1, emulator_version=2)  # xi0

# One central point and two reproducible interior points.
bounds = emu.bounds
rng = np.random.default_rng(42)
unit_params = np.vstack([
    np.full(13, 0.5),
    rng.uniform(0.1, 0.9, size=(2, 13)),
])
params = bounds[:, 0] + unit_params * (bounds[:, 1] - bounds[:, 0])

# Stage 1: input normalization.
x = emu.transform_space(params)

# Stage 2: raw network output, before inverse normalization.
y = np.asarray(emu.emulator(x, training=False))

# Stage 3: xi0 inverse normalization.
xi0 = np.exp(y * emu.std + emu.mean) / emu.r**2

# Compare with the existing complete prediction.
reference = emu.get_clustering(params)

print("Input shape:", params.shape)
print("Network output shape:", y.shape)
print("Prediction shape:", reference.shape)
print("Network dtype:", y.dtype)
print("Maximum absolute difference:", np.max(np.abs(xi0 - reference)))

np.testing.assert_allclose(xi0, reference, rtol=2e-5, atol=1e-8)

single = emu.get_clustering(params[0])
batch_of_one = emu.get_clustering(params[:1])

print("Single:", single.shape)
print("Batch of one:", batch_of_one.shape)
np.testing.assert_allclose(single, batch_of_one[0], rtol=2e-5, atol=1e-8)

for layer in emu.emulator.layers:
    weights = layer.get_weights()
    print(
        layer.name,
        type(layer).__name__,
        "activation:", layer.activation.__name__,
        "weight shapes:", [w.shape for w in weights],
    )