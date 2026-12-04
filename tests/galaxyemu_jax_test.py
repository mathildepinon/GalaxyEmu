import numpy as np
import jax
import jax.numpy as jnp
from jax import jit, grad
import GalaxyEmu
import GalaxyEmuJax

jax.config.update("jax_enable_x64", True)

id = 0

emu = GalaxyEmu.GalaxyEmu(emulator_ID=id, emulator_version=2)
emu_jax = GalaxyEmuJax._GalaxyEmuJax(emu)

bounds = np.asarray(emu.bounds)

rng = np.random.default_rng(42)
unit_params = np.vstack([
    np.full(13, 0.5),
    rng.uniform(0.1, 0.9, size=(2, 13)),
])

params = bounds[:, 0] + unit_params * (bounds[:, 1] - bounds[:, 0])

target_r = np.linspace(0.001, 50, 10)

# batch param case
reference = emu.get_clustering(params, target_r=target_r)
jax_test = emu_jax.get_clustering(params, target_r=target_r)

np.testing.assert_allclose(np.asarray(reference), np.asarray(jax_test), rtol=1e-5, atol=1e-6)

# single param case
reference = emu.get_clustering(params[0], target_r=target_r)
jax_test = emu_jax.get_clustering(params[0], target_r=target_r)

np.testing.assert_allclose(np.asarray(reference), np.asarray(jax_test), rtol=1e-5, atol=1e-6)


