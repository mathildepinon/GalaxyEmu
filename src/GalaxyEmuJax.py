import numpy as np
import jax
import jax.numpy as jnp
from jax import jit
from jax import vmap
from functools import partial

# emulator_ID -> (power of r, extra multiplier, uses exp)  [from Norm() in GalaxyEmu.py]
_POSTPROCESS = {
    0: (1.0, 1.0, True),     # wp
    1: (2.0, 1.0, True),     # xil0
    2: (1.5, 1.0, False),    # xil2
    3: (1.5, 1.0, False),    # xil4
    4: (1.0, 1e12, False),   # ds
}

class _GalaxyEmuJax():
    """
    Jax-ported version of the galaxy clustering emulator.
    """
    def __init__(self, emu):
        """
        Initialize the emulator with the given GalaxyEmu instance.
        Arguments:
            emu: An instance of GalaxyEmu.GalaxyEmu.
        """
        if emu.emulator_ID not in _POSTPROCESS:
            raise NotImplementedError(...)
        else:
            self.emulator_ID = emu.emulator_ID
            self.bounds = jnp.asarray(emu.bounds)
            self.r = jnp.asarray(emu.r)
            self.mean = jnp.asarray(emu.mean)
            self.std = jnp.asarray(emu.std)
            self._postprocess = _POSTPROCESS[emu.emulator_ID]
            self.layers = self.extract_dense_layers(emu.emulator)
            self._predict_cache = {}

    @staticmethod
    def extract_dense_layers(emulator):
        layers = []
        for layer in emulator.layers:
            kernel, bias = layer.get_weights()
            layers.append((jnp.asarray(kernel), jnp.asarray(bias), layer.activation.__name__))
        return layers

    def _network(self, x):
        """
        Evaluate the network using JAX operations.
        Arguments:
            x: Input parameters, scaled to [0, 1].
        Returns:
            The raw network output before inverse normalization.
        """
        for kernel, bias, activation in self.layers:
            x = x @ kernel + bias
            if activation == "relu":
                x = jnp.maximum(x, 0)
            elif activation != "linear":
                raise ValueError(f"Unsupported activation: {activation}")
        return x

    def inverse_norm(self, y):
        """
        Apply the inverse normalization to the network output.
        Arguments:
            y: Raw network output.
        Returns:
            The inverse-normalized output.
        """
        power, multiplier, use_exp = self._postprocess
        if use_exp:
            return jnp.exp(y * self.std + self.mean) / (self.r ** power) * multiplier
        else:
            return (y * self.std + self.mean) / (self.r ** power) * multiplier

    def make_predict(self, target_r=None):
        """Return a pure function params -> prediction, to jit once."""

        if target_r is not None:
            target_r = jnp.asarray(target_r)
            log_target = jnp.log10(target_r)
            log_native = jnp.log10(self.r)

        @jit
        def predict(params):
            single = params.ndim == 1 # static: shapes are known at trace time
            p = jnp.atleast_2d(params)
            scaled_params = (p - self.bounds[:, 0]) / (self.bounds[:, 1] - self.bounds[:, 0])
            network_output = self._network(scaled_params)
            out = self.inverse_norm(network_output)
            if target_r is not None:
                # Interpolate to target_r using jnp.interp, which is 1-D, so we vmap it over rows
                out = vmap(lambda row: jnp.interp(log_target, log_native, row))(out)
            return out[0] if single else out
            
        return predict

    def get_predict(self, target_r=None):
        """Return a cached jitted predict function for this target_r."""
        if target_r is None:
            key = None
        else:
            target_r = np.asarray(target_r, dtype=float)
            key = (target_r.shape, target_r.tobytes())
        if key not in self._predict_cache:
            self._predict_cache[key] = self.make_predict(target_r)
        return self._predict_cache[key]

    def get_clustering(self, params, target_r=None):
        """
        Get the clustering prediction for the given parameters.
        Arguments:
            params: Input parameters, shape (n_samples, n_params) or (n_params,).
            target_r: Optional target r value for interpolation.
        Returns:
            The clustering prediction, shape (n_samples, n_r) or (n_r,) if single input.
        """
        return self.get_predict(target_r)(jnp.asarray(params))