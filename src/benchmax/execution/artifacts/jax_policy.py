"""Store JAX policies as plain arrays with the shared NPZ codec helpers."""

import math
import zipfile
from itertools import pairwise

import numpy as np

from benchmax.execution.artifacts.arrays import _inspect_tensor_archive, _read_tensor_array, _write_array_policy
from benchmax.execution.artifacts.interface import _load_policy_game, _PolicyInterface
from benchmax.execution.artifacts.policies import DEFAULT_MAX_POLICY_TENSOR_BYTES, ArtifactError
from benchmax.execution.specs import _policy_game_document

POLICY_FORMAT = "benchmax.jax-policy.npz"
REQUIRES_TRAINING = False


def supports(profile):
    if type(profile).__module__ != "benchmax.policy_jax":
        return False
    from benchmax.policy_jax import JAXPolicy

    return isinstance(profile, JAXPolicy)


def write_policy(profile, source, destination):
    import jax
    from flax.traverse_util import flatten_dict

    # Copy the whole tree to the host once, then slice out each player's weights.
    params = jax.device_get(profile.params)
    arrays = {(player, name): value[index]
              for name, value in flatten_dict(params, sep="/").items()
              for index, (player, _, _) in enumerate(profile.interface.players)}
    return _write_array_policy(arrays, source, destination, profile.interface, POLICY_FORMAT,
                               annotations=profile._artifact_annotations, width=profile.model.width)


def _inspect(path, manifest, max_tensor_bytes):
    interface = _PolicyInterface.from_document(manifest.get("policy_interface"))
    width = manifest.get("width")
    if type(width) is not int or width <= 0 or manifest.get("state_values") != []:
        raise ArtifactError("invalid JAX policy architecture")
    tensor_path, entries = _inspect_tensor_archive(path, manifest, max_tensor_bytes=max_tensor_bytes)
    if len({(shape, len(actions)) for _, shape, actions in interface.players}) != 1:
        raise ArtifactError("JAX policies require homogeneous player interfaces")
    expected = {}
    for player, shape, actions in interface.players:
        widths = (math.prod(shape) + 1, width, width, len(actions))
        for layer, (incoming, outgoing) in enumerate(pairwise(widths)):
            expected[player, f"params/Dense_{layer}/kernel"] = (incoming, outgoing)
            expected[player, f"params/Dense_{layer}/bias"] = (outgoing,)
    if {(entry.player, entry.state_name) for entry in entries} != set(expected):
        raise ArtifactError("JAX policy parameters do not match its architecture")
    for entry in entries:
        if entry.shape != expected[entry.player, entry.state_name] or entry.dtype != np.dtype("float32"):
            raise ArtifactError("JAX policy parameter shape or dtype does not match its architecture")
    return tensor_path, entries, interface


def validate_policy_document(path, manifest, *, max_tensor_bytes=DEFAULT_MAX_POLICY_TENSOR_BYTES):
    _inspect(path, manifest, max_tensor_bytes)


def load_policy_document(path, manifest, source, *, expected_game, max_tensor_bytes=DEFAULT_MAX_POLICY_TENSOR_BYTES):
    tensor_path, entries, interface = _inspect(path, manifest, max_tensor_bytes)
    if _policy_game_document(source.game) != _policy_game_document(expected_game):
        raise ArtifactError(f"JAX policy is incompatible with game {expected_game.name!r}")
    if interface != _PolicyInterface.from_game(_load_policy_game(expected_game)):
        raise ArtifactError("JAX policy interface does not match the game")

    import jax.numpy as jnp
    from flax.traverse_util import unflatten_dict

    from benchmax.policy_jax import JAXPolicy

    try:
        with zipfile.ZipFile(tensor_path) as archive:
            arrays = {(entry.player, entry.state_name): _read_tensor_array(archive, entry) for entry in entries}
    except (OSError, ValueError, zipfile.BadZipFile) as error:
        raise ArtifactError(f"cannot read JAX policy tensors: {error}") from error
    if any(not np.isfinite(array).all() for array in arrays.values()):
        raise ArtifactError("JAX policy parameters must be finite")
    names = sorted({entry.state_name for entry in entries})
    params = {name: jnp.asarray(np.stack([arrays[p, name] for p, _, _ in interface.players])) for name in names}
    return JAXPolicy(unflatten_dict(params, sep="/"), interface, manifest["width"])
