"""CPU randomness stored as weights-only-loadable checkpoint values."""
from __future__ import annotations
import random
import numpy as np
import torch


def capture_random_state() -> dict:
    numpy=np.random.get_state()
    return dict(torch_cpu=torch.get_rng_state().clone(),python=random.getstate(),
                numpy_algorithm=numpy[0],numpy_keys=torch.from_numpy(numpy[1].astype(np.int64)),
                numpy_position=int(numpy[2]),numpy_has_gauss=int(numpy[3]),numpy_cached_gaussian=float(numpy[4]))


def restore_random_state(state: dict) -> None:
    keys=state['numpy_keys'].detach().cpu().numpy()
    if keys.shape!=(624,) or np.any(keys<0) or np.any(keys>np.iinfo(np.uint32).max):
        raise ValueError('Global NumPy random state keys are invalid')
    numpy=(state['numpy_algorithm'],keys.astype(np.uint32),state['numpy_position'],
           state['numpy_has_gauss'],state['numpy_cached_gaussian'])
    # Check each state using independent generators before global mutation.
    test_numpy=np.random.RandomState();test_numpy.set_state(numpy)
    test_python=random.Random();test_python.setstate(state['python'])
    test_torch=torch.Generator();test_torch.set_state(state['torch_cpu'])
    np.random.set_state(numpy);random.setstate(state['python']);torch.set_rng_state(state['torch_cpu'])
