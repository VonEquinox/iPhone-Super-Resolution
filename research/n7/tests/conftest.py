"""Behavior fixtures; keep temporary files and pytest bookkeeping off the volume."""
import os
from pathlib import Path

import pytest
import torch

from reference.network import N7Config


def pytest_configure(config):
    config.addinivalue_line("markers", "slow: run a full numerical loss optimization")
    # Both independent suites intentionally contain test_unfold.py.
    config.option.importmode = "importlib"
    if config.option.basetemp is None:
        config.option.basetemp = str(Path("/tmp/n7-codex/work/pipeline-fix") / f"pytest-{os.getpid()}")


@pytest.fixture(scope="session", autouse=True)
def bounded_cpu_threads():
    previous = torch.get_num_threads()
    torch.set_num_threads(min(previous, 4))
    yield
    torch.set_num_threads(previous)


@pytest.fixture
def tiny_config():
    return N7Config(widths=(4, 6, 8, 10, 12), encoder=(1, 0, 0, 0), middle=0,
                    decoder=(1, 0, 0, 0), detail_width=4, frame_width=4, frame_layers=1)


@pytest.fixture
def burst_factory():
    def make(batch=2, frames=3, height=64, width=64, seed=41):
        g = torch.Generator().manual_seed(seed)
        raw = torch.rand(batch, frames, height, width, generator=g) * .4 - .02
        kinds = torch.randint(0, 9, raw.shape, generator=g).clamp(max=3).to(torch.uint8)
        kinds = torch.where(torch.rand(raw.shape, generator=g) < .9, 0, kinds).to(torch.uint8)
        flow = torch.rand(batch, frames, (height + 15) // 16, (width + 15) // 16, 2, generator=g) * 3 - 1.5
        flow[:, 0] = 0
        cfa = torch.tensor([[0, 1, 1, 2], [1, 0, 2, 1], [1, 2, 0, 1], [2, 1, 1, 0]])
        return dict(raw=raw, kinds=kinds, flow=flow, cfa=cfa[torch.arange(batch) % 4],
                    reliability=torch.rand(batch, frames, height // 2, width // 2, generator=g),
                    noise_alpha=torch.rand(batch, frames, 4, generator=g) * 4e-4 + 1e-4,
                    noise_beta=torch.rand(batch, frames, 4, generator=g) * 1e-6 + 1e-6)
    return make


@pytest.fixture
def night_flat_factory(burst_factory):
    """Independent Poisson plus Gaussian read noise; no clipping or spatial smoothing."""
    def make(batch=2, height=128, width=128, seed=303, level=.004):
        e = burst_factory(batch=batch, frames=7, height=height, width=width)
        alpha, beta = 5.552230342741936e-4, 1.113266080210451e-6
        g = torch.Generator().manual_seed(seed)
        e["raw"] = torch.poisson(torch.full_like(e["raw"], level / alpha), generator=g) * alpha
        e["raw"] += torch.randn(e["raw"].shape, generator=g) * beta ** .5
        e["noise_alpha"].fill_(alpha)
        e["noise_beta"].fill_(beta)
        e["kinds"].zero_()
        e["flow"].zero_()
        e["reliability"].fill_(1)
        return e
    return make
