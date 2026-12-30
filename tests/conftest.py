import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).parent))

from solver.device import NoGPU, start
from solver.settings import Settings


@pytest.fixture(scope="session", params=["gpu", "cpu"])
def engine(request):
    """A test that asks for this runs twice, once on each device."""
    try:
        return start(request.param, Settings())[0]
    except NoGPU as reason:
        pytest.skip(f"the GPU cannot be used: {reason}")
