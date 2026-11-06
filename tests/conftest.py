import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).parent))

from synthetic import make_catalogue  # noqa: E402


@pytest.fixture(scope="session")
def catalogue():
    return make_catalogue(n_object=2000, n_field=4000, seed=1)
