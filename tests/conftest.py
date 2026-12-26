"""What every test gets: a TrustLayer home that isn't yours."""

from collections.abc import Iterator

import pytest


@pytest.fixture(scope="session", autouse=True)
def a_home_of_their_own(tmp_path_factory: pytest.TempPathFactory) -> Iterator[None]:
    """Keep the tests out of ~/.trustlayer, where the commands look unless they're told
    otherwise."""
    with pytest.MonkeyPatch.context() as patch:
        patch.setenv("TRUSTLAYER_HOME", str(tmp_path_factory.mktemp("home")))
        yield
