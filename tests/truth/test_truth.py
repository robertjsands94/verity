"""pytest entry point for the Truth Suite. `python3 -m tests.truth` prints the report."""
import pytest

from tests.truth.cases import CASES


@pytest.mark.parametrize('case', CASES, ids=[c.__name__ for c in CASES])
def test_truth(case):
    case()
