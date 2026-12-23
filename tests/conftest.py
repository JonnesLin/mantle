# SPDX-License-Identifier: LicenseRef-MITNC-1.0
import shutil

import pytest
from lab import Lab


@pytest.fixture(scope="session")
def lab(tmp_path_factory, request):
    """One workspace for all tests; removed when they have all passed."""
    tmp = tmp_path_factory.mktemp("mantle")
    yield Lab(tmp)
    if not request.session.testsfailed:
        shutil.rmtree(tmp, ignore_errors=True)
