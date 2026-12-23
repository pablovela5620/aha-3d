import json

import numpy as np

from aha3d.video_input.geometry_support.structure_patches import patch_roi, select_patch


def test_patch_report_is_plain_json():
    """The SAM 3 worker prints this report. NumPy 2.5 returns np.int64 from count_nonzero."""
    roi = patch_roi((40, 40), [4, 4, 36, 36])
    mask = np.ones((40, 40), bool)
    selected, report, _ = select_patch([dict(mask=mask, score=.9)], [dict(mask=mask, score=.8)], roi)
    assert np.array_equal(selected, roi)
    assert json.loads(json.dumps(report))['partial_evidence'] is False
