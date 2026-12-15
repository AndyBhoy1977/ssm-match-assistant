"""One command for all the test data: GPS, lineup, tags and the test video.

    python tools/make_sample_data.py            # everything (~1 min)
    python tools/make_sample_data.py --no-video # GPS/lineup/tags only (~5 s)
"""
import argparse
import sys
from pathlib import Path

HERE = Path(__file__).parent
sys.path.insert(0, str(HERE))

import make_sample_context  # noqa: E402
import make_sample_gps  # noqa: E402
import make_test_video  # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument("--out", default=str(HERE.parent / "sample_data"))
ap.add_argument("--no-video", action="store_true")
a = ap.parse_args()
out = Path(a.out)
make_sample_gps.main(out)
make_sample_context.main(out)
if not a.no_video:
    print("Making test video (about a minute)...")
    make_test_video.main(out / "test_match.mp4")
