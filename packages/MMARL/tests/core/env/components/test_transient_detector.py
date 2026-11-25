"""暂态判定器测试"""

from mmarl.framework.core.env.components.transient.detector import TransientDetector
from mmarl.framework.core.env.components.transient.config import TransientDetectorConfig


def test_detector_initializing():
    detector = TransientDetector(TransientDetectorConfig(window_size=4))
    phase = detector.detect([1.0, 2.0], [0.1, 0.2])
    assert phase == "initializing"


def test_detector_collapse_out_of_bounds():
    cfg = TransientDetectorConfig(window_size=4, safe_range=(-1.0, 1.0))
    detector = TransientDetector(cfg)

    phase = detector.detect([0.0, 0.0, 0.0, 5.0], [0.0, 0.0, 0.0, 0.0])
    assert phase == "collapse"


def test_detector_steady():
    cfg = TransientDetectorConfig(
        window_size=4,
        delta_steady=0.5,
        delta_collapse=10.0,
        jerk_threshold=0.2,
        safe_range=(-10.0, 10.0),
    )
    detector = TransientDetector(cfg)

    states = [1.0, 0.5, 0.2, 0.1]
    derivatives = [0.1, 0.1, 0.1, 0.1]

    phase = detector.detect(states, derivatives)
    assert phase == "steady"


def test_detector_transient():
    cfg = TransientDetectorConfig(
        window_size=4,
        delta_steady=0.1,
        delta_collapse=10.0,
        jerk_threshold=0.2,
        safe_range=(-10.0, 10.0),
    )
    detector = TransientDetector(cfg)

    states = [0.0, 0.0, 0.0, 0.0]
    derivatives = [1.0, 1.0, 1.0, 1.0]

    phase = detector.detect(states, derivatives)
    assert phase == "transient"


def test_phase_to_code():
    assert TransientDetector.phase_to_code("steady") == 0
    assert TransientDetector.phase_to_code("transient") == 1
    assert TransientDetector.phase_to_code("collapse") == 2
    assert TransientDetector.phase_to_code("initializing") == -1
