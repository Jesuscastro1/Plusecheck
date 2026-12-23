import numpy as np

from tools.research.v41_events import detect, fuse, locate, score


def test_duplicate_detections():
    truth = [(0.2, 0.22, 0, 8000)]
    event = (0.2, 0.22, 0, 8000, 1000)
    assert len(score([event, event], truth)) == 1
    assert not score([event], [(1, 1.1, 0, 8000)])


def test_short_and_long():
    assert fuse([(0.2, 0.22), (0.4, 0.43), (0.72, 0.75)], [(0.4, 0.65), (0.69, 0.96)]) == [
        (0.2, 0.22),
        (0.4, 0.96),
    ]
    x = np.zeros(80000, dtype=np.float32)
    x[16000:16320] = 0.1
    predicted = locate(x, detect(x, 0.0001))
    assert len(score(predicted, [(1, 1.02, 0, 8000)])) == 1
