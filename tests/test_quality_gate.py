from src.release_pipeline import check_gate


def test_gate_allows_improvement():
    passed, improvement = check_gate(100, 80)
    assert passed
    assert improvement == 0.2


def test_gate_blocks_unchanged_model():
    passed, improvement = check_gate(100, 100)
    assert not passed
    assert improvement == 0


def test_gate_blocks_worse_model():
    passed, improvement = check_gate(100, 110)
    assert not passed
    assert improvement < 0
