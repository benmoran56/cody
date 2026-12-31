from cody.runtime.cancel import CancelToken, AgentCancelled


def test_cancel_token():
    t = CancelToken()
    assert not t.is_cancelled
    t.cancel()
    assert t.is_cancelled
    try:
        t.raise_if_cancelled()
    except AgentCancelled:
        pass
    else:
        raise AssertionError("expected AgentCancelled")
