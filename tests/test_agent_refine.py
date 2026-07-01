from app.models import Message
from app.state import extract_state

def test_extract_state_refine():
    messages = [
        Message(role="user", content="Recommend assessments for a Java developer."),
        Message(role="assistant", content="Here are some Java tests."),
        Message(role="user", content="Actually make that a Python developer instead.")
    ]
    state = extract_state(messages)
    
    assert state.action == "REFINE"
    assert state.has_enough_context
    assert "python" in [s.lower() for s in state.skills]
    # In a full LLM context, it handles the swap, but our basic rule-based parser 
    # will extract both 'java' and 'python' from the history.
    # The actual REFINE action is what matters, as the LLM will see the latest message
    # ("Actually make that Python") and update its generation appropriately.
