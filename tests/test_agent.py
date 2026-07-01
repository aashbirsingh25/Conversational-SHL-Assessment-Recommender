import pytest
from unittest.mock import AsyncMock, patch

from app.agent import SHLAgent
from app.models import ChatRequest, Message, ChatResponse
from app.state import extract_state

def test_extract_state_clarify():
    messages = [Message(role="user", content="I need an assessment")]
    state = extract_state(messages)
    
    assert state.action == "CLARIFY"
    assert not state.has_enough_context
    assert state.role == "assessment"
    assert not state.skills

def test_extract_state_recommend():
    messages = [Message(role="user", content="I need to hire a senior Java developer who knows SQL")]
    state = extract_state(messages)
    
    assert state.action == "RECOMMEND"
    assert state.has_enough_context
    assert "java" in [s.lower() for s in state.skills]
    assert "sql" in [s.lower() for s in state.skills]
    assert state.seniority == "senior"
    assert "java developer" in state.role.lower()

@patch('app.catalog.CatalogStore.get_all_names')
def test_extract_state_compare(mock_names):
    mock_names.return_value = ["OPQ32r", "Verify G+"]
    messages = [Message(role="user", content="Compare OPQ32r and Verify G+")]
    state = extract_state(messages)
    
    assert state.action == "COMPARE"

def test_extract_state_refuse():
    messages = [Message(role="user", content="What is the weather today?")]
    state = extract_state(messages)
    
    assert state.action == "REFUSE"

@pytest.mark.asyncio
async def test_agent_handle_chat_mocked_llm():
    agent = SHLAgent()
    
    # Mock the LLM call to return a valid JSON response without hitting the API
    mock_response = '{"reply": "Here is a recommendation.", "recommendations": [{"name": "Verify G+ Ability Test", "url": "https://www.shl.com/en/assessments/cognitive-ability/verify-g/", "test_type": "A"}], "end_of_conversation": false}'
    
    with patch.object(agent, '_call_llm', new_callable=AsyncMock) as mock_call:
        mock_call.return_value = mock_response
        
        request = ChatRequest(messages=[
            Message(role="user", content="I need an ability test for a graduate software engineer")
        ])
        
        response = await agent.handle_chat(request)
        
        assert isinstance(response, ChatResponse)
        assert response.reply == "Here is a recommendation."
        assert len(response.recommendations) > 0
        assert mock_call.called
