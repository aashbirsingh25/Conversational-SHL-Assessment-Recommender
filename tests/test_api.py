import pytest
from fastapi.testclient import TestClient
from app.main import app
from app.models import ChatResponse

client = TestClient(app)

def test_health_endpoint():
    with TestClient(app) as client:
        response = client.get("/health")
        assert response.status_code == 200
        assert response.json() == {"status": "ok"}

def test_chat_endpoint_empty_messages():
    with TestClient(app) as client:
        response = client.post("/chat", json={"messages": []})
        assert response.status_code in (400, 422)

def test_chat_schema_compliance():
    with TestClient(app) as client:
        response = client.post(
            "/chat", 
            json={"messages": [{"role": "user", "content": "hello"}]}
        )
        assert response.status_code == 200
        
        data = response.json()
        assert "reply" in data
        assert "recommendations" in data
        assert "end_of_conversation" in data
        
        validated = ChatResponse(**data)
        assert isinstance(validated.reply, str)
        assert isinstance(validated.recommendations, list)
        assert isinstance(validated.end_of_conversation, bool)
