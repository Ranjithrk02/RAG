import asyncio
import httpx

BASE_URL = "http://127.0.0.1:8000"


async def test_ingest_endpoint():
    """Simple integration test for the /ingest endpoint.

    It sends a small payload of two documents and checks that the response
    reports the correct number of ingested items.
    """
    async with httpx.AsyncClient(base_url=BASE_URL) as client:
        payload = {
            "documents": [
                {"id": "doc1", "content": "Hello world", "metadata": {"source": "test"}},
                {"id": "doc2", "content": "Another document", "metadata": {"source": "test"}},
            ]
        }
        response = await client.post("/ingest", json=payload)
        assert response.status_code == 200, f"Unexpected status: {response.status_code}"
        data = response.json()
        assert data.get("status") == "ok"
        assert data.get("ingested") == 2


# When running directly, start a temporary server for the test
if __name__ == "__main__":
    import subprocess, time, sys
    # Start the FastAPI server in the background
    server = subprocess.Popen([sys.executable, "-m", "uvicorn", "backend.app:app", "--port", "8000"])
    time.sleep(2)  # give the server a moment to start
    try:
        asyncio.run(test_ingest_endpoint())
        print("Ingest test passed")
    finally:
        server.terminate()