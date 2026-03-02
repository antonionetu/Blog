import logging
from pathlib import Path

import httpx
from fastapi import FastAPI
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

app = FastAPI()

STATIC_DIR = Path(__file__).parent / "static"
OLLAMA_URL = "http://localhost:11434"


class ChatRequest(BaseModel):
    model: str
    messages: list[dict]


@app.get("/")
async def serve_index():
    return FileResponse(STATIC_DIR / "index.html")


@app.get("/api/models")
async def list_models():
    """Lista modelos instalados no Ollama."""
    try:
        async with httpx.AsyncClient() as client:
            res = await client.get(f"{OLLAMA_URL}/api/tags", timeout=5)
            data = res.json()
            models = [
                {"id": m["name"], "name": m["name"]}
                for m in data.get("models", [])
            ]
            return models
    except Exception as e:
        logger.error(f"Erro ao listar modelos: {e}")
        return []


@app.post("/api/chat")
async def chat(req: ChatRequest):
    logger.info(f"Chamando {req.model} com {len(req.messages)} mensagens")

    try:
        async with httpx.AsyncClient() as client:
            res = await client.post(
                f"{OLLAMA_URL}/api/chat",
                json={
                    "model": req.model,
                    "messages": req.messages,
                    "stream": False,
                },
                timeout=120,
            )
            data = res.json()

            if "error" in data:
                return {"error": data["error"]}

            content = data["message"]["content"]
            logger.info(f"Resposta de {req.model}: {content[:100]}...")
            return {"content": content}
    except httpx.ConnectError:
        return {"error": "Ollama nao esta rodando. Execute: ollama serve"}
    except Exception as e:
        logger.error(f"Erro chamando {req.model}: {e}")
        return {"error": str(e)}


app.mount("/static", StaticFiles(directory=str(STATIC_DIR)), name="static")

if __name__ == "__main__":
    import uvicorn

    uvicorn.run(app, host="0.0.0.0", port=8001)
