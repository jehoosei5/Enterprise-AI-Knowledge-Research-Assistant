from fastapi import FastAPI

app = FastAPI(title="Enterprise AI Knowledge & Research Assistant")


@app.get("/health")
def health() -> dict[str, str]:
    return {"status": "ok"}
