from fastapi import FastAPI
from fastapi.responses import HTMLResponse
from pydantic import BaseModel
from openai import OpenAI
from dotenv import load_dotenv
import uvicorn
import os

load_dotenv()

app = FastAPI()

client = OpenAI(
    base_url="https://models.inference.ai.azure.com",
    api_key=os.getenv("GITHUB_TOKEN")
)

class InfraRequest(BaseModel):
    cloud: str
    request: str

@app.get("/", response_class=HTMLResponse)
async def home():
    with open("index.html", "r", encoding="utf-8") as f:
        return f.read()

@app.post("/generate")
async def generate(req: InfraRequest):
    terraform = client.chat.completions.create(
        model="gpt-4o",
        messages=[
            {"role": "system", "content": f"You are a Terraform expert for {req.cloud}. Generate complete production-ready Terraform code. Return ONLY terraform code."},
            {"role": "user", "content": req.request}
        ],
        max_tokens=2000
    )
    cost = client.chat.completions.create(
        model="gpt-4o",
        messages=[
            {"role": "system", "content": f"You are a cloud cost expert. Estimate monthly costs for {req.cloud} infrastructure. Return a simple table with Total at end."},
            {"role": "user", "content": req.request}
        ],
        max_tokens=500
    )
    security = client.chat.completions.create(
        model="gpt-4o",
        messages=[
            {"role": "system", "content": "You are a cloud security expert. Review infrastructure and list CRITICAL, HIGH, MEDIUM issues and recommendations."},
            {"role": "user", "content": req.request}
        ],
        max_tokens=500
    )
    return {
        "terraform": terraform.choices[0].message.content,
        "cost": cost.choices[0].message.content,
        "security": security.choices[0].message.content
    }

if __name__ == "__main__":
    uvicorn.run(app, host="0.0.0.0", port=8000)