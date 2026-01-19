from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse
from pydantic import BaseModel
import os
import torch
from transformers import AutoTokenizer, AutoModelForCausalLM, BitsAndBytesConfig
from typing import Optional
import markdown
from reportlab.lib.pagesizes import letter
from reportlab.pdfgen import canvas
import tempfile
import json
from textwrap import wrap
from markdown_it import MarkdownIt
from bs4 import BeautifulSoup


# ==== FastAPI App ====
app = FastAPI(title="Code Repair & Documentation API", version="1.0.0")

# CORS middleware
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# ==== Request Models ====
class CodeRequest(BaseModel):
    code: str
    language: str = "python"

class DocumentationRequest(BaseModel):
    code: str
    language: str = "python"
    format: str = "markdown"  # or "pdf"

# ==== MODEL SETUP ====
MODEL_PATH = "../models/DeepSeek-Coder-1.3B-Instruct"




def load_model():
    """Load the model once at startup"""
    if not os.path.exists(MODEL_PATH):
        raise RuntimeError(f"Model not found at {MODEL_PATH}. Ensure the model folder exists.")
    
    print("🔧 Loading DeepSeek-Coder 1.3B Instruct model...")

    bnb_config = BitsAndBytesConfig(
        load_in_4bit=True,
        bnb_4bit_compute_dtype=torch.bfloat16,
        bnb_4bit_use_double_quant=True,
        bnb_4bit_quant_type="nf4"
    )

    tokenizer = AutoTokenizer.from_pretrained(MODEL_PATH, local_files_only=True)
    model = AutoModelForCausalLM.from_pretrained(
        MODEL_PATH,
        quantization_config=bnb_config,
        device_map="auto",
        local_files_only=True,
        trust_remote_code=True
    )

    print(f"✅ Model loaded on: {model.device}")
    print(">>> DEVICE CHECK:", model.device)
    print(">>> CUDA AVAILABLE:", torch.cuda.is_available())
    print(">>> GPU NAME:", torch.cuda.get_device_name(0) if torch.cuda.is_available() else "NO GPU")
    return tokenizer, model

try:
    tokenizer, model = load_model()
    MODEL_LOADED = True
except Exception as e:
    print(f"❌ Failed to load model: {e}")
    MODEL_LOADED = False
    tokenizer, model = None, None

# ==== AI FUNCTIONS ====
def repair_code(code: str, lang: str = "python"):
    if not MODEL_LOADED:
        raise RuntimeError("Model not loaded.")
    
    prompt = f"""### Language: {lang}
### Buggy Code:
{code}

### Task:
Analyze and fix all syntax and logical bugs in the above code.
Provide the corrected code and explain the fixes clearly.
### Response:
"""
    inputs = tokenizer(prompt, return_tensors="pt").to(model.device)

    with torch.no_grad():
        outputs = model.generate(
            **inputs,
            max_new_tokens=600,
            temperature=0.3,
            top_p=0.9,
            pad_token_id=tokenizer.eos_token_id,
            do_sample=True
        )

    result = tokenizer.decode(outputs[0], skip_special_tokens=True)
    return result.split("### Response:")[-1].strip()

def generate_documentation(code: str, lang: str = "python"):
    if not MODEL_LOADED:
        raise RuntimeError("Model not loaded.")
    
    prompt = f"""### Language: {lang}
### Code:
{code}

### Task:
Generate detailed documentation for the above code.
Include:
- Purpose
- Function/method explanations
- Parameters & return values
- Structure overview
- Usage examples
- Notes

Format in Markdown.
### Response:
"""
    inputs = tokenizer(prompt, return_tensors="pt").to(model.device)

    with torch.no_grad():
        outputs = model.generate(
            **inputs,
            max_new_tokens=800,
            temperature=0.2,
            top_p=0.9,
            pad_token_id=tokenizer.eos_token_id,
            do_sample=True
        )

    result = tokenizer.decode(outputs[0], skip_special_tokens=True)
    return result.split("### Response:")[-1].strip()

# ==== PDF GENERATION (ReportLab) ====
def markdown_to_pdf(markdown_text: str) -> str:
    """
    Converts Markdown → clean plain text → professional PDF
    """

    # Convert markdown → HTML
    md = MarkdownIt()
    html = md.render(markdown_text)

    # Strip HTML safely
    soup = BeautifulSoup(html, "html.parser")
    text = soup.get_text("\n")

    # Create temp PDF
    temp = tempfile.NamedTemporaryFile(delete=False, suffix=".pdf")
    pdf_path = temp.name
    temp.close()

    c = canvas.Canvas(pdf_path, pagesize=letter)
    width, height = letter

    x_margin = 40
    y_margin = 50
    y = height - y_margin
    line_height = 14

    for line in text.split("\n"):
        line = line.strip()
        if not line:
            y -= line_height
            continue

        wrapped_lines = wrap(line, 90)
        for wrap_line in wrapped_lines:
            if y < y_margin:
                c.showPage()
                y = height - y_margin
            c.drawString(x_margin, y, wrap_line)
            y -= line_height

    c.save()
    return pdf_path


# ==== API ROUTES ====
'''
@app.post("/api/document")
async def generate_documentation_endpoint(request: DocumentationRequest):
    try:
        if not MODEL_LOADED:
            raise HTTPException(503, "Model not loaded.")

        documentation = generate_documentation(request.code, request.language)

        if request.format == "pdf":
            pdf_path = markdown_to_pdf(documentation)
            return FileResponse(pdf_path, media_type="application/pdf", filename="documentation.pdf")

        return {
            "status": "success",
            "documentation": documentation,
            "format": "markdown",
        }

    except Exception as e:
        raise HTTPException(500, f"Error generating documentation: {str(e)}")  '''

class PDFRequest(BaseModel):
    buggy_code: str
    fixed_code: str
    explanation: Optional[str] = None



@app.post("/api/repair")
async def repair_code_endpoint(request: CodeRequest):
    try:
        repaired = repair_code(request.code, request.language)
        return {
            "status": "success",
            "repaired_code": repaired,
            "language": request.language,
        }
    except Exception as e:
        raise HTTPException(500, f"Error: {str(e)}")

@app.get("/api/health")
async def health():
    return {
        "status": "healthy" if MODEL_LOADED else "unhealthy",
        "model_loaded": MODEL_LOADED,
    }

@app.post("/api/export/pdf")
async def export_pdf(request: PDFRequest):
    content = f"""
ORIGINAL BUGGY CODE
-------------------
{request.buggy_code}

REPAIRED CODE
-------------
{request.fixed_code}

EXPLANATION
-----------
{request.explanation or "No explanation provided."}
"""
    pdf_path = markdown_to_pdf(content)
    return FileResponse(
        pdf_path,
        media_type="application/pdf",
        filename="documentation.pdf"
    )

@app.on_event("startup")
async def print_routes():
    print("\n=== REGISTERED ROUTES ===")
    for route in app.routes:
        print(route.path)
    print("========================\n")



if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host="0.0.0.0", port=8000, log_level="info")
