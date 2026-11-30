"""FastAPI application: JSON API + a lightweight SOC analyst dashboard.

Endpoints
---------
* ``GET  /``                 - HTML dashboard (paste an email, see the verdict)
* ``POST /classify``         - form submit from the dashboard
* ``POST /api/classify``     - JSON ``{subject, body, sender, ...}``
* ``POST /api/classify-eml`` - raw ``.eml`` text (``text/plain``)
* ``GET  /api/categories``   - supported categories
* ``GET  /api/health``       - liveness + whether the model is loaded
"""

from __future__ import annotations

import html
from functools import lru_cache
from pathlib import Path

from fastapi import FastAPI, Form, HTTPException, Request
from fastapi.responses import HTMLResponse, JSONResponse
from fastapi.templating import Jinja2Templates
from pydantic import BaseModel, Field, model_validator

from .classifier import Classification, EmailThreatClassifier
from .config import get_config
from .email_parser import EmailParseError, parse_email_dict
from .model import CATEGORIES, ModelError

TEMPLATES_DIR = Path(__file__).resolve().parent / "templates"

CATEGORY_STYLES = {
    "legitimate": "#1a7f37",
    "spam": "#9a6700",
    "phishing": "#bc4c00",
    "scam": "#bc4c00",
    "bec": "#cf222e",
    "malicious": "#cf222e",
}


class EmailRequest(BaseModel):
    """Validated JSON payload for a single email classification."""

    sender: str = Field(default="", max_length=320)
    display_name: str = Field(default="", max_length=320)
    subject: str = Field(default="", max_length=2000)
    body: str = Field(default="", max_length=100_000)
    attachments: list[str] = Field(default_factory=list, max_length=50)

    @model_validator(mode="after")
    def _require_content(self) -> EmailRequest:
        if not self.subject.strip() and not self.body.strip():
            raise ValueError("either 'subject' or 'body' must be provided")
        return self


@lru_cache(maxsize=1)
def get_classifier() -> EmailThreatClassifier:
    """Load the trained model once (cached). Raises if not trained yet."""
    cfg = get_config()
    return EmailThreatClassifier.load(cfg.model_path)


def create_app() -> FastAPI:
    app = FastAPI(
        title="AI Email Threat Detection",
        description="Classify emails as legitimate, phishing, BEC, spam, scam or malicious.",
        version="1.0.0",
    )
    templates = Jinja2Templates(directory=str(TEMPLATES_DIR))
    cfg = get_config()

    def _classifier_or_503() -> EmailThreatClassifier:
        try:
            return get_classifier()
        except ModelError as exc:
            raise HTTPException(status_code=503, detail=str(exc)) from exc

    @app.get("/api/health")
    def health() -> dict:
        model_loaded = True
        detail = "ok"
        try:
            get_classifier()
        except ModelError as exc:
            model_loaded = False
            detail = str(exc)
        return {"status": "ok", "model_loaded": model_loaded, "detail": detail}

    @app.get("/api/categories")
    def categories() -> dict:
        return {"categories": CATEGORIES}

    @app.post("/api/classify")
    def classify(req: EmailRequest) -> JSONResponse:
        _enforce_size(req.subject, req.body)
        classifier = _classifier_or_503()
        try:
            email = parse_email_dict(req.model_dump())
        except EmailParseError as exc:
            raise HTTPException(status_code=422, detail=str(exc)) from exc
        result = classifier.classify(email)
        return JSONResponse(result.to_dict())

    @app.post("/api/classify-eml")
    async def classify_eml(request: Request) -> JSONResponse:
        raw = (await request.body()).decode("utf-8", errors="replace")
        if len(raw) > cfg.max_email_bytes:
            raise HTTPException(status_code=413, detail="email too large")
        classifier = _classifier_or_503()
        try:
            result = classifier.classify_eml(raw)
        except EmailParseError as exc:
            raise HTTPException(status_code=422, detail=str(exc)) from exc
        return JSONResponse(result.to_dict())

    @app.get("/", response_class=HTMLResponse)
    def dashboard(request: Request) -> HTMLResponse:
        model_ready = True
        error = ""
        try:
            get_classifier()
        except ModelError as exc:
            model_ready = False
            error = str(exc)
        return templates.TemplateResponse(
            request,
            "dashboard.html",
            {
                "result": None,
                "subject": "",
                "body": "",
                "sender": "",
                "model_ready": model_ready,
                "error": error,
                "styles": CATEGORY_STYLES,
            },
        )

    @app.post("/classify", response_class=HTMLResponse)
    def dashboard_classify(
        request: Request,
        subject: str = Form(default=""),
        body: str = Form(default=""),
        sender: str = Form(default=""),
    ) -> HTMLResponse:
        error = ""
        result: Classification | None = None
        if not subject.strip() and not body.strip():
            error = "Please provide a subject or body."
        elif len(subject) + len(body) > cfg.max_email_bytes:
            error = "Email content is too large."
        else:
            try:
                classifier = get_classifier()
                email = parse_email_dict(
                    {"subject": subject, "body": body, "sender": sender}
                )
                result = classifier.classify(email)
            except (ModelError, EmailParseError) as exc:
                error = str(exc)
        return templates.TemplateResponse(
            request,
            "dashboard.html",
            {
                "result": result.to_dict() if result else None,
                "subject": html.unescape(subject),
                "body": html.unescape(body),
                "sender": html.unescape(sender),
                "model_ready": True,
                "error": error,
                "styles": CATEGORY_STYLES,
            },
        )

    def _enforce_size(subject: str, body: str) -> None:
        if len(subject.encode("utf-8")) + len(body.encode("utf-8")) > cfg.max_email_bytes:
            raise HTTPException(status_code=413, detail="email too large")

    return app


app = create_app()
