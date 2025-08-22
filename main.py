"""
Agent: Perception -> Reasoning -> Action Executor with Async, Structured, Non-Blocking Logging

Requirements:
  pip install httpx[http2] beautifulsoup4 lxml tenacity

Usage:
  python agent.py
  (or import Agent and call await agent.run(...))

Ethics/Compliance:
  - Respect target site ToS & robots.txt.
  - Only scrape what you're allowed to.
"""

import asyncio
import base64
import json
import re
import sys
import time
from dataclasses import dataclass, field
from datetime import datetime, timezone
from typing import Any, Dict, List, Optional, Tuple
from urllib.parse import urljoin, urlparse

import httpx  # Async HTTP client (pooling, HTTP/2)
from bs4 import BeautifulSoup  # HTML parsing
from tenacity import retry, stop_after_attempt, wait_exponential_jitter, retry_if_exception_type

import logging
from logging.handlers import QueueHandler, QueueListener, RotatingFileHandler
from queue import Queue

# ------------------------------
# Structured, Async Logging
# ------------------------------

class JsonFormatter(logging.Formatter):
    """Minimal JSON formatter for structured logs."""
    def format(self, record: logging.LogRecord) -> str:
        payload = {
            "ts": datetime.now(timezone.utc).isoformat(),
            "level": record.levelname,
            "logger": record.name,
            "msg": record.getMessage(),
            "phase": getattr(record, "phase", None),
            "context": getattr(record, "context", None),
            "exc": None,
        }
        if record.exc_info:
            payload["exc"] = self.formatException(record.exc_info)
        return json.dumps({k: v for k, v in payload.items() if v is not None})

def build_async_logger(
    name: str = "agent",
    logfile: str = "agent.log",
    level: int = logging.INFO,
) -> Tuple[logging.Logger, QueueListener]:
    """
    Create a non-blocking logger: QueueHandler in main tasks, QueueListener flushes to handlers in a background thread.
    See Python logging cookbook for the pattern.
    """
    log_queue: Queue = Queue(-1)

    # Final sinks (executed by the listener thread)
    console = logging.StreamHandler(sys.stdout)
    console.setFormatter(JsonFormatter())
    console.setLevel(level)

    rotating = RotatingFileHandler(logfile, maxBytes=2_000_000, backupCount=3, encoding="utf-8")
    rotating.setFormatter(JsonFormatter())
    rotating.setLevel(level)

    # Listener that drains the queue and writes to handlers
    listener = QueueListener(log_queue, console, rotating, respect_handler_level=True)
    listener.start()

    # Logger that only enqueues
    logger = logging.getLogger(name)
    logger.setLevel(level)
    # Avoid duplicate handlers if rebuild
    logger.handlers.clear()
    logger.addHandler(QueueHandler(log_queue))
    logger.propagate = False
    return logger, listener


# ------------------------------
# Config
# ------------------------------

@dataclass
class AgentConfig:
    user_agent: str = (
        "Mozilla/5.0 (Windows NT 10.0; Win64; x64) "
        "AppleWebKit/537.36 (KHTML, like Gecko) "
        "Chrome/120.0.0.0 Safari/537.36"
    )
    timeout: float = 20.0
    max_redirects: int = 10
    http2: bool = True
    verify_ssl: bool = True
    max_connections: int = 30
    max_keepalive: int = 10
    retry_attempts: int = 4
    respect_robots_txt: bool = False  # set True if you want to check robots.txt
    debug_dump_html: bool = False     # set True to write full HTML snapshots for debugging

@dataclass
class PerceptionResult:
    url: str
    status: int
    html: str
    soup: BeautifulSoup
    links: List[str] = field(default_factory=list)
    forms: List[Dict[str, Any]] = field(default_factory=list)
    buttons: List[Dict[str, Any]] = field(default_factory=list)
    hidden_inputs: Dict[str, str] = field(default_factory=dict)

@dataclass
class ReasoningDecision:
    action: str                        # e.g., "submit_form", "follow_link", "extract_token", "halt"
    target: Optional[str] = None       # url or form index
    details: Dict[str, Any] = field(default_factory=dict)
    rationale: str = ""


# ------------------------------
# Perception Layer
# ------------------------------

class Perception:
    def __init__(self, client: httpx.AsyncClient, logger: logging.Logger, cfg: AgentConfig):
        self.client = client
        self.log = logger
        self.cfg = cfg

    @retry(
        reraise=True,
        retry=retry_if_exception_type((httpx.HTTPError, asyncio.TimeoutError)),
        wait=wait_exponential_jitter(initial=0.4, max=3.0),
        stop=stop_after_attempt(4),
    )
    async def fetch(self, url: str) -> PerceptionResult:
        """Fetch HTML, parse DOM, and extract structured cues. Retries with backoff for resilience."""
        t0 = time.perf_counter()
        self.log.info(f"GET {url}", extra={"phase": "perception", "context": {"url": url}})
        resp = await self.client.get(url, follow_redirects=True)
        dt = round((time.perf_counter() - t0) * 1000, 1)

        html = resp.text or ""
        soup = BeautifulSoup(html, "lxml")  # lxml is fast/robust

        links = [urljoin(str(resp.url), a.get("href", "")) for a in soup.find_all("a", href=True)]
        forms = self._parse_forms(soup, base=str(resp.url))
        buttons = self._parse_buttons(soup)
        hidden_inputs = {i.get("name", ""): i.get("value", "") for i in soup.find_all("input", {"type": "hidden"}) if i.get("name")}

        if self.cfg.debug_dump_html:
            fname = f"snapshot_{int(time.time())}.html"
            with open(fname, "w", encoding="utf-8") as f:
                f.write(html)
            self.log.info("HTML snapshot written", extra={"phase": "perception", "context": {"file": fname}})

        self.log.info(
            "Fetched",
            extra={
                "phase": "perception",
                "context": {
                    "url": str(resp.url),
                    "status": resp.status_code,
                    "ms": dt,
                    "links": len(links),
                    "forms": len(forms),
                    "hidden_inputs": len(hidden_inputs),
                },
            },
        )

        return PerceptionResult(
            url=str(resp.url),
            status=resp.status_code,
            html=html,
            soup=soup,
            links=links,
            forms=forms,
            buttons=buttons,
            hidden_inputs=hidden_inputs,
        )

    def _parse_forms(self, soup: BeautifulSoup, base: str) -> List[Dict[str, Any]]:
        forms = []
        for idx, form in enumerate(soup.find_all("form")):
            method = (form.get("method") or "GET").upper()
            action = urljoin(base, form.get("action") or base)
            inputs = {}
            for inp in form.find_all(["input", "textarea", "select"]):
                name = inp.get("name")
                if not name:
                    continue
                if inp.name == "select":
                    selected = inp.find("option", selected=True)
                    inputs[name] = selected.get("value") if selected else (inp.find("option").get("value") if inp.find("option") else "")
                elif inp.get("type", "").lower() in ["checkbox", "radio"]:
                    if inp.has_attr("checked"):
                        inputs[name] = inp.get("value", "on")
                else:
                    inputs[name] = inp.get("value", "")
            forms.append({"index": idx, "method": method, "action": action, "inputs": inputs})
        return forms

    def _parse_buttons(self, soup: BeautifulSoup) -> List[Dict[str, Any]]:
        btns = []
        for b in soup.find_all(["button", "input"], {"type": ["submit", "button"]}):
            label = (b.get_text(strip=True) or b.get("value") or "").lower()
            btns.append({"label": label, "attrs": dict(b.attrs)})
        return btns


# ------------------------------
# Reasoning Engine (rule-based)
# ------------------------------

class ReasoningEngine:
    def __init__(self, logger: logging.Logger):
        self.log = logger

    def decide(self, p: PerceptionResult, questions: Optional[List[str]] = None) -> ReasoningDecision:
        """
        Heuristics:
          1) If there is a clear "start" or "submit" button/form, prefer submitting the first form.
          2) If page contains suspicious hidden token (e.g., 'token', 'csrf', or base64-ish), extract it.
          3) If a single link looks like "start" or "challenge", follow it.
          4) Otherwise halt and return extracted candidates.
        """
        soup_text = p.soup.get_text(separator=" ", strip=True).lower()

        # 2) Hidden token detection
        token_candidates = {}
        for k, v in p.hidden_inputs.items():
            if any(x in k.lower() for x in ["token", "csrf", "secret", "auth"]):
                token_candidates[k] = v
        # Also scan page for base64-looking strings
        b64_matches = re.findall(r"\b[A-Za-z0-9+\/]{16,}={0,2}\b", p.html)
        if b64_matches:
            token_candidates.setdefault("base64_candidates", b64_matches[:5])

        # 1) Find a form with a submit-looking button or input
        if p.forms:
            # Try to prefer a form whose action or inputs look relevant
            for frm in p.forms:
                if "start" in frm["action"].lower() or any("token" in k.lower() for k in frm["inputs"].keys()):
                    self._log_decision("submit_form", f"Form {frm['index']} seems relevant (action or inputs).", frm)
                    return ReasoningDecision(action="submit_form", target=str(frm["index"]), details=frm,
                                             rationale="Relevant form (action contains 'start' or token field present).")
            # Fallback: first form
            frm = p.forms[0]
            self._log_decision("submit_form", "No specific signal; submitting first form.", frm)
            return ReasoningDecision(action="submit_form", target=str(frm["index"]), details=frm,
                                     rationale="Fallback: submit first form on page.")

        # 3) Look for actionable links
        starty = [lnk for lnk in p.links if any(word in lnk.lower() for word in ["start", "challenge", "submit"])]
        if starty:
            self._log_decision("follow_link", "Found start/challenge link.", {"url": starty[0]})
            return ReasoningDecision(action="follow_link", target=starty[0], details={"url": starty[0]},
                                     rationale="Link suggests start/challenge/submit action.")

        # 2 alt) If tokens found but no forms/links, extract and halt
        if token_candidates:
            self._log_decision("extract_token", "Found token-like hidden inputs or base64 strings.", token_candidates)
            return ReasoningDecision(action="extract_token", details=token_candidates,
                                     rationale="Token-like artifacts detected.")

        # 4) Nothing obvious
        self._log_decision("halt", "No obvious action; returning perception artifacts.", {})
        return ReasoningDecision(action="halt", details={"links": p.links[:10], "hidden": p.hidden_inputs},
                                 rationale="No forms or obvious links; manual reasoning needed.")

    def _log_decision(self, action: str, msg: str, details: Dict[str, Any]):
        self.log.info(
            f"Decision: {action} - {msg}",
            extra={"phase": "reasoning", "context": {"action": action, "details": details}},
        )


# ------------------------------
# Action Executor
# ------------------------------

class ActionExecutor:
    def __init__(self, client: httpx.AsyncClient, logger: logging.Logger, cfg: AgentConfig):
        self.client = client
        self.log = logger
        self.cfg = cfg

    async def execute(self, decision: ReasoningDecision, current: PerceptionResult) -> Optional[PerceptionResult]:
        if decision.action == "follow_link" and decision.target:
            return await self._goto(decision.target)
        if decision.action == "submit_form" and decision.target is not None:
            idx = int(decision.target)
            if 0 <= idx < len(current.forms):
                return await self._submit(current.url, current.forms[idx])
        if decision.action == "extract_token":
            # Nothing to navigate; just log and stop.
            self.log.info("Token extracted", extra={"phase": "action", "context": decision.details})
            return None
        if decision.action == "halt":
            self.log.info("Halting as per decision.", extra={"phase": "action"})
            return None
        self.log.warning("Unknown action; halting.", extra={"phase": "action", "context": decision.__dict__})
        return None

    @retry(
        reraise=True,
        retry=retry_if_exception_type((httpx.HTTPError, asyncio.TimeoutError)),
        wait=wait_exponential_jitter(initial=0.4, max=3.0),
        stop=stop_after_attempt(4),
    )
    async def _goto(self, url: str) -> PerceptionResult:
        self.log.info(f"Navigating to {url}", extra={"phase": "action", "context": {"url": url}})
        resp = await self.client.get(url, follow_redirects=True)
        soup = BeautifulSoup(resp.text or "", "lxml")
        return PerceptionResult(
            url=str(resp.url),
            status=resp.status_code,
            html=resp.text or "",
            soup=soup,
            links=[urljoin(str(resp.url), a.get("href", "")) for a in soup.find_all("a", href=True)],
            forms=[],  # Will be filled if needed by calling Perception.parse methods; here we keep simple
            buttons=[],
            hidden_inputs={i.get("name", ""): i.get("value", "") for i in soup.find_all("input", {"type": "hidden"}) if i.get("name")},
        )

    @retry(
        reraise=True,
        retry=retry_if_exception_type((httpx.HTTPError, asyncio.TimeoutError)),
        wait=wait_exponential_jitter(initial=0.4, max=3.0),
        stop=stop_after_attempt(4),
    )
    async def _submit(self, base: str, form: Dict[str, Any]) -> PerceptionResult:
        """Submit form by method with collected inputs."""
        method = form["method"]
        action = form["action"] or base
        data = {k: v for k, v in form["inputs"].items() if k}  # keep named inputs only
        self.log.info(
            f"Submitting form {method} {action}",
            extra={"phase": "action", "context": {"method": method, "action": action, "fields": list(data.keys())}},
        )
        if method == "GET":
            resp = await self.client.get(action, params=data, follow_redirects=True)
        else:
            resp = await self.client.post(action, data=data, follow_redirects=True)
        soup = BeautifulSoup(resp.text or "", "lxml")
        return PerceptionResult(
            url=str(resp.url),
            status=resp.status_code,
            html=resp.text or "",
            soup=soup,
            links=[urljoin(str(resp.url), a.get("href", "")) for a in soup.find_all("a", href=True)],
            forms=[],
            buttons=[],
            hidden_inputs={i.get("name", ""): i.get("value", "") for i in soup.find_all("input", {"type": "hidden"}) if i.get("name")},
        )


# ------------------------------
# Agent Orchestrator
# ------------------------------

class Agent:
    def __init__(self, cfg: Optional[AgentConfig] = None, logger: Optional[logging.Logger] = None):
        self.cfg = cfg or AgentConfig()
        self.log, self.listener = (logger, None) if logger else build_async_logger()
        headers = {"User-Agent": self.cfg.user_agent, "Accept": "text/html,application/xhtml+xml,application/xml;q=0.9,*/*;q=0.8"}
        limits = httpx.Limits(max_connections=self.cfg.max_connections, max_keepalive_connections=self.cfg.max_keepalive)
        self.client = httpx.AsyncClient(
            headers=headers,
            timeout=self.cfg.timeout,
            limits=limits,
            http2=self.cfg.http2,
            verify=self.cfg.verify_ssl,
            follow_redirects=True,
            max_redirects=self.cfg.max_redirects,
        )
        self.perception = Perception(self.client, self.log, self.cfg)
        self.reasoning = ReasoningEngine(self.log)
        self.action = ActionExecutor(self.client, self.log, self.cfg)

    async def close(self):
        await self.client.aclose()
        if self.listener:
            self.listener.stop()

    async def run(self, url: str, questions: Optional[List[str]] = None, max_steps: int = 5) -> Dict[str, Any]:
        """
        High-level loop:
          1) Perceive
          2) Reason
          3) Act
        Continue until halt or max_steps.
        """
        self.log.info("Agent start", extra={"phase": "lifecycle", "context": {"url": url, "max_steps": max_steps}})
        step = 0
        current: Optional[PerceptionResult] = None
        artifacts: Dict[str, Any] = {"tokens": [], "visited": []}

        try:
            # Initial perception
            current = await self.perception.fetch(url)
            artifacts["visited"].append(current.url)

            while step < max_steps and current:
                step += 1
                self.log.info("Step", extra={"phase": "lifecycle", "context": {"step": step}})

                decision = self.reasoning.decide(current, questions)
                # If decision is to extract tokens, collect them and stop
                if decision.action == "extract_token":
                    artifacts["tokens"].append(decision.details)
                    break

                nxt = await self.action.execute(decision, current)
                if not nxt:
                    break

                # Re-run perception on the newly loaded page to get full forms/links/buttons
                current = await self.perception.fetch(nxt.url)
                artifacts["visited"].append(current.url)

            # Final extraction attempt: search for code-like strings if requested by mission
            code_candidates = self._extract_codes(current) if current else []
            if code_candidates:
                artifacts.setdefault("candidates", []).extend(code_candidates)

            self.log.info("Agent done", extra={"phase": "lifecycle", "context": artifacts})
            return {
                "answers": artifacts.get("candidates") or artifacts.get("tokens") or [],
                "artifacts": artifacts,
            }
        finally:
            await self.close()

    def _extract_codes(self, p: Optional[PerceptionResult]) -> List[str]:
        """
        Post-pass heuristic for hidden/encoded strings (base64, hex, obvious 'code: XXXX').
        """
        if not p:
            return []
        html = p.html
        out: List[str] = []

        # Base64 blobs (trim to plausible tokens)
        for m in re.findall(r"\b[A-Za-z0-9+\/]{16,}={0,2}\b", html):
            # Filter out obvious images/data URIs
            if not m.lower().startswith(("data", "src")):
                out.append(m)

        # 'code: XYZ' patterns
        for m in re.findall(r"(?:code|token)\s*[:=]\s*([A-Za-z0-9_-]{6,})", html, flags=re.I):
            out.append(m)

        # Hidden input values that look like codes
        for k, v in p.hidden_inputs.items():
            if v and len(v) >= 6:
                out.append(v)

        # Deduplicate, keep order
        seen = set()
        uniq = []
        for s in out:
            if s not in seen:
                uniq.append(s)
                seen.add(s)
        return uniq


# ------------------------------
# Example main
# ------------------------------

async def _demo():
    """
    Replace the demo URL with your challenge URL. For HackRx Round 5, you will
    receive a URL like: https://register.hackrx.in/showdown/startChallenge/<base64Token>
    (The agent tries to uncover hidden elements and follow 'start'/'submit' flows.)
    """
    cfg = AgentConfig(debug_dump_html=False)
    agent = Agent(cfg)
    # --- SAMPLE: replace with actual challenge URL you receive at runtime
    url = "https://example.org/"
    result = await agent.run(url, questions=["What is the challenge name?"])
    print(json.dumps(result, indent=2))

if __name__ == "__main__":
    asyncio.run(_demo())
