"""
Agent: Perception -> Reasoning -> Action Executor with Async, Structured, Non-Blocking Logging

This enhanced version incorporates an LLM-based reasoning engine (Gemini),
explicit state management, and content-type sniffing in the action executor.

Requirements:
pip install httpx[http2] beautifulsoup4 lxml tenacity google-generativeai python-dotenv

Setup:
 - Create a .env file in the same directory.
 - Add your Gemini API key to the .env file:
   GEMINI_API_KEY="your_api_key_here"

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
import os
import re
import sys
import time
from dataclasses import dataclass, field
from datetime import datetime, timezone
from typing import Any, Dict, List, Optional, Tuple
from urllib.parse import urljoin, urlparse

import httpx # Async HTTP client
from bs4 import BeautifulSoup # HTML parsing
from tenacity import retry, stop_after_attempt, wait_exponential_jitter, retry_if_exception_type
import google.generativeai as genai
from dotenv import load_dotenv

import logging
from logging.handlers import QueueHandler, QueueListener, RotatingFileHandler
from queue import Queue

# Load environment variables from .env file
load_dotenv()

# ------------------------------
# Structured, Async Logging
# (No changes from original - this setup is excellent)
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
    """
    log_queue: Queue = Queue(-1)
    console = logging.StreamHandler(sys.stdout)
    console.setFormatter(JsonFormatter())
    console.setLevel(level)
    rotating = RotatingFileHandler(logfile, maxBytes=2_000_000, backupCount=3, encoding="utf-8")
    rotating.setFormatter(JsonFormatter())
    rotating.setLevel(level)
    listener = QueueListener(log_queue, console, rotating, respect_handler_level=True)
    listener.start()
    logger = logging.getLogger(name)
    logger.setLevel(level)
    logger.handlers.clear()
    logger.addHandler(QueueHandler(log_queue))
    logger.propagate = False
    return logger, listener


# ------------------------------
# Config & Data Structures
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
    respect_robots_txt: bool = False
    debug_dump_html: bool = False

@dataclass
class MissionState:
    """Tracks the agent's progress and context across multiple steps."""
    start_url: str
    mission_prompt: str
    visited_urls: List[str] = field(default_factory=list)
    collected_tokens: Dict[str, Any] = field(default_factory=dict)
    answers: List[str] = field(default_factory=list)

@dataclass
class PerceptionResult:
    """Holds structured information perceived from a web resource."""
    url: str
    status: int
    content_type: str
    # Populated for text/html
    html: Optional[str] = None
    soup: Optional[BeautifulSoup] = None
    page_summary: Optional[str] = None # NEW: Concise summary for LLM
    links: List[str] = field(default_factory=list)
    forms: List[Dict[str, Any]] = field(default_factory=list)
    buttons: List[Dict[str, Any]] = field(default_factory=list)
    hidden_inputs: Dict[str, str] = field(default_factory=dict)
    # Populated for application/json
    json_data: Optional[Dict[str, Any]] = None
    # Populated for other text/* types
    raw_text: Optional[str] = None


@dataclass
class ReasoningDecision:
    action: str                       # e.g., "submit_form", "follow_link", "extract_answer", "halt"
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
        """Fetches content from a URL and perceives its structure based on content type."""
        t0 = time.perf_counter()
        self.log.info(f"GET {url}", extra={"phase": "perception", "context": {"url": url}})
        resp = await self.client.get(url, follow_redirects=True)
        dt = round((time.perf_counter() - t0) * 1000, 1)

        content_type = resp.headers.get("content-type", "").lower()
        result = PerceptionResult(url=str(resp.url), status=resp.status_code, content_type=content_type)

        if "application/json" in content_type:
            result.json_data = resp.json()
            log_ctx = {"url": str(resp.url), "status": resp.status_code, "ms": dt, "type": "json"}
        elif "text/html" in content_type:
            html = resp.text
            soup = BeautifulSoup(html, "lxml")
            result.html = html
            result.soup = soup
            result.links = [urljoin(str(resp.url), a.get("href", "")) for a in soup.find_all("a", href=True)]
            result.forms = self._parse_forms(soup, base=str(resp.url))
            result.buttons = self._parse_buttons(soup)
            result.hidden_inputs = {i.get("name", ""): i.get("value", "") for i in soup.find_all("input", {"type": "hidden"}) if i.get("name")}
            result.page_summary = self._summarize_html_for_llm(soup)
            log_ctx = {
                "url": str(resp.url), "status": resp.status_code, "ms": dt, "type": "html",
                "links": len(result.links), "forms": len(result.forms), "hidden": len(result.hidden_inputs)
            }
            if self.cfg.debug_dump_html:
                fname = f"snapshot_{int(time.time())}.html"
                with open(fname, "w", encoding="utf-8") as f: f.write(html)
                self.log.info("HTML snapshot written", extra={"phase": "perception", "context": {"file": fname}})
        else: # Handle as plain text as a fallback
            result.raw_text = resp.text
            log_ctx = {"url": str(resp.url), "status": resp.status_code, "ms": dt, "type": "text"}


        self.log.info("Fetched", extra={"phase": "perception", "context": log_ctx})
        return result

    def _summarize_html_for_llm(self, soup: BeautifulSoup) -> str:
        """Extracts key textual content from HTML to create a concise summary for an LLM prompt."""
        texts = []
        for tag in soup.find_all(['h1', 'h2', 'h3', 'p', 'li', 'span', 'div', 'label', 'button']):
            text = tag.get_text(strip=True)
            if text and len(text) > 5: # Filter out noise
                texts.append(f"<{tag.name}> {text}")
        return "\n".join(texts[:30]) # Limit summary length

    def _parse_forms(self, soup: BeautifulSoup, base: str) -> List[Dict[str, Any]]:
        # ... (no changes from original)
        forms = []
        for idx, form in enumerate(soup.find_all("form")):
            method = (form.get("method") or "GET").upper()
            action = urljoin(base, form.get("action") or base)
            inputs = {}
            for inp in form.find_all(["input", "textarea", "select"]):
                name = inp.get("name")
                if not name: continue
                if inp.name == "select":
                    selected = inp.find("option", selected=True)
                    inputs[name] = selected.get("value") if selected else (inp.find("option").get("value") if inp.find("option") else "")
                elif inp.get("type", "").lower() in ["checkbox", "radio"]:
                    if inp.has_attr("checked"): inputs[name] = inp.get("value", "on")
                else: inputs[name] = inp.get("value", "")
            forms.append({"index": idx, "method": method, "action": action, "inputs": inputs})
        return forms

    def _parse_buttons(self, soup: BeautifulSoup) -> List[Dict[str, Any]]:
        # ... (no changes from original)
        btns = []
        for b in soup.find_all(["button", "input"], {"type": ["submit", "button"]}):
            label = (b.get_text(strip=True) or b.get("value") or "").lower()
            btns.append({"label": label, "attrs": dict(b.attrs)})
        return btns


# ------------------------------
# Reasoning Engine (LLM-based)
# ------------------------------

class GeminiReasoningEngine:
    """Uses Gemini to decide the next action based on perceived context and mission state."""
    def __init__(self, logger: logging.Logger, api_key: Optional[str] = None):
        self.log = logger
        if not api_key:
            raise ValueError("Gemini API key not found. Please set the GEMINI_API_KEY environment variable.")
        genai.configure(api_key=api_key)
        self.model = genai.GenerativeModel('gemini-1.5-flash')

    async def decide(self, p: PerceptionResult, state: MissionState) -> ReasoningDecision:
        """Constructs a prompt and queries the LLM for the next best action."""
        prompt = self._build_prompt(p, state)
        self.log.info("Querying LLM for decision", extra={"phase": "reasoning", "context": {"prompt_length": len(prompt)}})

        try:
            response = await self.model.generate_content_async(prompt)
            # Clean markdown code block formatting if present
            cleaned_response = re.sub(r"```json\n?|\n?```", "", response.text, flags=re.DOTALL).strip()
            decision_json = json.loads(cleaned_response)
            decision = ReasoningDecision(**decision_json)
            self.log.info(f"LLM Decision: {decision.action}", extra={"phase": "reasoning", "context": decision.__dict__})
            return decision
        except Exception as e:
            self.log.error("LLM reasoning failed", extra={"phase": "reasoning", "context": {"error": str(e), "response": response.text if 'response' in locals() else 'N/A'}})
            return ReasoningDecision(action="halt", rationale=f"LLM failure: {e}")

    def _build_prompt(self, p: PerceptionResult, state: MissionState) -> str:
        """Constructs a detailed prompt for the Gemini model."""
        # Provide a summary of what's on the page
        if p.page_summary:
            content_summary = f"The current page at {p.url} contains the following text:\n---\n{p.page_summary}\n---"
        elif p.json_data:
            content_summary = f"The current resource at {p.url} is JSON data:\n---\n{json.dumps(p.json_data, indent=2)}\n---"
        else:
            content_summary = f"The resource at {p.url} appears to be plain text or an unknown format."

        # Structure the available actions
        actions_str = ""
        if p.links:
            actions_str += f"\n- Available Links:\n" + "\n".join(f"  - {link}" for link in p.links[:10])
        if p.forms:
            actions_str += f"\n- Available Forms:\n" + "\n".join(
                f"  - Form {f['index']} (Method: {f['method']}, Action: {f['action']}, Inputs: {list(f['inputs'].keys())})" for f in p.forms
            )

        # The core instruction to the LLM
        return f"""
You are an autonomous web agent. Your mission is to solve a challenge.
Your current mission objective is: "{state.mission_prompt}"

You have already visited these URLs: {state.visited_urls}
You have collected these tokens/data so far: {state.collected_tokens}

{content_summary}

Based on the mission and the content above, what is the single best next action to take?
Your available actions are:
1.  `follow_link`: Choose this if a link seems to lead to the next step.
2.  `submit_form`: Choose this to submit a form.
3.  `extract_answer`: Choose this if you have found the final answer or a critical piece of information.
4.  `halt`: Choose this if you are stuck or believe the mission is complete.

Please respond ONLY with a JSON object in the following format:
{{
  "action": "action_name",
  "target": "the_full_url_to_follow_or_the_form_index",
  "details": {{ "key": "any relevant data, e.g., the answer you found" }},
  "rationale": "a brief explanation for your choice"
}}

Here are the specific interactable elements on the page:
{actions_str}

Now, provide your decision as a single JSON object.
"""

# ------------------------------
# Action Executor
# ------------------------------

class ActionExecutor:
    def __init__(self, client: httpx.AsyncClient, logger: logging.Logger, cfg: AgentConfig):
        self.client = client
        self.log = logger
        self.cfg = cfg
        # The perception layer is needed to re-parse results after an action
        self.perception = Perception(client, logger, cfg)

    async def execute(self, decision: ReasoningDecision, current: PerceptionResult, state: MissionState) -> Optional[PerceptionResult]:
        if decision.action == "follow_link" and decision.target:
            return await self.perception.fetch(decision.target)
        if decision.action == "submit_form" and decision.target is not None:
            idx = int(decision.target)
            if current.forms and 0 <= idx < len(current.forms):
                return await self._submit(current.forms[idx])
        if decision.action == "extract_answer":
            self.log.info("Answer extracted", extra={"phase": "action", "context": decision.details})
            # Update mission state with the found answer
            if "answer" in decision.details:
                state.answers.append(decision.details["answer"])
            return None # Halts the loop
        if decision.action == "halt":
            self.log.info("Halting as per decision.", extra={"phase": "action", "context": {"rationale": decision.rationale}})
            return None
        self.log.warning("Unknown or invalid action; halting.", extra={"phase": "action", "context": decision.__dict__})
        return None

    @retry(
        reraise=True,
        retry=retry_if_exception_type((httpx.HTTPError, asyncio.TimeoutError)),
        wait=wait_exponential_jitter(initial=0.4, max=3.0),
        stop=stop_after_attempt(4),
    )
    async def _submit(self, form: Dict[str, Any]) -> PerceptionResult:
        """Submit form and return a new PerceptionResult."""
        method = form["method"]
        action = form["action"]
        data = {k: v for k, v in form["inputs"].items() if k}
        self.log.info(f"Submitting form {method} {action}", extra={"phase": "action", "context": {"action": action, "fields": list(data.keys())}})

        if method == "GET":
            resp = await self.client.get(action, params=data, follow_redirects=True)
        else:
            resp = await self.client.post(action, data=data, follow_redirects=True)
        # After submitting, we must re-perceive the new page state
        return await self.perception.fetch(str(resp.url))

# ------------------------------
# Agent Orchestrator
# ------------------------------

class Agent:
    def __init__(self, cfg: Optional[AgentConfig] = None, logger: Optional[logging.Logger] = None):
        self.cfg = cfg or AgentConfig()
        self.log, self.listener = (logger, None) if logger else build_async_logger()
        headers = {"User-Agent": self.cfg.user_agent, "Accept": "text/html,application/xhtml+xml,application/xml;q=0.9,application/json,*/*;q=0.8"}
        limits = httpx.Limits(max_connections=self.cfg.max_connections, max_keepalive_connections=self.cfg.max_keepalive)
        self.client = httpx.AsyncClient(
            headers=headers, timeout=self.cfg.timeout, limits=limits,
            http2=self.cfg.http2, verify=self.cfg.verify_ssl,
            follow_redirects=True, max_redirects=self.cfg.max_redirects,
        )
        self.perception = Perception(self.client, self.log, self.cfg)
        self.reasoning = GeminiReasoningEngine(self.log, api_key=os.getenv("GEMINI_API_KEY"))
        self.action = ActionExecutor(self.client, self.log, self.cfg)

    async def close(self):
        await self.client.aclose()
        if self.listener:
            self.listener.stop()

    async def run(self, url: str, questions: Optional[List[str]] = None, max_steps: int = 5) -> Dict[str, Any]:
        """High-level loop: Perceive -> Reason -> Act."""
        state = MissionState(start_url=url, mission_prompt=(questions[0] if questions else "Find a hidden code or flag."))
        self.log.info("Agent start", extra={"phase": "lifecycle", "context": {"url": url, "mission": state.mission_prompt}})
        step = 0
        current: Optional[PerceptionResult] = None

        try:
            current = await self.perception.fetch(url)
            state.visited_urls.append(current.url)

            while step < max_steps and current:
                step += 1
                self.log.info("Step", extra={"phase": "lifecycle", "context": {"step": step, "url": current.url}})

                decision = await self.reasoning.decide(current, state)
                nxt = await self.action.execute(decision, current, state)
                if not nxt:
                    break # Halt or extraction occurred

                current = nxt
                if current.url not in state.visited_urls:
                    state.visited_urls.append(current.url)

            self.log.info("Agent done", extra={"phase": "lifecycle", "context": state.__dict__})
            return {"answers": state.answers, "artifacts": state.__dict__}
        finally:
            await self.close()

# ------------------------------
# Example main
# ------------------------------

async def _demo():
    """
    Demo of the agent. Replace the sample URL with your actual challenge URL.
    For HackRx Round 5, this will be something like:
    https://register.hackrx.in/showdown/startChallenge/<base64Token>
    """
    cfg = AgentConfig(debug_dump_html=True) # Enable HTML snapshots for debugging
    agent = Agent(cfg)

    # --- IMPORTANT ---
    # Replace this with the ACTUAL challenge URL you receive at runtime.
    # Using a placeholder that has a form to demonstrate.
    url = "https://httpbin.org/forms/post"
    question = "Find the name of the pizza toppings and submit the form."

    result = await agent.run(url, questions=[question])
    print("\n--- FINAL RESULT ---")
    print(json.dumps(result, indent=2))
    print("--------------------")

if __name__ == "__main__":
    # Check for API key before running
    if not os.getenv("GEMINI_API_KEY"):
        print("FATAL: GEMINI_API_KEY environment variable not set.")
        print("Please create a .env file and add your key: GEMINI_API_KEY='...'")
        sys.exit(1)
    asyncio.run(_demo())
