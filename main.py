"""Little Lantern web API.

I would build a small evaluation set for blind comparisons of first drafts
and approved stories, scoring premise fit, age suitability, and Mystery clue
payoff. I would add cases for disguised contact details and unsafe follow-up
edits, and measure false blocks and Mystery latency by stage. After that, I
would prototype opt-in story saves and revision history in PostgreSQL, with
session-scoped access and a way to delete saved stories.
"""

import logging
import os
from collections import OrderedDict
from pathlib import Path
from threading import Lock
from time import perf_counter
from typing import Literal
from uuid import uuid4

import anthropic
from dotenv import load_dotenv
from fastapi import FastAPI, HTTPException, Request, Response
from fastapi.responses import JSONResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, ConfigDict, Field, ValidationError, model_validator

from story_engine import MYSTERY_CHOICES, MysteryChoice, PersonalCharacter, Review, Story, StorySafetyBlocked, StoryUnavailable, StoryWorkflow, TokenUsage, contains_contact_details, create_story


class StoryRequest(BaseModel):
    model_config = ConfigDict(str_strip_whitespace=True, extra="forbid")

    adventure: Literal["cozy", "mystery", "personalized"]
    idea: str = Field(default="", max_length=500)
    character: PersonalCharacter | None = None
    mystery_choice: MysteryChoice | None = None

    @model_validator(mode="after")
    def validate_story_mode(self):
        if self.mystery_choice is not None:
            if self.adventure != "mystery" or self.idea or self.character is not None:
                raise ValueError("Choose one Mystery card.")
        elif self.adventure == "personalized":
            if self.character is None:
                raise ValueError("Choose a name and an animal avatar.")
            if not self.idea:
                self.idea = "A gentle bedtime adventure starring the selected animal."
        elif not self.idea or self.character is not None:
            raise ValueError("Enter a story idea for this adventure.")
        return self


class ChangeRequest(BaseModel):
    model_config = ConfigDict(str_strip_whitespace=True, extra="forbid")

    change: str = Field(min_length=1, max_length=300)


class StoryResult(BaseModel):
    id: str
    story: Story


class ReviewerResult(BaseModel):
    idea: str
    requested_change: str | None
    review: Review
    draft: Story | None
    previous: Story | None = None
    workflow: StoryWorkflow | None = None
    usage: TokenUsage


load_dotenv(Path(__file__).with_name(".env"))

app = FastAPI(title="Little Lantern")
stories: OrderedDict[str, tuple[StoryRequest, Story, ReviewerResult]] = OrderedDict()
stories_lock = Lock()

demo_story_requests = 0
demo_requests_lock = Lock()


def reserve_demo_story_request() -> None:
    global demo_story_requests
    variable = "DEMO_STORY_LIMIT"
    configured = os.getenv(variable)
    if configured is None:
        return
    try:
        limit = int(configured)
        if limit < 0:
            raise ValueError
    except ValueError:
        logging.getLogger("uvicorn.error").error("%s must be a non-negative integer", variable)
        raise HTTPException(503, "The demo's usage limit is misconfigured.") from None

    with demo_requests_lock:
        if demo_story_requests >= limit:
            raise HTTPException(429, "The demo has reached its story request limit.")
        demo_story_requests += 1


def lookup(story_id: str) -> tuple[StoryRequest, Story, ReviewerResult]:
    with stories_lock:
        entry = stories.get(story_id)
        if entry is None:
            raise HTTPException(404, "This story session expired. Start a new story.")
        stories.move_to_end(story_id)
        return entry


def claude_failure(error: anthropic.APIError) -> HTTPException:
    # Provider exceptions may include request details. Log only the class and status.
    logging.getLogger("uvicorn.error").warning(
        "Claude call failed: %s (status %s)",
        type(error).__name__, getattr(error, "status_code", None),
    )
    if isinstance(error, anthropic.AuthenticationError):
        return HTTPException(502, "Claude rejected the API key. Use the secret copied when creating the key in Claude Console, then restart Little Lantern.")
    if isinstance(error, anthropic.PermissionDeniedError):
        return HTTPException(502, "This Claude key or workspace does not have permission to use the requested model.")
    if isinstance(error, anthropic.BadRequestError) and "credit balance" in error.message.lower():
        return HTTPException(502, "Claude reported insufficient API credits. Check Billing in Claude Console.")
    if isinstance(error, anthropic.RateLimitError):
        return HTTPException(503, "Claude is rate-limiting requests. Wait a moment and try again.")
    if isinstance(error, anthropic.APIConnectionError):
        return HTTPException(503, "Little Lantern could not connect to Claude. Check your internet connection and try again.")
    if isinstance(error, anthropic.NotFoundError):
        return HTTPException(502, "Claude could not find the requested model. Check model access in your Claude Console workspace.")
    status = getattr(error, "status_code", None)
    suffix = f" (HTTP {status})" if status is not None else ""
    return HTTPException(502, f"Claude could not complete the story request{suffix}. Please try again.")


def generate(
    request: StoryRequest, previous: Story | None = None, change: str | None = None,
    prior_workflow: StoryWorkflow | None = None,
):
    idea = MYSTERY_CHOICES[request.mystery_choice] if request.mystery_choice else request.idea
    if any(contains_contact_details(text) for text in (idea, change or "")):
        raise HTTPException(422, "Please leave out email addresses, web links, phone numbers, and street addresses.")
    reserve_demo_story_request()
    usage = TokenUsage()
    workflow = StoryWorkflow()
    started = perf_counter()
    try:
        extras = {}
        if request.character is not None:
            extras["character"] = request.character
        if request.mystery_choice is not None:
            extras["mystery_choice"] = request.mystery_choice
        if prior_workflow is not None and (prior_workflow.specialist or prior_workflow.clues):
            extras["prior_workflow"] = prior_workflow
        story, review, draft = create_story(
            request.adventure, idea, previous, change, usage=usage, workflow=workflow, **extras,
        )
    except StorySafetyBlocked as error:
        raise HTTPException(422, str(error)) from error
    except StoryUnavailable as error:
        raise HTTPException(503, str(error)) from error
    except anthropic.APIError as error:
        raise claude_failure(error) from error
    except ValidationError as error:
        raise HTTPException(502, "Claude returned a story or review in an unexpected format. Please try again.") from error

    workflow.elapsed_ms = round((perf_counter() - started) * 1000)
    story_id = uuid4().hex
    with stories_lock:
        stories[story_id] = (
            request, story, ReviewerResult(
                idea="Story idea hidden for age suitability." if workflow.reviewer_redacted else idea,
                requested_change=None if workflow.reviewer_redacted else change,
                review=review, draft=draft,
                previous=previous, workflow=workflow, usage=usage,
            )
        )
        if len(stories) > 80:
            stories.popitem(last=False)
    return StoryResult(id=story_id, story=story)


@app.exception_handler(Exception)
async def unexpected_error(_request: Request, _error: Exception):
    return JSONResponse(
        status_code=500,
        content={"detail": "Little Lantern ran into an unexpected problem. Please try again."},
    )


@app.get("/api/health")
def health():
    return {"status": "ok"}


@app.post("/api/stories", response_model=StoryResult)
def new_story(request: StoryRequest):
    return generate(request)


@app.post("/api/stories/{story_id}/changes", response_model=StoryResult)
def change_story(story_id: str, request: ChangeRequest):
    original, previous, details = lookup(story_id)
    return generate(original, previous, request.change, details.workflow)


@app.get("/api/stories/{story_id}/review", response_model=ReviewerResult)
def reviewer_details(story_id: str, response: Response):
    _, _, details = lookup(story_id)
    response.headers["Cache-Control"] = "no-store"
    return details


dist = Path(__file__).resolve().parent / "frontend" / "dist"
if dist.is_dir():
    app.mount("/", StaticFiles(directory=dist, html=True), name="storybook")
