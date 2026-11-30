from collections import OrderedDict
from threading import Barrier
from types import SimpleNamespace

import anthropic
import httpx
from fastapi.testclient import TestClient
import pytest

import main
import story_engine
from story_engine import ParagraphReplacement, Review, Story, StoryPatch, StoryUnavailable, TokenUsage, create_story


DRAFT = Story(title="Bob's tiny train", paragraphs=[
    "Bob found a silver ticket on his pillow.",
    "The tiny train stopped. Then the scratching began again.",
])
FINAL = Story(title=DRAFT.title, paragraphs=[
    DRAFT.paragraphs[0],
    "The silver ticket brushed the door. Bob tucked it away and purred.",
])
APPROVE = Review(decision="approve", feedback="The mystery settles gently.", evidence=None, preserve=None)
REVISE = Review(
    decision="revise", feedback="Explain the scratching using the ticket.",
    evidence="Then the scratching began again.", preserve="Bob and the silver ticket.",
)


def scripted_model(*responses, logic_review=None, premise_audit=None, safety=None):
    calls = []
    assignment = story_engine.CozyPlan(
        specialist="discovery", brief="Follow the reader's idea.", reason="The hero makes a discovery.",
        target_paragraphs=[], mood_shift_requested=False,
    )

    def call(instructions, fields, schema):
        if schema is story_engine.CozyPlan:
            return assignment
        if schema is story_engine.SafetyAssessment:
            return safety(fields) if safety else story_engine.SafetyAssessment(story_safe=True, reviewer_safe=True)
        if schema is story_engine.PremiseAudit:
            if instructions == story_engine.COMBINED_STORY_REVIEW and not fields.get("quote_retry"):
                editorial = responses[len(calls)]
                calls.append(fields)
                assert isinstance(editorial, Review)
                if editorial.decision != "approve":
                    return story_engine.PremiseAudit(requirements=[], review=editorial)
            return premise_audit(fields) if premise_audit else story_engine.PremiseAudit(requirements=[], review=APPROVE)
        if schema is story_engine.MysteryLogicReview:
            note = logic_review(fields) if logic_review else APPROVE
            return story_engine.MysteryLogicReview(states="", routes="", review=note)
        response = responses[len(calls)]
        calls.append(fields)
        if isinstance(response, Exception):
            raise response
        if schema is story_engine.MysteryEnding and isinstance(response, Story):
            return story_engine.MysteryEnding(title=response.title, ending=response.paragraphs[-1])
        if schema in (story_engine.PlannedStory, story_engine.CozyOpening) and isinstance(response, Story):
            draft = story_engine.PlannedStory(
                plan=["Introduce the idea.", "Show the main choice.", "Settle the ending."], story=response,
            )
            if schema is story_engine.CozyOpening:
                return story_engine.CozyOpening(assignment=assignment, draft=draft)
            return draft
        assert isinstance(response, schema)
        return response

    return call, calls


@pytest.mark.parametrize("mode, expected", [
    ("cozy", story_engine.COZY_OPENING),
    ("mystery", story_engine.MYSTERY_FIRST_DRAFT),
])
def test_first_draft_uses_mode_specific_plan_and_shares_only_the_story(mode, expected):
    review = APPROVE if mode == "cozy" else MYSTERY_AUDIT
    expected_story = FINAL if mode == "cozy" else MYSTERY
    stub, _ = scripted_model(expected_story, review)
    instructions_used = []

    def model(instructions, fields, schema):
        instructions_used.append((instructions, schema))
        if "candidate" in fields:
            assert fields["candidate"] == expected_story.model_dump()
        return stub(instructions, fields, schema)

    story, _, _ = create_story(mode, "A bedtime story", model=model)
    instructions, schema = instructions_used[0]
    assert instructions.startswith(expected)
    assert schema is (story_engine.CozyOpening if mode == "cozy" else story_engine.PlannedStory)
    assert story.model_dump() == expected_story.model_dump()


def test_extra_private_planning_beats_do_not_discard_a_valid_draft():
    beats = [f"Beat {number}" for number in range(1, 8)]
    draft = story_engine.PlannedStory.model_validate({"plan": beats, "story": DRAFT.model_dump()})

    assert draft.plan == beats[:5]
    assert draft.story == DRAFT


def test_approved_draft_skips_rewrite():
    model, calls = scripted_model(FINAL, APPROVE)
    assert create_story("cozy", "Bob finds a train", model=model) == (FINAL, APPROVE, None)
    assert len(calls) == 2


def test_editor_evidence_and_bounded_rewrite():
    model, calls = scripted_model(DRAFT, REVISE, FINAL, APPROVE)
    assert create_story("cozy", "Bob finds a train", model=model) == (FINAL, REVISE, DRAFT)
    assert calls[2]["editor_note"]["evidence"] in DRAFT.paragraphs[-1]
    assert calls[3]["final_check"] is True


def test_fabricated_excerpt_is_rejected():
    model, calls = scripted_model(DRAFT, REVISE.model_copy(update={"evidence": "A dragon roared."}))
    with pytest.raises(StoryUnavailable, match="verify"):
        create_story("cozy", "Bob finds a train", model=model)
    assert len(calls) == 2


def test_rejected_revision_is_never_returned():
    model, calls = scripted_model(DRAFT, REVISE, DRAFT, REVISE, DRAFT, REVISE)
    with pytest.raises(StoryUnavailable, match="approve"):
        create_story("cozy", "Bob finds a train", model=model)
    assert len(calls) == 6


def test_cozy_second_rewrite_uses_the_remaining_issue_and_latest_draft():
    candidate = DRAFT.model_copy(update={
        "paragraphs": [DRAFT.paragraphs[0], DRAFT.paragraphs[1] + " Bob held the ticket."],
    })
    remaining = REVISE.model_copy(update={
        "feedback": "Explain the sound before Bob goes home.", "evidence": "Bob held the ticket.",
    })
    model, calls = scripted_model(DRAFT, REVISE, candidate, remaining, FINAL, APPROVE)

    assert create_story("cozy", "Bob finds a train", model=model) == (FINAL, REVISE, DRAFT)
    assert calls[4]["draft"] == candidate.model_dump()
    assert calls[4]["editor_note"] == remaining.model_dump()
    assert calls[5]["final_check"] is True


def test_reviewer_workflow_reports_initial_and_final_editor_decisions():
    workflow = story_engine.StoryWorkflow()
    model, _ = scripted_model(DRAFT, REVISE, FINAL, APPROVE)
    assert create_story("cozy", "A train", model=model, workflow=workflow)[0] == FINAL
    assert [(step.action, step.decision) for step in workflow.steps] == [
        ("orchestrate", None), ("draft", None), ("review", "revise"),
        ("assign_repair", None), ("revise", None), ("final_check", "approve"),
        ("safety_check", None),
    ]
    assert workflow.first_review == REVISE
    assert not workflow.clues


def test_enrichment_can_fall_back_to_explicitly_approved_original():
    enrich = REVISE.model_copy(update={"decision": "enrich"})
    model, calls = scripted_model(DRAFT, enrich, FINAL, REVISE, APPROVE)
    assert create_story("cozy", "Bob finds a train", model=model) == (DRAFT, APPROVE, None)
    assert len(calls) == 5


def test_unverifiable_optional_feedback_checks_the_original():
    enrich = REVISE.model_copy(update={"decision": "enrich", "evidence": "An invented excerpt."})
    model, calls = scripted_model(DRAFT, enrich, APPROVE)

    assert create_story("cozy", "A train", model=model) == (DRAFT, APPROVE, None)
    assert len(calls) == 3
    assert calls[-1]["candidate"] == DRAFT.model_dump()
    assert calls[-1]["final_check"] is True


@pytest.mark.parametrize("final_review", [APPROVE, REVISE])
def test_failed_optional_rewrite_requires_explicit_approval_of_original(final_review):
    enrich = REVISE.model_copy(update={"decision": "enrich"})
    model, calls = scripted_model(DRAFT, enrich, StoryUnavailable("Invalid rewrite"), final_review)

    if final_review.decision == "approve":
        assert create_story("cozy", "A train", model=model) == (DRAFT, APPROVE, None)
    else:
        with pytest.raises(StoryUnavailable, match="approve"):
            create_story("cozy", "A train", model=model)
    assert len(calls) == 4
    assert calls[-1]["candidate"] == DRAFT.model_dump()
    assert calls[-1]["final_check"] is True


def test_reader_change_preserves_title_opening_and_current_story():
    change = StoryPatch(title=None, replacements=[
        ParagraphReplacement(paragraph_number=2, text="Bob found the final clue beneath his seat."),
    ])
    original = DRAFT.model_dump()
    model, calls = scripted_model(change, APPROVE)

    story, _, _ = create_story(
        "cozy", "A train", previous=DRAFT, change="Have Bob find the clue", model=model
    )

    assert DRAFT.model_dump() == original
    assert story.title == DRAFT.title
    assert story.paragraphs == [DRAFT.paragraphs[0], change.replacements[0].text]
    assert calls[1]["previous_story"] == original
    assert calls[1]["requested_change"] == "Have Bob find the clue"


def test_reader_can_change_just_the_title():
    patch = StoryPatch(title="Bob and the silver ticket", replacements=[])
    model, _ = scripted_model(patch, APPROVE)
    story, _, _ = create_story(
        "cozy", "A train", previous=DRAFT, change="Change the title", model=model
    )
    assert story.title == patch.title
    assert story.paragraphs == DRAFT.paragraphs


def test_editor_retry_cannot_expand_reader_edit_to_the_whole_story():
    change = StoryPatch(title=None, replacements=[
        ParagraphReplacement(paragraph_number=2, text=DRAFT.paragraphs[1] + " Bob padded away."),
    ])
    rewrite = StoryPatch(title=None, replacements=[
        ParagraphReplacement(paragraph_number=1, text="A fox found a pear beside a pond."),
    ])
    model, calls = scripted_model(change, REVISE, rewrite)

    with pytest.raises(StoryUnavailable, match="change too much"):
        create_story("cozy", "A train", previous=DRAFT, change="Let Bob find the clue", model=model)

    assert len(calls) == 3
    assert calls[2]["edit_base"]["numbered_paragraphs"][1]["text"] == change.replacements[0].text
    assert calls[2]["max_changed_paragraphs"] == 1


def test_reader_edit_with_invalid_paragraph_number_is_rejected():
    patch = StoryPatch(title=None, replacements=[
        ParagraphReplacement(paragraph_number=3, text="Bob found another ticket."),
    ])
    model, calls = scripted_model(patch, patch)
    with pytest.raises(StoryUnavailable, match="could not be applied"):
        create_story("cozy", "A train", previous=DRAFT, change="Add a ticket", model=model)
    assert len(calls) == 2


@pytest.mark.parametrize("numbers", [[3], [2, 2]])
def test_reader_edit_retries_invalid_paragraph_references(numbers):
    changed_text = DRAFT.paragraphs[1] + " Bob found another ticket."
    invalid = StoryPatch(title=None, replacements=[
        ParagraphReplacement(paragraph_number=number, text=changed_text) for number in numbers
    ])
    valid = StoryPatch(title=None, replacements=[
        ParagraphReplacement(paragraph_number=2, text=changed_text)
    ])
    scripted, calls = scripted_model(invalid, valid, APPROVE)
    instructions_used = []

    def model(instructions, fields, schema):
        instructions_used.append(instructions)
        return scripted(instructions, fields, schema)

    story, _, _ = create_story("cozy", "A train", previous=DRAFT, change="Add a ticket", model=model)

    assert story.paragraphs == [DRAFT.paragraphs[0], changed_text]
    assert calls[0]["edit_base"]["numbered_paragraphs"][-1] == {"paragraph_number": 2, "text": DRAFT.paragraphs[1]}
    assert "unique paragraph numbers from this list: [1, 2]" in instructions_used[2]
    assert calls[-1]["candidate"] == story.model_dump()


MYSTERY = Story(title="The Blue Thread", paragraphs=[
    "At sunrise, Pip spotted a strand of blue thread beside the empty key hook.",
    "Pip found the key in Hazel's blue scarf. The loose strand had snagged on the hook.",
    "Back home, Pip hung the key up and warmed his paws.",
])
MYSTERY_AUDIT = story_engine.MysteryAudit(
    reveal="Pip found the key in Hazel's blue scarf.",
    clues=[story_engine.ClueLink(
        clue="Blue thread", setup="a strand of blue thread beside the empty key hook",
        payoff="The loose strand had snagged on the hook.", problem=None,
    )],
    continuity=story_engine.ContinuityCheck(
        ending="Pip hung the key up and warmed his paws.",
        timeline="Pip spots the thread at sunrise, finds the key, then goes home.",
        object_state="The key was in Hazel's scarf, then Pip hung it up.",
        problem=None, evidence=None,
    ),
    review=APPROVE,
)


MYSTERY_REPAIRED_AUDIT = MYSTERY_AUDIT.model_copy(update={
    "repair_checks": [story_engine.RepairCheck(
        number=1, quote="Pip hung the key up and warmed his paws.", problem=None,
    )],
})


def test_mystery_passes_when_both_checks_are_grounded():
    model, calls = scripted_model(MYSTERY, MYSTERY_AUDIT)
    assert create_story("mystery", "A missing key", model=model) == (MYSTERY, APPROVE, None)
    assert len(calls) == 2


@pytest.mark.parametrize(
    ("audit_update", "clue_update", "feedback"),
    [
        ({"reveal": None}, {}, "State the solution"),
        ({"clues": []}, {}, "Plant a clue"),
        ({}, {"setup": "A made-up excerpt."}, "before the reveal"),
        ({}, {"setup": "Back home, Pip hung the key up"}, "before the reveal"),
        ({}, {"payoff": "A made-up excerpt."}, "show how it leads"),
        ({}, {"payoff": "At sunrise"}, "show how it leads"),
        ({}, {"problem": "Show why Hazel was near the key."}, "why Hazel"),
    ],
)
def test_mystery_failed_clue_check_requires_a_rewrite_even_with_an_approve_verdict(audit_update, clue_update, feedback):
    if clue_update:
        audit_update = {"clues": [MYSTERY_AUDIT.clues[0].model_copy(update=clue_update)]}
    invalid_audit = MYSTERY_AUDIT.model_copy(update=audit_update)
    retry = [invalid_audit] if "A made-up excerpt." in clue_update.values() else []
    model, calls = scripted_model(MYSTERY, invalid_audit, *retry, MYSTERY, MYSTERY_REPAIRED_AUDIT)

    _, review, before = create_story("mystery", "A missing key", model=model)
    assert review.decision == "revise"
    assert feedback in calls[2 + len(retry)]["editor_note"]["feedback"]
    assert ("quote_retry" in calls[2]) == bool(retry)
    assert any(review.evidence in paragraph for paragraph in MYSTERY.paragraphs)
    assert before == MYSTERY
    assert calls[-1]["final_check"] is True


def test_mystery_continuity_problem_blocks_approval_after_rewrite():
    contradiction = MYSTERY.model_copy(update={"paragraphs": [
        *MYSTERY.paragraphs[:-1], "That same sunrise, Pip went home under the stars.",
    ]})
    chronology = story_engine.ContinuityCheck(
        ending="Pip went home under the stars.",
        timeline="The whole story takes place after sunrise.",
        object_state="Pip found the key in the scarf.",
        problem="Keep the return home in daylight or explain the time change.",
        evidence="Pip went home under the stars.",
    )
    failed = MYSTERY_AUDIT.model_copy(update={"continuity": chronology})
    model, calls = scripted_model(contradiction, failed, contradiction, failed, contradiction, failed)

    with pytest.raises(StoryUnavailable, match="approve"):
        create_story("mystery", "A missing key", model=model)

    assert calls[2]["editor_note"]["evidence"] == chronology.evidence
    assert calls[2]["editor_note"]["feedback"] == chronology.problem
    assert calls[-1]["final_check"] is True


def test_mystery_continuity_check_must_quote_the_current_ending():
    stale = MYSTERY_AUDIT.continuity.model_copy(update={"ending": MYSTERY.paragraphs[0]})
    failed = MYSTERY_AUDIT.model_copy(update={"continuity": stale})
    model, calls = scripted_model(MYSTERY, failed, failed, MYSTERY, MYSTERY_REPAIRED_AUDIT)

    _, review, _ = create_story("mystery", "A missing key", model=model)

    assert review.decision == "revise"
    assert calls[2]["quote_retry"] == ["continuity ending"]
    assert "final scene" in calls[3]["editor_note"]["feedback"]
    assert review.evidence in MYSTERY.paragraphs[-1]


def test_mystery_retries_a_paraphrased_citation_without_rewriting_the_story():
    bad_clue = MYSTERY_AUDIT.clues[0].model_copy(update={"setup": "Pip found thread by the hook."})
    bad_audit = MYSTERY_AUDIT.model_copy(update={"clues": [bad_clue]})
    model, calls = scripted_model(MYSTERY, bad_audit, MYSTERY_AUDIT)

    assert create_story("mystery", "A missing key", model=model) == (MYSTERY, APPROVE, None)
    assert calls[2]["quote_retry"] == ["clue 1 setup"]
    assert calls[2]["previous_audit"] == bad_audit.model_dump()
    assert calls[2]["candidate"] == MYSTERY.model_dump()


@pytest.mark.parametrize("remaining", [
    [],
    [story_engine.RepairCheck(number=2, quote="Pip hung the key up", problem=None)],
    [story_engine.RepairCheck(number=1, quote=None, problem="The link is still missing.")],
])
def test_mystery_followup_checks_require_each_numbered_fix(remaining):
    clue = MYSTERY_AUDIT.clues[0].model_copy(update={"problem": "Connect Hazel's scarf to the hook."})
    initial = MYSTERY_AUDIT.model_copy(update={"clues": [clue]})
    unchecked = MYSTERY_AUDIT.model_copy(update={"repair_checks": remaining})
    still_broken = len(remaining) == 1 and remaining[0].problem is not None
    followup = [MYSTERY, MYSTERY_REPAIRED_AUDIT] if still_broken else [MYSTERY_REPAIRED_AUDIT]
    model, calls = scripted_model(MYSTERY, initial, MYSTERY, unchecked, *followup)

    assert create_story("mystery", "A missing key", model=model)[0] == MYSTERY
    assert calls[2]["required_repairs"][0]["instruction"] == clue.problem
    assert calls[3]["required_repairs"] == calls[2]["required_repairs"]
    if still_broken:
        assert len(calls) == 6
        assert "The link is still missing" in calls[4]["required_repairs"][0]["instruction"]
    else:
        assert len(calls) == 5
        assert calls[4]["quote_retry"] == ["repair 1 verification"]
        assert calls[4]["candidate"] == calls[3]["candidate"]


def test_mystery_repair_list_is_not_truncated_with_display_feedback():
    long_issue = "Clarify the timeline " + ("around the closing scene " * 30).rstrip()
    continuity = MYSTERY_AUDIT.continuity.model_copy(update={"problem": long_issue})
    initial = MYSTERY_AUDIT.model_copy(update={"continuity": continuity})
    model, calls = scripted_model(MYSTERY, initial, MYSTERY, MYSTERY_REPAIRED_AUDIT)

    _, review, _ = create_story("mystery", "A missing key", model=model)

    assert len(review.feedback) <= 650
    assert calls[2]["required_repairs"][0]["instruction"] == long_issue.strip()
    assert calls[3]["required_repairs"] == calls[2]["required_repairs"]


def test_mystery_logic_check_can_override_an_approval_and_verify_the_rewrite():
    seen = []

    def logic_review(fields):
        assert set(fields) == {"candidate"}
        seen.append(fields["candidate"])
        return REVISE if len(seen) == 1 else APPROVE

    model, calls = scripted_model(
        MYSTERY, MYSTERY_AUDIT, MYSTERY, MYSTERY_REPAIRED_AUDIT, logic_review=logic_review,
    )
    story, review, _ = create_story("mystery", "A missing key", model=model)

    assert story == MYSTERY
    assert review.decision == "revise"
    assert calls[2]["required_repairs"][0]["instruction"] == REVISE.feedback
    assert len(seen) == 2


def test_premise_check_revises_unrequested_change_to_the_cause():
    idea = "Hazel borrowed the key to open the garden."
    wrong = story_engine.PremiseRequirement(
        request_quote="borrowed the key", story_quote=None,
        problem="Have Hazel borrow the key deliberately.",
    )
    right = wrong.model_copy(update={
        "story_quote": "Hazel borrowed the key to open the gate.", "problem": None,
    })
    fixed = MYSTERY.model_copy(update={
        "paragraphs": [MYSTERY.paragraphs[0], right.story_quote, MYSTERY.paragraphs[-1]],
    })
    checks = iter([wrong, right])

    def premise_audit(fields):
        return story_engine.PremiseAudit(requirements=[next(checks)], review=APPROVE)

    model, calls = scripted_model(MYSTERY, APPROVE, fixed, APPROVE, premise_audit=premise_audit)
    assert create_story("cozy", idea, model=model)[0] == fixed
    assert "deliberately" in calls[2]["editor_note"]["feedback"]


def test_unverified_request_quote_is_never_sent_to_the_writer():
    calls = []
    fabricated = story_engine.PremiseRequirement(
        request_quote="an extra character", story_quote=MYSTERY.paragraphs[0], problem=None,
    )

    def premise_audit(fields):
        calls.append(fields)
        return story_engine.PremiseAudit(requirements=[fabricated], review=APPROVE)

    model, generation = scripted_model(MYSTERY, APPROVE, premise_audit=premise_audit)
    with pytest.raises(StoryUnavailable, match="verify the story requirements"):
        create_story("cozy", "A missing key", model=model)
    assert calls[1]["quote_retry"] is True
    assert len(generation) == 2


def test_premise_direct_check_ignores_invented_details_after_failed_citation_retry():
    invented = story_engine.PremiseRequirement(
        request_quote="an owl named Tilly", story_quote=MYSTERY.paragraphs[0], problem=None,
    )
    audit = story_engine.PremiseAudit(requirements=[invented], review=APPROVE)
    scripted, calls = scripted_model(MYSTERY, APPROVE)
    checks = []

    def model(instructions, fields, schema):
        if schema is story_engine.PremiseAudit:
            assert "writing_brief" not in fields
            assert fields["idea"] == "A missing key"
            checks.append(instructions)
            if instructions == story_engine.PREMISE_DIRECT_CHECK:
                assert "previous_audit" not in fields
                return story_engine.PremiseAudit(requirements=[], review=APPROVE)
            return audit
        return scripted(instructions, fields, schema)

    assert create_story("cozy", "A missing key", model=model)[0] == MYSTERY
    assert len(checks) == 3
    assert len(calls) == 1


def test_premise_citation_retry_keeps_a_usable_draft_when_review_initially_revises():
    invalid = story_engine.PremiseRequirement(
        request_quote="Some invented premise detail.", story_quote=None, problem="Add a second owl.",
    )
    grounded = story_engine.PremiseRequirement(
        request_quote="bob finds a ticket", story_quote="bob found a silver ticket", problem=None,
    )
    checks = []

    def premise_audit(fields):
        checks.append(fields)
        if not fields.get("quote_retry"):
            return story_engine.PremiseAudit(requirements=[invalid], review=REVISE)
        assert fields["unresolved_citations"] == [{"requirement": 1, "fields": ["request_quote"]}]
        assert fields["previous_audit"]["requirements"][0]["request_quote"] == invalid.request_quote
        return story_engine.PremiseAudit(requirements=[grounded], review=APPROVE)

    model, calls = scripted_model(FINAL, APPROVE, premise_audit=premise_audit)
    assert create_story("cozy", "Bob finds a ticket", model=model)[0] == FINAL
    assert len(checks) == 2
    assert len(calls) == 2


def test_valid_cozy_assignment_survives_an_overlong_brief_and_reason():
    plan = story_engine.CozyPlan(
        specialist="growth", brief="Help the character gain confidence. " * 28,
        reason="The reader chose a learning goal. " * 15,
        target_paragraphs=[], mood_shift_requested=False,
    )
    assert plan.specialist == "growth"
    assert plan.brief.startswith("Help the character gain confidence.")
    assert len(plan.brief) <= 500
    assert len(plan.reason) <= 300


def test_premise_requirement_can_be_grounded_in_a_requested_title():
    title = "Pip and the Blue Thread"
    patch = StoryPatch(title=title, replacements=[])
    requirement = story_engine.PremiseRequirement(request_quote=title, story_quote=title, problem=None)

    def premise_audit(fields):
        assert fields["previous_story"]["title"] == MYSTERY.title
        assert fields["candidate"]["title"] == title
        assert "quote_retry" not in fields
        return story_engine.PremiseAudit(requirements=[requirement], review=APPROVE)

    model, _ = scripted_model(patch, APPROVE, premise_audit=premise_audit)
    edited, _, _ = create_story("cozy", "A missing key", previous=MYSTERY, change=f"Rename it {title}", model=model)
    assert edited.paragraphs == MYSTERY.paragraphs


def test_mystery_reader_edit_is_checked_after_the_patch():
    patch = StoryPatch(title="Pip and the Blue Thread", replacements=[])
    model, calls = scripted_model(patch, MYSTERY_AUDIT)

    edited, review, _ = create_story(
        "mystery", "A missing key", previous=MYSTERY, change="Rename the story", model=model
    )

    assert review.decision == "approve"
    assert edited.title == patch.title
    assert edited.paragraphs == MYSTERY.paragraphs
    assert calls[1]["candidate"] == edited.model_dump()
    assert calls[1]["previous_story"] == MYSTERY.model_dump()
    assert calls[1]["changed_paragraph_numbers"] == []


def test_mystery_ending_edit_shares_exact_paragraph_changes_with_all_reviews():
    ending = "Pip tied a yellow ribbon to the hook. " + MYSTERY.paragraphs[-1]
    patch = StoryPatch(title=None, replacements=[ParagraphReplacement(paragraph_number=3, text=ending)])
    audit = MYSTERY_AUDIT.model_copy(update={
        "continuity": MYSTERY_AUDIT.continuity.model_copy(update={"ending": ending}),
    })
    checked = []

    def check_paragraph_changes(fields):
        checked.append(fields)
        assert fields["changed_paragraph_numbers"] == [3]
        assert fields["final_paragraph_number"] == 3
        assert fields["previous_story"] == MYSTERY.model_dump()
        assert fields["candidate"]["paragraphs"] == [*MYSTERY.paragraphs[:-1], ending]
        return APPROVE

    def premise_audit(fields):
        return story_engine.PremiseAudit(requirements=[], review=check_paragraph_changes(fields))

    model, calls = scripted_model(patch, audit, logic_review=check_paragraph_changes, premise_audit=premise_audit)
    edited, review, _ = create_story(
        "mystery", "A missing key", previous=MYSTERY,
        change="Add a yellow ribbon in the last paragraph.", model=model,
    )

    assert review.decision == "approve"
    assert edited.paragraphs[:-1] == MYSTERY.paragraphs[:-1]
    assert calls[1]["changed_paragraph_numbers"] == [3]
    assert calls[1]["final_paragraph_number"] == 3
    assert len(checked) == 2


def test_personalized_draft_rechecks_the_name_and_animal_before_approval():
    avatar = story_engine.PersonalCharacter(name="Maya", animal="fox")
    wrong = Story(title="Maya's Story", paragraphs=["Maya was a rabbit.", "She found her way home."])
    fixed = Story(title=wrong.title, paragraphs=["Maya was a fox.", "She found her way home."])
    stub, calls = scripted_model(wrong, fixed, APPROVE)
    writing_prompts = []

    def model(instructions, fields, schema):
        if schema is not story_engine.SafetyAssessment:
            assert fields["character"] == avatar.model_dump()
        if schema in (story_engine.PlannedStory, Story):
            writing_prompts.append(instructions)
        return stub(instructions, fields, schema)

    result, note, original = create_story("personalized", "A bedtime story", character=avatar, model=model)
    assert writing_prompts[0] == story_engine.PERSONALIZED_FIRST_DRAFT
    assert result == fixed and original == wrong
    assert note.decision == "revise"
    assert calls[1]["editor_note"]["feedback"] == "Make Maya the main character and name their animal as a fox."


@pytest.mark.parametrize("body", [
    {"adventure": "personalized"},
    {"adventure": "personalized", "character": {"name": "Maya", "animal": "dragon"}},
    {"adventure": "personalized", "character": {"name": "Maya42", "animal": "fox"}},
    {"adventure": "personalized", "character": {"name": " ", "animal": "fox"}},
    {"adventure": "personalized", "character": {"name": "Maya", "animal": "fox", "gender": "girl"}},
    {"adventure": "mystery", "idea": "A lamp", "character": {"name": "Maya", "animal": "fox"}},
])
def test_story_modes_reject_incompatible_or_invalid_character_input(monkeypatch, body):
    def fail(*args, **kwargs):
        pytest.fail("Invalid input reached story generation")

    monkeypatch.setattr(main, "create_story", fail)
    with TestClient(main.app) as client:
        assert client.post("/api/stories", json=body).status_code == 422


def test_personalized_story_accepts_name_only_with_avatar_and_keeps_it_on_edit(monkeypatch):
    story = Story(title="Noe's Lantern", paragraphs=["Noe the owl listened.", "The lantern went out."])
    seen = []

    def generate(adventure, idea, previous, change, *, usage, workflow, character):
        seen.append((adventure, idea, previous, change, character))
        return story, APPROVE, None

    monkeypatch.delenv("DEMO_STORY_LIMIT", raising=False)
    monkeypatch.setattr(main, "create_story", generate)
    with TestClient(main.app) as client:
        result = client.post("/api/stories", json={
            "adventure": "personalized", "character": {"name": "  Noe\u0301  ", "animal": "owl"},
        })
        assert result.status_code == 200
        story_url = f"/api/stories/{result.json()['id']}"
        assert client.get(f"{story_url}/review").json()["idea"]
        assert client.post(f"{story_url}/changes", json={"change": "Use a blue lantern"}).status_code == 200
    assert seen[0][:4] == ("personalized", "A gentle bedtime adventure starring the selected animal.", None, None)
    assert seen[1][2:4] == (story, "Use a blue lantern")
    assert seen[0][4].name == "No\u00e9"
    assert seen[1][4] == seen[0][4]


def test_reader_change_uses_approved_story(monkeypatch):
    calls = []

    def generate(adventure, idea, previous, change, *, usage, workflow):
        calls.append((adventure, idea, previous, change))
        return (FINAL, APPROVE, None) if previous else (DRAFT, APPROVE, None)

    monkeypatch.setattr(main, "create_story", generate)
    with TestClient(main.app) as client:
        initial = client.post("/api/stories", json={"adventure": "mystery", "idea": "A train"})
        assert initial.status_code == 200
        changed = client.post(f"/api/stories/{initial.json()['id']}/changes", json={"change": "Bob finds the clue"})
        assert changed.status_code == 200
        assert calls[-1] == ("mystery", "A train", DRAFT, "Bob finds the clue")
        assert initial.json()["id"] != changed.json()["id"]
        assert changed.json()["story"] == FINAL.model_dump()
        assert client.post("/api/stories", json={"adventure": "mystery", "idea": "  "}).status_code == 422



def test_reviewer_endpoint_includes_verified_clues_and_previous_version(monkeypatch):
    patch = StoryPatch(title="Pip and the Blue Thread", replacements=[])
    model, _ = scripted_model(MYSTERY, MYSTERY_AUDIT, patch, MYSTERY_AUDIT)
    monkeypatch.delenv("DEMO_STORY_LIMIT", raising=False)
    monkeypatch.setattr(story_engine, "call_claude", lambda *args, **kwargs: model(*args))

    with TestClient(main.app) as client:
        created = client.post("/api/stories", json={"adventure": "mystery", "idea": "A missing key"})
        assert created.status_code == 200
        story_url = f"/api/stories/{created.json()['id']}"
        notes = client.get(story_url + "/review").json()
        assert notes["previous"] is None
        assert notes["workflow"]["elapsed_ms"] >= 0
        assert notes["workflow"]["first_review"] == notes["review"]
        assert notes["workflow"]["steps"] == [
            {"action": "draft", "decision": None}, {"action": "review", "decision": "approve"},
            {"action": "safety_check", "decision": None},
        ]
        clue, = notes["workflow"]["clues"]
        assert clue["setup"]["paragraph"] == 1 and clue["setup"]["text"] in MYSTERY.paragraphs[0]
        assert clue["payoff"]["paragraph"] == 2 and clue["payoff"]["text"] in MYSTERY.paragraphs[1]

        updated = client.post(story_url + "/changes", json={"change": "Rename the story"})
        assert updated.status_code == 200
        edit_notes = client.get(f"/api/stories/{updated.json()['id']}/review").json()
        assert edit_notes["previous"] == MYSTERY.model_dump()
        assert edit_notes["draft"] is None
        assert edit_notes["workflow"]["clues"] == [clue]
        assert [step["action"] for step in edit_notes["workflow"]["steps"]] == ["apply_change", "review", "safety_check"]


def test_safety_gate_blocks_a_story_even_after_the_editor_approves(monkeypatch):
    def safety(fields):
        assert fields["story"] == FINAL.model_dump()
        return story_engine.SafetyAssessment(story_safe=False, reviewer_safe=False)

    model, _ = scripted_model(FINAL, APPROVE, safety=safety)
    monkeypatch.delenv("DEMO_STORY_LIMIT", raising=False)
    monkeypatch.setattr(story_engine, "call_claude", lambda *args, **kwargs: model(*args))
    before = set(main.stories)
    with TestClient(main.app) as client:
        blocked = client.post("/api/stories", json={"adventure": "cozy", "idea": "A train"})
    assert blocked.status_code == 422
    assert blocked.json()["detail"] == "Try a gentler idea for a bedtime story."
    assert set(main.stories) == before


def test_safe_story_does_not_expose_withheld_reviewer_material(monkeypatch):
    idea = "A frightening opening"
    def safety(fields):
        assert fields["reviewer_details"]["idea"] == idea
        assert fields["reviewer_details"]["draft"] == DRAFT.model_dump()
        assert fields["reviewer_details"]["first_review"]["feedback"] == REVISE.feedback
        return story_engine.SafetyAssessment(story_safe=True, reviewer_safe=False)

    model, _ = scripted_model(DRAFT, REVISE, FINAL, APPROVE, safety=safety)
    monkeypatch.delenv("DEMO_STORY_LIMIT", raising=False)
    monkeypatch.setattr(story_engine, "call_claude", lambda *args, **kwargs: model(*args))
    with TestClient(main.app) as client:
        story = client.post("/api/stories", json={"adventure": "cozy", "idea": idea})
        assert story.status_code == 200 and story.json()["story"] == FINAL.model_dump()
        notes = client.get(f"/api/stories/{story.json()['id']}/review")
    assert notes.json()["workflow"]["reviewer_redacted"]
    assert notes.json()["workflow"]["first_review"] is None
    assert notes.json()["draft"] is None
    assert idea not in notes.text and REVISE.evidence not in notes.text


def test_safety_check_failure_leaves_original_story_and_review_available(monkeypatch):
    patch = StoryPatch(title=None, replacements=[ParagraphReplacement(paragraph_number=2, text=FINAL.paragraphs[1])])
    def safety(fields):
        if fields["reviewer_details"]["requested_change"]:
            raise StoryUnavailable("The age-suitability check could not be completed.")
        return story_engine.SafetyAssessment(story_safe=True, reviewer_safe=True)

    model, _ = scripted_model(DRAFT, APPROVE, patch, APPROVE, safety=safety)
    monkeypatch.delenv("DEMO_STORY_LIMIT", raising=False)
    monkeypatch.setattr(story_engine, "call_claude", lambda *args, **kwargs: model(*args))
    with TestClient(main.app) as client:
        original = client.post("/api/stories", json={"adventure": "cozy", "idea": "A train"}).json()
        route = f"/api/stories/{original['id']}"
        before = client.get(route + "/review").json()
        assert client.post(route + "/changes", json={"change": "Explain the scratching"}).status_code == 503
        assert client.get(route + "/review").json() == before
        assert main.lookup(original["id"])[1].model_dump() == original["story"]


@pytest.mark.parametrize("idea", ["Write to sample@example.com", "Visit https://example.com"])
def test_clear_contact_details_are_blocked_before_calling_claude(monkeypatch, idea):
    def unexpected_call(*args, **kwargs):
        pytest.fail("Contact details must not reach Claude.")

    monkeypatch.setattr(story_engine, "call_claude", unexpected_call)
    with TestClient(main.app) as client:
        response = client.post("/api/stories", json={"adventure": "cozy", "idea": idea})
    assert response.status_code == 422
    assert idea not in response.text


def test_review_notes_are_available_by_story_id(monkeypatch):
    monkeypatch.setattr(main, "create_story", lambda *_, **__: (FINAL, REVISE, DRAFT))
    with TestClient(main.app) as client:
        response = client.post("/api/stories", json={"adventure": "mystery", "idea": "A train"})
        assert response.status_code == 200
        assert set(response.json()) == {"id", "story"}

        review_url = f"/api/stories/{response.json()['id']}/review"
        review = client.get(review_url)
        assert review.status_code == 200
        assert review.headers["cache-control"] == "no-store"
        assert review.json()["draft"] == DRAFT.model_dump()
        assert review.json()["review"]["evidence"] == REVISE.evidence
        assert review.json()["idea"] == "A train"
        assert review.json()["usage"] == TokenUsage().model_dump()

        changed = client.post(f"/api/stories/{response.json()['id']}/changes", json={"change": "Add a star"})
        assert changed.status_code == 200
        assert set(changed.json()) == {"id", "story"}
        changed_review = client.get(f"/api/stories/{changed.json()['id']}/review")
        assert changed_review.status_code == 200
        assert changed_review.json()["requested_change"] == "Add a star"

        assert client.get("/api/stories/missing-story/review").status_code == 404



def test_demo_limit_shares_story_budget_and_blocks_paid_calls(monkeypatch):
    monkeypatch.setenv("DEMO_STORY_LIMIT", "2")
    monkeypatch.setattr(main, "demo_story_requests", 0)
    story_calls = []

    def generate(*args, **kwargs):
        story_calls.append(args)
        return FINAL, APPROVE, None

    monkeypatch.setattr(main, "create_story", generate)
    with TestClient(main.app) as client:
        body = {"adventure": "mystery", "idea": "A train"}
        first = client.post("/api/stories", json=body)
        assert first.status_code == 200
        story_url = f"/api/stories/{first.json()['id']}"
        assert client.post(f"{story_url}/changes", json={"change": "Add a star"}).status_code == 200
        assert client.post("/api/stories", json=body).status_code == 429
        assert client.get("/api/health").status_code == 200

    assert len(story_calls) == 2



def test_unexpected_server_error_returns_safe_json(monkeypatch):
    def fail(*args, **kwargs):
        raise RuntimeError("private error detail")

    monkeypatch.setattr(main, "create_story", fail)
    with TestClient(main.app, raise_server_exceptions=False) as client:
        response = client.post("/api/stories", json={"adventure": "cozy", "idea": "A train"})
        assert response.status_code == 500
        assert response.json() == {
            "detail": "Little Lantern ran into an unexpected problem. Please try again.",
        }



def stub_claude(monkeypatch, reply):
    monkeypatch.setenv("ANTHROPIC_API_KEY", "test-only")

    class StubClient:
        messages = SimpleNamespace(create=reply)

        def __enter__(self):
            return self

        def __exit__(self, *_):
            return False

    monkeypatch.setattr(story_engine.anthropic, "Anthropic", lambda **_: StubClient())


def test_one_client_is_reused_until_story_safety_finishes(monkeypatch):
    monkeypatch.setenv("ANTHROPIC_API_KEY", "test-only")
    events = []
    plan = story_engine.CozyPlan(
        specialist="discovery", brief="Follow the idea.", reason="Use a discovery.",
        target_paragraphs=[], mood_shift_requested=False,
    )
    answers = {
        story_engine.COZY_OPENING: story_engine.CozyOpening(
            assignment=plan,
            draft=story_engine.PlannedStory(plan=["Find a ticket", "Hear a noise", "Find the train"], story=FINAL),
        ),
        story_engine.COMBINED_STORY_REVIEW: story_engine.PremiseAudit(requirements=[], review=APPROVE),
        story_engine.BEDTIME_SAFETY: story_engine.SafetyAssessment(story_safe=True, reviewer_safe=True),
    }

    class Client:
        def __init__(self, **_):
            events.append("open")
            self.messages = SimpleNamespace(create=self.reply)

        def __enter__(self):
            return self

        def __exit__(self, *_):
            events.append("close")

        def reply(self, **request):
            prompt = request["system"][-1]["text"]
            events.append(prompt)
            return SimpleNamespace(
                stop_reason="end_turn",
                content=[SimpleNamespace(type="text", text=answers[prompt].model_dump_json())],
                usage=SimpleNamespace(input_tokens=50, output_tokens=40,
                                      cache_creation_input_tokens=None, cache_read_input_tokens=None),
            )

    monkeypatch.setattr(story_engine.anthropic, "Anthropic", Client)
    usage = TokenUsage()
    assert create_story("cozy", "A tiny train", usage=usage)[0] == FINAL
    assert events[0] == "open" and events[-1] == "close"
    assert events.count("open") == events.count("close") == 1
    assert events[-2] == story_engine.BEDTIME_SAFETY
    assert usage.responses == 3


@pytest.mark.parametrize("feedback", ["", "   ", None])
def test_editor_accepts_approval_with_blank_feedback_without_another_request(monkeypatch, feedback):
    payload = APPROVE.model_copy(update={"feedback": feedback}).model_dump_json()
    calls = []

    def reply(**request):
        calls.append(request)
        return SimpleNamespace(
            usage=SimpleNamespace(input_tokens=20, output_tokens=10,
                                  cache_creation_input_tokens=None, cache_read_input_tokens=None),
            stop_reason="end_turn",
            content=[SimpleNamespace(type="text", text=payload)],
        )

    stub_claude(monkeypatch, reply)
    review = story_engine.call_claude(story_engine.EDITOR, {"idea": "A rabbit"}, Review)

    assert review.decision == "approve"
    assert review.feedback == "The editor approved this draft."
    assert len(calls) == 1


def test_blank_revision_feedback_is_still_invalid():
    with pytest.raises(story_engine.ValidationError):
        Review.model_validate({"decision": "revise", "feedback": "", "evidence": "An excerpt.", "preserve": None})


def test_claude_retries_validation_with_the_same_cached_prefix_and_counts_usage(monkeypatch):
    sent = []

    def reply(**request):
        sent.append(request)
        output = "invalid json" if len(sent) == 1 else APPROVE.model_dump_json()
        usage = SimpleNamespace(
            input_tokens=80, output_tokens=30,
            cache_creation_input_tokens=600 if len(sent) == 1 else None,
            cache_read_input_tokens=600 if len(sent) == 2 else None,
        )
        return SimpleNamespace(
            usage=usage, stop_reason="end_turn",
            content=[SimpleNamespace(type="text", text=output)],
        )

    stub_claude(monkeypatch, reply)
    usage = TokenUsage()
    result = story_engine.call_claude(story_engine.EDITOR, {"idea": "A train"}, Review, usage=usage)
    assert result == APPROVE
    assert sent[0]["system"][0] == sent[1]["system"][0]
    assert sent[0]["system"][0]["cache_control"] == {"type": "ephemeral"}
    assert "validation errors" in sent[1]["system"][1]["text"]
    assert sent[0]["messages"] == sent[1]["messages"]
    assert sent[0]["output_config"]["effort"] == "low"
    assert sent[0]["max_tokens"] == 1_200
    assert usage == TokenUsage(
        responses=2, input_tokens=160, output_tokens=60,
        cache_creation_input_tokens=600, cache_read_input_tokens=600,
    )


@pytest.mark.parametrize(
    ("error_type", "provider_status", "message", "status", "detail"),
    [
        (anthropic.AuthenticationError, 401, "invalid key", 502, "rejected the API key"),
        (anthropic.PermissionDeniedError, 403, "denied", 502, "does not have permission"),
        (anthropic.NotFoundError, 404, "missing model", 502, "could not find the requested model"),
        (anthropic.BadRequestError, 400, "Credit balance too low", 502, "insufficient API credits"),
        (anthropic.RateLimitError, 429, "wait", 503, "rate-limiting"),
        (anthropic.APITimeoutError, None, "", 503, "could not connect to Claude"),
        (anthropic.InternalServerError, 529, "overloaded", 502, "HTTP 529"),
    ],
)
def test_provider_failures_return_safe_messages(monkeypatch, error_type, provider_status, message, status, detail):
    request = httpx.Request("POST", "https://api.anthropic.com/v1/messages")
    if provider_status is None:
        error = error_type(request)
    else:
        response = httpx.Response(provider_status, request=request)
        error = error_type(f"{message}: private provider detail", response=response, body=None)

    def fail(*_args, **_kwargs):
        raise error

    monkeypatch.delenv("DEMO_STORY_LIMIT", raising=False)
    monkeypatch.setattr(main, "create_story", fail)
    with TestClient(main.app) as client:
        result = client.post("/api/stories", json={"adventure": "cozy", "idea": "A train"})
    assert result.status_code == status
    assert detail in result.json()["detail"]
    assert "private provider detail" not in result.text


def test_missing_key_returns_setup_message_before_a_provider_call(monkeypatch):
    monkeypatch.delenv("ANTHROPIC_API_KEY", raising=False)
    monkeypatch.delenv("DEMO_STORY_LIMIT", raising=False)
    with TestClient(main.app) as client:
        response = client.post("/api/stories", json={"adventure": "cozy", "idea": "A train"})
    assert response.status_code == 503
    assert "ANTHROPIC_API_KEY" in response.json()["detail"]


@pytest.mark.parametrize(
    "body",
    [{}, {"adventure": "unknown", "idea": "A train"}, {"adventure": "cozy", "idea": " "},
     {"adventure": "mystery", "idea": "x" * 501}, {"adventure": "cozy", "idea": 3}],
)
def test_invalid_input_is_rejected_before_story_generation(monkeypatch, body):
    def unexpected(*_args, **_kwargs):
        pytest.fail("Invalid input reached story generation")

    monkeypatch.setattr(main, "create_story", unexpected)
    with TestClient(main.app) as client:
        assert client.post("/api/stories", json=body).status_code == 422


def test_failed_edit_leaves_approved_story_and_review_available(monkeypatch):
    monkeypatch.delenv("DEMO_STORY_LIMIT", raising=False)
    attempts = []

    def generate(_adventure, _idea, previous, change, *, usage, workflow):
        attempts.append((previous, change))
        if change == "Change the whole plot":
            raise StoryUnavailable("Try a smaller edit.")
        return (FINAL, APPROVE, None) if previous else (DRAFT, APPROVE, None)

    monkeypatch.setattr(main, "create_story", generate)
    with TestClient(main.app) as client:
        result = client.post("/api/stories", json={"adventure": "cozy", "idea": "A train"})
        story_url = f"/api/stories/{result.json()['id']}"
        assert client.post(f"{story_url}/changes", json={"change": "Change the whole plot"}).status_code == 503
        assert client.post(f"{story_url}/changes", json={"change": " "}).status_code == 422
        assert client.post("/api/stories/expired/changes", json={"change": "Add a star"}).status_code == 404
        assert client.get(f"{story_url}/review").json()["requested_change"] is None
        assert client.post(f"{story_url}/changes", json={"change": "Add a star"}).json()["story"] == FINAL.model_dump()
    assert attempts == [(None, None), (DRAFT, "Change the whole plot"), (DRAFT, "Add a star")]


def test_claude_retries_a_truncated_story_with_a_larger_bounded_budget(monkeypatch):
    calls = []
    usage = story_engine.TokenUsage()

    def reply(**request):
        calls.append(request)
        return SimpleNamespace(
            usage=SimpleNamespace(
                input_tokens=30, output_tokens=60,
                cache_creation_input_tokens=None, cache_read_input_tokens=None,
            ),
            stop_reason="max_tokens" if len(calls) == 1 else "end_turn",
            content=[SimpleNamespace(type="text", text="partial output" if len(calls) == 1 else FINAL.model_dump_json())],
        )

    stub_claude(monkeypatch, reply)
    result = story_engine.call_claude(story_engine.STORYTELLER, {"idea": "A train"}, Story, usage=usage)

    assert result == FINAL
    assert [request["max_tokens"] for request in calls] == [2_100, 3_150]
    assert calls[0]["messages"] == calls[1]["messages"]
    assert usage.responses == 2


@pytest.mark.parametrize(
    ("stop_reason", "expected_calls", "message"),
    [
        ("max_tokens", 2, "did not finish"),
        ("refusal", 1, "did not finish"),
        ("end_turn", 2, "invalid response twice"),
    ],
)
def test_claude_does_not_return_incomplete_or_invalid_output(monkeypatch, stop_reason, expected_calls, message):
    calls = []

    def reply(**request):
        calls.append(request)
        return SimpleNamespace(
            usage=SimpleNamespace(
                input_tokens=30, output_tokens=60,
                cache_creation_input_tokens=None, cache_read_input_tokens=None,
            ),
            stop_reason=stop_reason,
            content=[SimpleNamespace(type="text", text="secret invalid provider response")],
        )

    stub_claude(monkeypatch, reply)
    with pytest.raises(StoryUnavailable, match=message) as failure:
        story_engine.call_claude(story_engine.EDITOR, {"idea": "A train"}, Review)

    assert len(calls) == expected_calls
    assert "secret invalid" not in str(failure.value)
    assert all("secret invalid" not in str(request) for request in calls)


@pytest.mark.parametrize(("limit", "status"), [("zero", 503), ("-1", 503), ("0", 429)])
def test_invalid_or_exhausted_demo_limit_blocks_story_generation(monkeypatch, limit, status):
    def unexpected(*_args, **_kwargs):
        pytest.fail("A blocked request reached story generation")

    monkeypatch.setenv("DEMO_STORY_LIMIT", limit)
    monkeypatch.setattr(main, "create_story", unexpected)
    with TestClient(main.app) as client:
        assert client.post("/api/stories", json={"adventure": "cozy", "idea": "A train"}).status_code == status
        assert client.get("/api/health").status_code == 200


def test_story_cache_expires_the_least_recently_used_story(monkeypatch):
    monkeypatch.delenv("DEMO_STORY_LIMIT", raising=False)
    monkeypatch.setattr(main, "stories", OrderedDict())
    monkeypatch.setattr(main, "create_story", lambda *_, **__: (FINAL, APPROVE, None))
    with TestClient(main.app) as client:
        data = {"adventure": "cozy", "idea": "A train"}
        first = client.post("/api/stories", json=data).json()["id"]
        second = client.post("/api/stories", json=data).json()["id"]
        for _ in range(78):
            assert client.post("/api/stories", json=data).status_code == 200
        assert client.get(f"/api/stories/{first}/review").status_code == 200
        assert client.post("/api/stories", json=data).status_code == 200
        assert client.get(f"/api/stories/{second}/review").status_code == 404
        assert client.get(f"/api/stories/{first}/review").status_code == 200



@pytest.mark.parametrize("specialist, idea", [
    ("relationships", "A fox welcomes a lonely owl"),
    ("growth", "An owl learns to make a kite"),
    ("discovery", "A fox finds a pool full of starlight"),
])
def test_cozy_orchestrator_routes_the_brief_to_the_selected_writer(specialist, idea):
    workflow = story_engine.StoryWorkflow()
    scripted, _ = scripted_model(FINAL, APPROVE)

    def model(instructions, fields, schema):
        if schema is story_engine.CozyOpening:
            assert fields["idea"] == idea
            result = scripted(instructions, fields, schema)
            return result.model_copy(update={"assignment": story_engine.CozyPlan(
                specialist=specialist, brief=idea, reason="It fits the main payoff.",
                target_paragraphs=[], mood_shift_requested=False,
            )})
        assert schema is not story_engine.CozyPlan
        return scripted(instructions, fields, schema)

    assert create_story("cozy", idea, model=model, workflow=workflow)[0] == FINAL
    assert workflow.specialist == specialist
    assert workflow.cozy_plan.reason == "It fits the main payoff."


@pytest.mark.parametrize("mood_shift, specialist", [(False, "relationships"), (True, "discovery")])
def test_cozy_change_retains_writer_unless_the_requested_mood_changes(mood_shift, specialist):
    patch = StoryPatch(title=None, replacements=[
        ParagraphReplacement(paragraph_number=2, text=FINAL.paragraphs[1]),
    ])
    scripted, _ = scripted_model(patch, APPROVE)
    prior = story_engine.StoryWorkflow(specialist="relationships")
    workflow = story_engine.StoryWorkflow()

    def model(instructions, fields, schema):
        if schema is story_engine.CozyPlan:
            assert fields["current_specialist"] == "relationships"
            assert fields["previous_story"] == DRAFT.model_dump()
            return story_engine.CozyPlan(
                specialist="discovery", brief="Make the ending fit the request.", reason="A moment of wonder.",
                target_paragraphs=[2], mood_shift_requested=mood_shift,
            )
        if schema is StoryPatch:
            assert fields["target_paragraphs"] == [2]
            assert instructions.endswith(story_engine.COZY_FOCUS[specialist])
        return scripted(instructions, fields, schema)

    updated, _, _ = create_story(
        "cozy", "A little train", DRAFT, "Make the ending more wondrous" if mood_shift else "Explain the sound",
        model=model, workflow=workflow, prior_workflow=prior,
    )
    assert updated == FINAL
    assert workflow.previous_specialist == "relationships"
    assert workflow.specialist == specialist


def test_literal_final_paragraph_overrides_an_invalid_cozy_plan():
    patch = StoryPatch(title=None, replacements=[
        ParagraphReplacement(paragraph_number=2, text=FINAL.paragraphs[1]),
    ])
    scripted, _ = scripted_model(patch, APPROVE)
    workflow = story_engine.StoryWorkflow()

    def model(instructions, fields, schema):
        if schema is story_engine.CozyPlan:
            assert fields["last_paragraph_number"] == 2
            return story_engine.CozyPlan(
                specialist="discovery", brief="Update the ending.", reason="The reader named the location.",
                target_paragraphs=[4], mood_shift_requested=False,
            )
        if schema is StoryPatch:
            assert fields["target_paragraphs"] == [2]
        return scripted(instructions, fields, schema)

    story, _, _ = create_story(
        "cozy", "A train", DRAFT, "Explain the sound in the last paragraph.", model=model, workflow=workflow,
    )
    assert story == FINAL
    assert workflow.cozy_plan.target_paragraphs == [2]


@pytest.mark.parametrize("choice", list(story_engine.MYSTERY_CHOICES))
def test_mystery_cards_route_directly_to_their_writers(monkeypatch, choice):
    monkeypatch.setattr(story_engine, "pick_plot", lambda _: MYSTERY.paragraphs[:-1])
    scripted, _ = scripted_model(MYSTERY, MYSTERY_AUDIT)

    def model(instructions, fields, schema, **kwargs):
        assert schema not in (story_engine.CozyPlan, story_engine.PremiseAudit)
        if schema is story_engine.MysteryEnding:
            assert fields["mystery_choice"] == choice
            assert instructions.endswith(story_engine.MYSTERY_FOCUS[choice])
        return scripted(instructions, fields, schema)

    monkeypatch.delenv("DEMO_STORY_LIMIT", raising=False)
    monkeypatch.setattr(story_engine, "call_claude", model)
    with TestClient(main.app) as client:
        result = client.post("/api/stories", json={"adventure": "mystery", "mystery_choice": choice})
        assert result.status_code == 200
        notes = client.get(f"/api/stories/{result.json()['id']}/review").json()
    assert notes["idea"] == story_engine.MYSTERY_CHOICES[choice]
    assert notes["workflow"]["specialist"] == choice
    assert notes["workflow"]["cozy_plan"] is None


def test_cozy_first_draft_combines_review_and_checks_safety(monkeypatch):
    scripted, _ = scripted_model(FINAL, APPROVE)
    stages = []

    def model(instructions, fields, schema):
        stages.append(schema)
        if schema is story_engine.PremiseAudit:
            assert instructions == story_engine.COMBINED_STORY_REVIEW
            assert fields["candidate"] == FINAL.model_dump()
        return scripted(instructions, fields, schema)

    result, _, _ = create_story("cozy", "A sleeping train", model=model)
    assert result == FINAL
    assert stages == [story_engine.CozyOpening, story_engine.PremiseAudit, story_engine.SafetyAssessment]


def test_new_card_mystery_keeps_the_outline_and_both_judges_before_safety(monkeypatch):
    reviewers = Barrier(2, timeout=5)
    monkeypatch.setattr(story_engine, "pick_plot", lambda _: MYSTERY.paragraphs[:-1])
    scripted, _ = scripted_model(MYSTERY, MYSTERY_AUDIT)
    workflow = story_engine.StoryWorkflow()
    stages = []

    def model(instructions, fields, schema):
        stages.append(schema)
        if schema is story_engine.MysteryEnding:
            assert fields["story_core"] == MYSTERY.paragraphs[:-1]
        if schema in (story_engine.MysteryAudit, story_engine.MysteryLogicReview):
            reviewers.wait()
        if schema is story_engine.SafetyAssessment:
            assert fields["story"] == MYSTERY.model_dump()
            assert workflow.clues
        return scripted(instructions, fields, schema)

    result, _, _ = create_story(
        "mystery", "Find something lost", mystery_choice="search", model=model, workflow=workflow,
    )
    assert result == MYSTERY
    assert stages[0] is story_engine.MysteryEnding and stages[-1] is story_engine.SafetyAssessment
    assert set(stages[1:3]) == {story_engine.MysteryAudit, story_engine.MysteryLogicReview}


@pytest.mark.parametrize("repair_succeeds", [False, True])
def test_mystery_ending_repairs_keep_the_original_clues_and_solution(monkeypatch, repair_succeeds):
    monkeypatch.setattr(story_engine, "pick_plot", lambda _: MYSTERY.paragraphs[:-1])
    original_ending = MYSTERY.paragraphs[-1]
    bad_ending = original_ending + " Then Pip said a robin had hidden the key."
    good_ending = original_ending + " He offered the hook a cookie. It politely declined."
    conflict = story_engine.StoryQuote(paragraph=3, text="a robin had hidden the key")
    bad_audit = MYSTERY_AUDIT.model_copy(update={"continuity": MYSTERY_AUDIT.continuity.model_copy(update={
        "ending": bad_ending, "problem": "Keep the original solution and put the joke after it.",
        "evidence": conflict.text,
    })})
    good_audit = MYSTERY_AUDIT.model_copy(update={
        "continuity": MYSTERY_AUDIT.continuity.model_copy(update={"ending": good_ending}),
        "repair_checks": [story_engine.RepairCheck(number=1, quote="It politely declined.", problem=None)],
    })

    def patch(ending):
        return StoryPatch(title=None, replacements=[ParagraphReplacement(paragraph_number=3, text=ending)])

    responses = [MYSTERY, MYSTERY_AUDIT, patch(bad_ending), bad_audit]
    if repair_succeeds:
        responses.extend([patch(good_ending), good_audit])
    else:
        responses.extend([patch(bad_ending), bad_audit, patch(bad_ending), bad_audit])
    scripted, _ = scripted_model(*responses)
    attempts = []
    premise_checks = []

    def model(instructions, fields, schema, **kwargs):
        if schema is story_engine.PremiseAudit:
            premise_checks.append(fields["requested_change"])
        if schema is StoryPatch:
            assert instructions.endswith(story_engine.MYSTERY_FOCUS["search"])
            assert fields["previous_story"] == MYSTERY.model_dump()
            assert fields["approved_clues"][0]["payoff"]["text"] == MYSTERY_AUDIT.clues[0].payoff
            if fields["editor_note"]:
                attempts.append(fields["editor_actions"])
                assert fields["editor_actions"][0]["paragraph"] == 3
                assert fields["editor_actions"][0]["evidence"] == conflict.text
        return scripted(instructions, fields, schema)

    monkeypatch.delenv("DEMO_STORY_LIMIT", raising=False)
    monkeypatch.setattr(story_engine, "call_claude", model)
    with TestClient(main.app) as client:
        created = client.post("/api/stories", json={"adventure": "mystery", "mystery_choice": "search"})
        assert created.status_code == 200
        original_url = f"/api/stories/{created.json()['id']}"
        update = client.post(original_url + "/changes", json={"change": "Make the ending funnier"})
        if repair_succeeds:
            assert update.status_code == 200
            assert update.json()["story"]["paragraphs"] == [*MYSTERY.paragraphs[:-1], good_ending]
            changed_notes = client.get(f"/api/stories/{update.json()['id']}/review").json()
            assert changed_notes["workflow"]["repairs"] == attempts[0]
            assert changed_notes["workflow"]["clues"] == client.get(original_url + "/review").json()["workflow"]["clues"]
        else:
            assert update.status_code == 503
        assert len(attempts) == (1 if repair_succeeds else 2)
        assert premise_checks == (["Make the ending funnier"] if repair_succeeds else [])
        assert client.get(original_url + "/review").status_code == 200


def test_cozy_plan_and_repair_evidence_go_through_reviewer_safety():
    def safety(fields):
        assert fields["reviewer_details"]["cozy_plan"]["specialist"] == "discovery"
        action, = fields["reviewer_details"]["repairs"]
        assert action["paragraph"] == 2
        assert action["evidence"] == REVISE.evidence
        return story_engine.SafetyAssessment(story_safe=True, reviewer_safe=False)

    model, _ = scripted_model(DRAFT, REVISE, FINAL, APPROVE, safety=safety)
    workflow = story_engine.StoryWorkflow()
    story, _, draft = create_story("cozy", "A little train", model=model, workflow=workflow)
    assert story == FINAL
    assert draft is None
    assert workflow.reviewer_redacted
    assert workflow.specialist == "discovery"
    assert workflow.cozy_plan is None
    assert workflow.repairs == []
