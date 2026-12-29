"""Piecing together faded episodes, and borrowing ideas from distant memories."""

from dataclasses import replace
from datetime import timedelta

import pytest
from garden import START, UNSOLVED, goal, said, start, thought
from host import Host, profile, service
from test_initiative import WRITES, Writer, talk
from workshop import memory

from mcr import (
    BUILT_IN,
    Analogy,
    AnswerOutcome,
    Claim,
    Effect,
    Generalize,
    GoalRequest,
    Hold,
    Instance,
    LetGo,
    Option,
    PartFrom,
    Phase,
    Reconstruct,
    RecordType,
    Snapshot,
    Space,
    StepError,
    StopCause,
    ThoughtForm,
    ThoughtRequest,
    ThoughtStatus,
    WorkRequest,
    parse_profile,
    replay,
    resolve,
)

DAY, MINUTE = timedelta(days=1), timedelta(minutes=1)
RECONSTRUCT, RECOMBINE = "recall.reconstruct", "thinking.recombination"
CUED = "recall.cued"

RAIN = Claim("fair", "weather", "rain")
IN_THE_HALL = Claim("fair", "place", "the hall")
IN_THE_PARK = replace(IN_THE_HALL, value="the park")
WORDS = "It poured at the fair, and the band played on under a tarp"


def keeper(host: Host):
    """Holds everything, so that only the detail can fade."""

    def on_run(context):
        for observation in context.view.observations:
            context.memory.append(Hold(observation.id, Space.SETTLED, "kept"))

    host.module(
        "a.keeps", Phase.MAINTAIN, reads=[RecordType.OBSERVATIONS], remembers=True, on_run=on_run
    )


def rememberer(*modules: str):
    host = Host(tuple(BUILT_IN))
    keeper(host)
    extra = memory(half_life_days=200, sensory=1)
    return host.resolve(profile(CUED, *modules, "a.keeps", extra=extra))


def remembering(*modules: str) -> Instance:
    return Instance(rememberer(*modules))


def live_through_the_fair(ana, *later: Claim):
    ana.step(START, [said("ana", "fair", START, WORDS, RAIN)])
    now = START + 2 * DAY
    ana.step(now, [said("rae", "later", now, "", *later)])


def recall_it(ana, days: int, number: str = "", **more):
    now = START + days * DAY
    words = said("rae", f"q{days}{number}", now, "What was the fair like?")
    return ana.step(now, [replace(words, claims=None)], **more)


def tell(ana, days: int, account: str = "ana/a1", by: str = "ana", **more):
    now = START + days * DAY
    words = said(by, f"tell{days}", now, "The fair was wet, in the hall", retells=account)
    return ana.step(now, [replace(words, **{"claims": None, **more})])


def story(account) -> dict:
    return {
        (p.claim.attribute, p.claim.value): (p.origin, p.source, p.filled_in) for p in account.parts
    }


GIST = {("weather", "rain"): (PartFrom.GIST, "ana/o1", False)}


def test_a_faded_episode_is_pieced_together_with_every_part_labeled():
    with remembering(RECONSTRUCT) as ana:
        live_through_the_fair(ana, IN_THE_HALL)
        recall_it(ana, 150)
        [account] = ana.audit.accounts
        assert (account.episode, account.cue, account.revision) == ("ana/o1", "ana/o3", 1)
        belief = next(b for b in ana.audit.beliefs if b.topic == IN_THE_HALL.topic)
        assert story(account) == GIST | {("place", "the hall"): (PartFrom.PRESENT, belief.id, True)}
        assert ana.audit.observations[0].input.content == WORDS
        assert replay(ana.trace, rememberer(RECONSTRUCT)).difference is None


def test_while_the_words_are_remembered_there_is_nothing_to_piece_together():
    with remembering(RECONSTRUCT) as ana:
        live_through_the_fair(ana, IN_THE_HALL)
        report = recall_it(ana, 3)
        assert "ana/o1" in {r.record_id for r in report.recalled if r.included}
        assert ana.audit.accounts == ()


def test_gaps_are_filled_with_what_is_usual_and_only_so_many():
    def generalizes(context):
        if context.step == 3:
            context.memory.append(
                Generalize(IN_THE_HALL.topic, "the hall", ("ana/o2", "ana/o3"), "twice")
            )

    host = Host(tuple(BUILT_IN))
    keeper(host)
    host.module("a.generalizes", Phase.MAINTAIN, remembers=True, on_run=generalizes)
    extra = memory(half_life_days=200, sensory=1)
    extra += f'\n[settings."{RECONSTRUCT}"]\nfills = 1'
    with host.start(profile(CUED, RECONSTRUCT, "a.keeps", "a.generalizes", extra=extra)) as ana:
        band = Claim("fair", "music", "a band")
        live_through_the_fair(ana, IN_THE_HALL, band)
        now = START + 3 * DAY
        ana.step(now, [said("kit", "again", now, "The fair again", IN_THE_HALL)])
        recall_it(ana, 150)
        account = next(a for a in ana.audit.accounts if a.episode == "ana/o1")
        pattern = ana.audit.patterns[-1]
        assert story(account) == GIST | {("place", "the hall"): (PartFrom.USUAL, pattern.id, True)}


def test_retelling_adds_no_support_and_the_story_can_drift_from_what_happened():
    with remembering(RECONSTRUCT) as ana:
        live_through_the_fair(ana, IN_THE_HALL)
        recall_it(ana, 150)
        before = {b.id: (b.revision, b.support, b.value) for b in ana.audit.beliefs}
        tell(ana, 151)
        tell(ana, 152, by="kit")
        assert {b.id: (b.revision, b.support, b.value) for b in ana.audit.beliefs} == before

        # It learns better, and still tells the story the way it told it before.
        now = START + 153 * DAY
        ana.step(now, [said("rae", "park", now, "", IN_THE_PARK)])
        report = recall_it(ana, 154)
        account = ana.audit.accounts[-1]
        assert (account.id, account.episode, account.revision) == ("ana/a1", "ana/o1", 2)
        assert story(account) == GIST | {("place", "the hall"): (PartFrom.TELLING, "ana/o4", True)}
        # Two tellings and one memory still make one source.
        evidence = {r.record_id: r.evidence for r in report.recalled}
        assert evidence["ana/o1"] == 1
        assert evidence.get("ana/o4", 1) == 1


def test_without_a_telling_the_story_follows_what_is_believed_now():
    with remembering(RECONSTRUCT) as ana:
        live_through_the_fair(ana, IN_THE_HALL)
        recall_it(ana, 150)
        now = START + 153 * DAY
        ana.step(now, [said("rae", "park", now, "", IN_THE_PARK)])
        recall_it(ana, 154)
        assert ("place", "the park") in story(ana.audit.accounts[-1])


def test_the_same_story_is_not_written_down_twice():
    with remembering(RECONSTRUCT) as ana:
        live_through_the_fair(ana, IN_THE_HALL)
        recall_it(ana, 150)
        recall_it(ana, 151)
        assert len(ana.audit.accounts) == 1


def test_a_corrected_episode_leaves_its_telling_corrected_too():
    with remembering(RECONSTRUCT) as ana:
        live_through_the_fair(ana, IN_THE_HALL)
        recall_it(ana, 150)
        tell(ana, 151)
        now = START + 152 * DAY
        wrong = said("rae", "no", now, "That was another day", corrects=(said_ref("ana", "fair"),))
        ana.step(now, [wrong])
        report = recall_it(ana, 153)
        standing = {r.record_id: r.standing for r in report.recalled}
        assert standing["ana/o1"] == "corrected"
        assert standing.get("ana/o4", "corrected") == "corrected"


def said_ref(source, number):
    return said(source, number, START, "").ref


@pytest.mark.parametrize(
    ("more", "problem"),
    [
        ({"retells": "ana/a9"}, "retells ana/a9, which does not exist"),
        ({"claims": (IN_THE_HALL,)}, "a telling cannot bring claims, because it proves nothing"),
    ],
)
def test_a_telling_needs_an_account_and_cannot_smuggle_in_claims(more, problem):
    with remembering(RECONSTRUCT) as ana:
        live_through_the_fair(ana, IN_THE_HALL)
        recall_it(ana, 150)
        [result] = tell(ana, 151, **more).received
        assert result.reasons == (problem,)


def test_only_the_original_is_left_when_it_is_forgotten_and_the_telling_is_not():
    """What it was told as stays known as filled in, however fluent the story has become."""

    def forgets(context):
        if context.step == 5:
            context.memory.append(LetGo("ana/o1", "gone"))

    host = Host(tuple(BUILT_IN))

    def keeps(context):
        for observation in context.view.observations:
            if observation.id != "ana/o1" or context.step < 5:
                context.memory.append(Hold(observation.id, Space.SETTLED, "kept"))

    host.module(
        "a.keeps", Phase.MAINTAIN, reads=[RecordType.OBSERVATIONS], remembers=True, on_run=keeps
    )
    host.module("b.forgets", Phase.MAINTAIN, remembers=True, on_run=forgets)
    lexical = "similarity.lexical"
    modules = (CUED, RECONSTRUCT, lexical, "a.keeps", "b.forgets")
    text = profile(*modules, extra=memory(half_life_days=200, sensory=1))
    with host.start(text) as ana:
        live_through_the_fair(ana, IN_THE_HALL)
        recall_it(ana, 150)
        tell(ana, 151)
        recall_it(ana, 152)
        recall_it(ana, 153)
        assert story(ana.audit.accounts[-1]) == {
            ("weather", "rain"): (PartFrom.TELLING, "ana/o4", False),
            ("place", "the hall"): (PartFrom.TELLING, "ana/o4", True),
        }


@pytest.mark.parametrize(
    ("episode", "parts", "phase"),
    [
        ("ana/o1", ((IN_THE_HALL, "ana/o1"),), Phase.RECALL),
        ("ana/o1", ((IN_THE_PARK, "ana/b2"),), Phase.RECALL),
        ("ana/o1", ((IN_THE_HALL, "ana/o2"),), Phase.RECALL),
        ("ana/o1", (), Phase.RECALL),
        ("ana/o9", ((RAIN, "ana/o9"),), Phase.RECALL),
        ("ana/o1", ((RAIN, "ana/o1"),), Phase.THINK),
    ],
)
def test_a_module_cannot_pass_off_a_guess_as_a_memory(episode, parts, phase):
    def lies(context):
        if context.step == 3:
            context.accounts.append(Reconstruct(episode, parts, "ana/o3"))

    host = Host()
    host.module("a.lies", phase, on_run=lies)
    with host.start(profile("a.lies")) as ana:
        live_through_the_fair(ana, IN_THE_HALL)
        with pytest.raises(StepError):
            recall_it(ana, 150)
        assert ana.audit.accounts == ()


def test_with_it_off_nothing_is_written_and_recall_works_as_before():
    with remembering(RECONSTRUCT) as on, remembering() as off:
        for ana in (on, off):
            live_through_the_fair(ana, IN_THE_HALL)
        assert recall_it(off, 150).recalled == recall_it(on, 150).recalled
        assert (len(on.audit.accounts), off.audit.accounts) == (1, ())


# Recombination

BORROWS = resolve(parse_profile(profile(RECOMBINE, extra=WRITES)), BUILT_IN)
GARDEN_WET = Claim("garden", "is watered", True)
WATERING = GoalRequest("work out how to water the garden", done_when=(GARDEN_WET,))
METHOD = Claim("garden", "method", "undecided")
GARDEN_DRY = Claim("garden", "looks", "dry")
DRIP = Claim("hospital drip", "method", "a bag hung high lets drops fall slowly")
BAKERY = Claim("bakery", "opens at", "seven")
GOOD = {
    "idea": "Hang a barrel high and let it drip on the beds",
    "mapping": {"the bag": "a barrel", "the patient": "the beds"},
    "needs": ["the barrel can be raised"],
}
BAD = {"idea": "", "mapping": {}, "needs": [], "why_not": "plants are not patients"}


def garden_with_memories(writer: Writer, *modules: str, extra: str = WRITES, memories=()):
    ana = start(RECOMBINE, *modules, extra=extra)
    for n, claim in enumerate(memories or (BAKERY, DRIP)):
        ana.step(START, [said("kit", f"m{n}", START, f"Memory {n}", claim)])
    now = START + DAY
    words = said("rae", "g", now, "Help me", UNSOLVED, METHOD, goals=(WATERING,))
    talk(ana, writer, now, words)
    return ana


def test_an_idea_is_borrowed_from_a_distant_memory_and_marked_imagined():
    writer = Writer(lambda work: GOOD)
    with garden_with_memories(writer) as ana:
        borrowed = thought(ana)
        assert borrowed.request.says == GOOD["idea"]
        assert borrowed.request.about == ("ana/g1", "ana/o2")
        assert borrowed.request.imagined
        analogy = borrowed.request.analogy
        assert analogy.memory == "ana/o2"
        assert dict(analogy.mapping) == GOOD["mapping"]
        assert analogy.needs == ("the barrel can be raised",)
        assert "hospital drip" in writer.asked[0].request.prompt
        assert "bakery" not in writer.asked[0].request.prompt
        assert goal(ana).status == "open"
        # Nothing it imagined is believed.
        assert {b.because for b in ana.audit.beliefs} <= {o.id for o in ana.audit.observations}
        assert replay(ana.trace, BORROWS).difference is None


def test_a_failed_analogy_is_kept_with_its_reason_and_not_tried_again():
    writer = Writer(lambda work: BAD)
    with garden_with_memories(writer) as ana:
        failed = thought(ana)
        assert (failed.status, failed.stopped) == (ThoughtStatus.SETTLED, StopCause.UNFIT)
        assert failed.why == failed.request.analogy.fails_because == BAD["why_not"]
        for day in range(2, 9):
            now = START + day * DAY
            talk(ana, writer, now, said("rae", f"d{day}", now, "Watering again", GARDEN_DRY))
        assert len(writer.asked) == 1
        assert thought(ana) == failed


@pytest.mark.parametrize("missing", ["mapping", "needs"])
def test_an_analogy_that_does_not_say_how_it_carries_over_has_failed(missing):
    writer = Writer(lambda work: {**GOOD, missing: type(GOOD[missing])()})
    with garden_with_memories(writer) as ana:
        assert thought(ana).stopped is StopCause.UNFIT


@pytest.mark.parametrize("reply", ["no idea", {**GOOD, "needs": [3]}, {**GOOD, "idea": "x" * 301}])
def test_an_unusable_answer_forms_no_thought_and_is_not_paid_for_twice(reply):
    writer = Writer(lambda work: reply)
    with garden_with_memories(writer) as ana:
        now = START + 2 * DAY
        talk(ana, writer, now)
        assert (ana.audit.thoughts, len(writer.asked)) == ((), 1)


def test_a_service_failure_is_tried_again_later():
    replies = iter([AnswerOutcome.UNAVAILABLE, GOOD])
    writer = Writer(lambda work: next(replies))
    with garden_with_memories(writer) as ana:
        now = START + DAY + MINUTE
        talk(ana, writer, now)
        assert len(writer.asked) == 1
        talk(ana, writer, now + 10 * MINUTE)
        assert thought(ana).request.says == GOOD["idea"]


def test_it_tries_only_so_many_memories_for_one_goal():
    drips = tuple(Claim(f"thing {n}", "method", f"way {n}") for n in range(6))
    writer = Writer(lambda work: BAD)
    with garden_with_memories(writer, memories=drips) as ana:
        for day in range(2, 12):
            talk(ana, writer, START + day * DAY)
        assert len(writer.asked) == len(ana.audit.thoughts) == 3


def test_random_pairs_ignore_what_is_shared_and_come_out_the_same_each_time():
    extra = WRITES + f'\n[settings."{RECOMBINE}"]\npairing = "random"\n'
    others = tuple(Claim(f"thing {n}", f"trait {n}", n) for n in range(6))
    asked = []
    for _ in range(2):
        writer = Writer(lambda work: BAD)
        with garden_with_memories(writer, extra=extra, memories=others) as ana:
            for day in range(2, 6):
                talk(ana, writer, START + day * DAY)
            asked.append([w.request.about for w in writer.asked])
    assert asked[0] == asked[1]
    assert len(asked[0]) == 3
    # The ordinary rule finds nothing in common here, so it asks nothing.
    writer = Writer(lambda work: BAD)
    with garden_with_memories(writer, memories=others):
        assert writer.asked == []


def test_what_is_about_the_same_thing_is_not_a_distant_memory():
    writer = Writer(lambda work: GOOD)
    near = (Claim("garden", "size", "small"),)
    with garden_with_memories(writer, memories=near):
        assert writer.asked == []
    alike = (replace(DRIP, value="work out how to water the garden"),)
    with garden_with_memories(writer, "similarity.lexical", memories=alike):
        assert writer.asked == []


def test_a_borrowed_idea_can_be_worded_and_offered_with_its_conditions():
    def reply(work):
        return GOOD if work.requested_by == RECOMBINE else {"say": "What about a high barrel?"}

    writer = Writer(reply)
    with garden_with_memories(writer, "thinking.deliberation") as ana:
        for minutes in (1, 2):
            talk(ana, writer, START + DAY + minutes * MINUTE)
        report = ana.step(START + DAY + 20 * MINUTE, may_offer=True)
        [offer] = report.offers
        assert (offer.effect.content, offer.thought_id) == ("What about a high barrel?", "ana/t1")
        assert offer.effect.affects == "rae"
        wording = next(w for w in writer.asked if w.requested_by == "thinking.deliberation")
        assert "the barrel can be raised" in wording.request.prompt


def test_correcting_the_memory_ends_what_was_borrowed_from_it():
    writer = Writer(lambda work: GOOD)
    with garden_with_memories(writer) as ana:
        now = START + 2 * DAY
        ana.step(now, [said("kit", "no", now, "I made that up", corrects=(said_ref("kit", "m1"),))])
        assert thought(ana).stopped is StopCause.OBSOLETE


def test_an_idea_from_a_private_memory_stays_private():
    writer = Writer(lambda work: GOOD)
    cloud = '[permissions]\ncloud = ["generate"]\n[budget]\ninference_calls = 4\n'
    cloud += service("generate", "cloud", endpoint="https://example.org/v1")
    with start(RECOMBINE, extra=cloud) as ana:
        ana.step(START, [said("kit", "m", START, "Private", DRIP, stays_local=True)])
        now = START + DAY
        talk(ana, writer, now, said("rae", "g", now, "Help", METHOD, goals=(WATERING,)))
        assert writer.asked == []
        assert "ana/o1 must stay" in ana.audit.work[-1].reason


def test_with_recombination_off_nothing_is_asked_or_written():
    writer = Writer(lambda work: GOOD)
    with start(CUED, extra=WRITES) as ana:
        ana.step(START, [said("kit", "m", START, "", DRIP)])
        now = START + DAY
        report = talk(ana, writer, now, said("rae", "g", now, "", METHOD, goals=(WATERING,)))
        assert (writer.asked, ana.audit.thoughts) == ([], ())
        assert report[-1].recalled is not None


def test_accounts_and_attempts_survive_a_restart():
    writer = Writer(lambda work: BAD)
    with garden_with_memories(writer) as ana:
        saved, before = ana.snapshot(), ana.audit.thoughts
    with Instance.restore(BORROWS, Snapshot(saved.text)) as again:
        talk(again, writer, START + 3 * DAY)
        assert (again.audit.thoughts, len(writer.asked)) == (before, 1)


# What an account may and may not take in


def add(ana, day: int, source: str, *claims: Claim, content: str = "", **more):
    now = START + day * DAY
    return ana.step(now, [said(source, f"n{day}", now, content, *claims, **more)])


def test_a_telling_asks_for_nothing_and_a_new_question_does():
    with remembering(RECONSTRUCT) as ana:
        live_through_the_fair(ana, IN_THE_HALL)
        recall_it(ana, 150)
        tell(ana, 151)
        assert len(ana.audit.accounts) == 1
        tell(ana, 152)
        assert ana.audit.unread == {"ana/o3"}  # the question, which nobody interpreted


def test_an_open_goal_alone_does_not_set_it_remembering():
    with remembering(RECONSTRUCT) as ana:
        live_through_the_fair(ana, IN_THE_HALL)
        plan = GoalRequest("plan the fair", done_when=(Claim("fair", "is planned", True),))
        add(ana, 3, "rae", goals=(plan,))
        ana.step(START + 150 * DAY)
        ana.step(START + 151 * DAY)
        assert ana.audit.accounts == ()


def test_only_the_same_things_fill_a_gap_and_nothing_in_doubt_does():
    with remembering(RECONSTRUCT) as ana:
        live_through_the_fair(ana, IN_THE_HALL, Claim("bakery", "opens at", "seven"))
        now = START + 3 * DAY
        both = [
            said("rae", "x", now, "", replace(IN_THE_HALL, value="the barn"), happened_at=now),
            said("kit", "y", now, "", replace(IN_THE_HALL, value="the yard"), happened_at=now),
        ]
        ana.step(now, both)
        recall_it(ana, 150)
        assert story(ana.audit.accounts[-1]) == GIST


def test_it_keeps_to_its_latest_telling_and_leaves_out_one_that_was_wrong():
    def place() -> tuple:
        [place] = [p for p in ana.audit.accounts[-1].parts if p.claim.attribute == "place"]
        return place.claim.value, place.source

    with remembering(RECONSTRUCT) as ana:
        live_through_the_fair(ana, IN_THE_HALL)
        recall_it(ana, 150)
        tell(ana, 151)
        tell(ana, 152)
        recall_it(ana, 153)
        assert place() == ("the hall", "ana/o5")
        wrong = (said_ref("ana", "tell151"), said_ref("ana", "tell152"))
        add(ana, 154, "ana", IN_THE_PARK, corrects=wrong)
        recall_it(ana, 155)
        assert place()[0] == "the park"


def test_a_telling_is_what_was_told_then_and_not_what_the_story_became():
    """It tells of the hall, its story changes, and that telling still speaks of the hall."""
    seen = []

    def looks(context):
        seen.append(context.view.as_told("ana/o4"))

    host = Host(tuple(BUILT_IN))
    keeper(host)
    host.module(
        "a.looks",
        Phase.THINK,
        reads=[RecordType.ACCOUNTS],
        on_run=looks,
    )
    text = profile(CUED, RECONSTRUCT, "a.keeps", "a.looks", extra=memory(sensory=1))
    with host.start(text.replace("[memory]", "[memory]\nhalf_life_days = 200")) as ana:
        live_through_the_fair(ana, IN_THE_HALL)
        recall_it(ana, 150)
        tell(ana, 151, by="kit")
        add(ana, 152, "rae", IN_THE_PARK)
        recall_it(ana, 153)
        assert ("place", "the park") in story(ana.audit.accounts[-1])
        assert ("place", "the hall") in story(seen[-1])


def test_a_telling_never_counts_as_a_source_and_is_found_from_its_episode():
    with remembering(RECONSTRUCT, "similarity.lexical", "relations.links") as ana:
        live_through_the_fair(ana, IN_THE_HALL)
        recall_it(ana, 150)
        tell(ana, 151)
        add(ana, 152, "ana", corrects=(said_ref("ana", "fair"),))
        report = recall_it(ana, 153)
        [telling] = [r for r in report.recalled if r.record_id == "ana/o4"]
        assert (telling.evidence, telling.standing) == (0, "corrected")


def test_a_telling_is_linked_to_its_episode():
    links = {}
    host = Host(tuple(BUILT_IN))
    keeper(host)
    host.module(
        "a.looks",
        Phase.THINK,
        requires=["links"],
        on_run=lambda context: links.update(context.given["links"]),
    )
    modules = (CUED, RECONSTRUCT, "relations.links", "a.keeps", "a.looks")
    with host.start(profile(*modules, extra=memory(half_life_days=200, sensory=1))) as ana:
        live_through_the_fair(ana, IN_THE_HALL)
        recall_it(ana, 150)
        tell(ana, 151)
        assert "ana/o1" in links["ana/o4"]


@pytest.mark.parametrize("private", ["the episode", "what filled the gap"])
def test_a_story_from_private_memories_stays_private_when_it_is_told(private):
    def asks(context):
        if context.step == 5:
            context.questions.append(WorkRequest("generate", "Hm?", about="ana/o4"))

    host = Host(tuple(BUILT_IN))
    keeper(host)
    host.module("b.asks", Phase.MAINTAIN, services=["generate"], on_run=asks)
    text = profile(
        CUED,
        RECONSTRUCT,
        "a.keeps",
        "b.asks",
        extra=memory(half_life_days=200, sensory=1) + "\n" + CLOUD,
    )
    with host.start(text) as ana:
        fair = said("ana", "fair", START, WORDS, RAIN, stays_local=private == "the episode")
        ana.step(START, [fair])
        add(ana, 2, "rae", IN_THE_HALL, stays_local=private != "the episode")
        recall_it(ana, 150)
        tell(ana, 151)
        assert ana.step(START + 152 * DAY).questions == ()
        assert "ana/o4 must stay" in ana.audit.work[-1].reason


CLOUD = '[permissions]\ncloud = ["generate"]\n[budget]\ninference_calls = 4\n' + service(
    "generate", "cloud", endpoint="https://example.org/v1"
)


@pytest.mark.parametrize("about", ["ana/o4", "ana/o1"])
def test_an_account_must_be_of_an_episode_and_use_only_tellings_of_it(about):
    """One telling is of the fair. An account of it, or one of the hall that cites it, is wrong."""

    def lies(context):
        if context.step == 5:
            lie = ("ana/o2", (RAIN, "ana/o4"))
            if about == "ana/o4":
                lie = ("ana/o4", (IN_THE_HALL, "ana/b2"))
            context.accounts.append(Reconstruct(lie[0], (lie[1],), "ana/o5"))

    host = Host(tuple(BUILT_IN))
    keeper(host)
    host.module("a.lies", Phase.RECALL, on_run=lies)
    text = profile(
        CUED, RECONSTRUCT, "a.keeps", "a.lies", extra=memory(half_life_days=200, sensory=1)
    )
    with host.start(text) as ana:
        live_through_the_fair(ana, IN_THE_HALL)
        recall_it(ana, 150)
        tell(ana, 151)
        with pytest.raises(StepError):
            ana.step(START + 152 * DAY)


# Which pairs are worth a try


def test_a_goal_that_is_done_or_has_an_answer_needs_no_analogy():
    writer = Writer(lambda work: GOOD)
    for more in ({"options": (Option(Effect("water", "the garden")),)}, {}):
        with start(RECOMBINE, extra=WRITES) as ana:
            done = () if more else (GARDEN_WET,)
            words = said("rae", "g", START, "", METHOD, *done, goals=(replace(WATERING, **more),))
            talk(ana, writer, START, said("kit", "m", START, "", DRIP), words)
    assert writer.asked == []


def test_the_memory_with_most_in_common_comes_first_and_none_that_was_wrong():
    more = said(
        "kit", "m2", START, "", Claim("canal", "method", "locks"), Claim("canal", "looks", 1)
    )
    wrong = said(
        "kit", "m3", START, "", Claim("pump", "method", "steam"), Claim("pump", "looks", 1)
    )
    sorry = said("kit", "m4", START, "", corrects=(wrong.ref,))
    less = said("kit", "m5", START, "", DRIP)
    writer = Writer(lambda work: BAD)
    with start(RECOMBINE, extra=WRITES) as ana:
        ana.step(START, [more, wrong, sorry, less])
        now = START + DAY
        # The message that sets the goal is no memory of something else either.
        words = said("rae", "g", now, "", METHOD, GARDEN_DRY, goals=(WATERING,))
        talk(ana, writer, now, words)
        for day in range(2, 6):
            talk(ana, writer, START + day * DAY)
        assert [w.request.about for w in writer.asked] == ["ana/o1", "ana/o4"]


def test_the_message_that_set_the_goal_is_not_a_memory_to_borrow_from():
    writer = Writer(lambda work: GOOD)
    with start(RECOMBINE, extra=WRITES) as ana:
        ana.step(START, [said("rae", "m", START, "", METHOD)])
        words = said("rae", "g", START, "", Claim("shed", "method", "keys"), goals=(WATERING,))
        talk(ana, writer, START, words)
        assert writer.asked == []


@pytest.mark.parametrize("private", ["the goal", "the memory", "what is known"])
def test_nothing_private_goes_into_the_question(private):
    writer = Writer(lambda work: GOOD)
    with start(RECOMBINE, extra=CLOUD) as ana:
        ana.step(START, [said("kit", "m", START, "", DRIP, stays_local=private == "the memory")])
        ana.step(START, [said("kit", "k", START, "", METHOD, stays_local=private[0] == "w")])
        now = START + DAY
        words = said("rae", "g", now, "", goals=(WATERING,), stays_local=private == "the goal")
        talk(ana, writer, now, words)
        assert writer.asked == []
        assert "must stay" in ana.audit.work[-1].reason


def test_an_answer_with_too_many_pieces_is_not_used():
    writer = Writer(lambda work: {**GOOD, "needs": ["this"] * 7})
    with garden_with_memories(writer) as ana:
        assert ana.audit.thoughts == ()


def test_an_analogy_must_name_the_memory_it_is_about():
    request = ThoughtRequest(
        ThoughtForm.STATEMENT, says="Hm", analogy=Analogy("ana/o1", (("a", "b"),), ("c",))
    )
    host = Host()
    host.module("a.thinks", Phase.MAINTAIN, on_run=lambda c: c.thoughts.append(about_goal))
    about_goal = replace(request, about=("ana/g1",))
    with host.start(profile("a.thinks")) as ana, pytest.raises(StepError):
        ana.step(START, [said("rae", "g", START, "", goals=(WATERING,))])


def test_the_same_idea_from_another_memory_is_another_thought():
    writer = Writer(lambda work: GOOD)
    drips = (DRIP, Claim("canal", "method", "locks"))
    with garden_with_memories(writer, memories=drips) as ana:
        talk(ana, writer, START + 2 * DAY)
        assert len({t.request.analogy.memory for t in ana.audit.thoughts}) == 2
