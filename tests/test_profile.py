"""Which profiles are accepted, and does the user learn everything that is wrong at once?"""

import pytest
from host import Host, at, profile

from mcr import ProfileError, Setting, load_profile, parse_profile


def problems(call) -> list[str]:
    with pytest.raises(ProfileError) as caught:
        call()
    return [str(problem) for problem in caught.value.problems]


def test_every_problem_in_a_file_is_reported_together():
    text = """
        [instance]
        id = "two words"
        development = "paused"
        [modules]
        recall.cued = "on"
        "field.latent" = "shadow"
        "thinking.reflection" = true
        [budget]
        inference_calls = -2
        tokens = 9
        [permissions]
        cloud = "yes"
        [services.dream]
        [services.decide]
        location = "nearby"
        driver = "systemone"
        endpoint = "https://fixture:invalid@localhost"
        [plugins]
    """
    assert problems(lambda: parse_profile(text)) == [
        "plugins: is not supported by this version of MCR",
        "instance.id: is required, using letters, digits, hyphens and underscores",
        'instance.development: must be "live" or "frozen"',
        "budget.tokens: is not supported by this version of MCR",
        "budget.inference_calls: must be a whole number of 0 or more",
        'permissions.cloud: must be a list from "decide" or "generate" or "embed"',
        'services.dream: must be one of "decide" or "generate" or "embed"',
        'services.decide.location: must be "local" or "cloud"',
        "services.decide: needs either model or model_env",
        "services.decide.endpoint: must start with http:// or https:// and contain no login",
        'modules.recall: is not a module ID. Write the full ID in quotes, like "recall.cued"',
        'modules."field.latent": shadow mode is not supported by this version of MCR',
        'modules."thinking.reflection": must be "on" or "off"',
    ]


def test_a_file_saved_with_a_byte_order_mark_is_read(tmp_path):
    path = tmp_path / "ana.toml"
    path.write_bytes(b'\xef\xbb\xbf[instance]\nid = "ana"\n')
    assert load_profile(path).instance_id == "ana"


def test_missing_requirement_names_the_modules_that_could_fill_it():
    host = Host()
    host.module("field.latent", requires=["similarity"])
    host.module("similarity.lexical", provides=["similarity"])
    host.module("similarity.embedding", provides=["similarity"])

    assert problems(lambda: host.start(profile("field.latent"))) == [
        'modules."field.latent": requires "similarity", and nothing turned on provides it. '
        "Available providers: similarity.embedding, similarity.lexical"
    ]
    assert host.events == []


def test_cycle_reports_its_path_and_builds_nothing():
    host = Host()
    host.module("identity.style", provides=["strategy"], requires=["self-estimate"])
    host.module("identity.self", provides=["self-view"], requires=["strategy"])
    host.module("identity.metacognition", provides=["self-estimate"], uses=["self-view"])
    host.module("recall.cued")

    names = ["identity.style", "identity.self", "identity.metacognition", "recall.cued"]
    [problem] = problems(lambda: host.start(profile(*names)))
    assert (
        'identity.metacognition uses "self-view" from identity.self; '
        'identity.self requires "strategy" from identity.style; '
        'identity.style requires "self-estimate" from identity.metacognition'
    ) in problem
    assert host.events == []


def test_a_loop_through_the_previous_step_is_allowed():
    host = Host()
    host.module("identity.style", provides=["strategy"], requires=["self-estimate"])
    host.module("identity.metacognition", provides=["self-estimate"], uses_previous=["strategy"])

    with host.start(profile("identity.style", "identity.metacognition")) as instance:
        assert [run.module_id for run in instance.step(at("09:00")).ran] == [
            "identity.metacognition",
            "identity.style",
        ]


def test_two_providers_of_one_capability_are_refused():
    host = Host()
    host.module("similarity.lexical", provides=["similarity"])
    host.module("similarity.embedding", provides=["similarity"])

    assert problems(lambda: host.start(profile("similarity.lexical", "similarity.embedding"))) == [
        'modules: "similarity" is provided by similarity.embedding, similarity.lexical. '
        "Turn on only one"
    ]


def test_unknown_names_and_wrong_types_are_refused():
    host = Host()
    host.module("recall.cued", settings={"limit": Setting(5, "Most results returned")})
    extra = '[settings."recall.cued"]\nlimit = true\nlimt = 3\n[settings."recall.lost"]\nx = 1'

    assert problems(lambda: host.resolve(profile("recall.missing", extra=extra))) == [
        'modules."recall.missing": no such module is available',
        'settings."recall.cued".limit: expected int, got bool',
        'settings."recall.cued".limt: no such setting',
        'settings."recall.lost": no such module is available',
    ]


def test_record_shows_every_setting_with_its_source_and_every_version():
    host = Host()
    host.module(
        "recall.cued",
        uses=["field"],
        settings={"limit": Setting(5, "Most results"), "decay": Setting(0.5, "Fading rate")},
    )
    host.module("field.latent", provides=["field"])

    record = host.resolve(
        profile("recall.cued", extra='[settings."recall.cued"]\ndecay = 1')
    ).record()

    assert record["modules"] == [
        {
            "id": "recall.cued",
            "version": "1.0",
            "state_version": 1,
            "phases": ["think"],
            "reads": [],
            "services": [],
            "learning": None,
            "capabilities": {"field": None},
            "settings": {
                "decay": {"value": 1.0, "source": "profile"},
                "limit": {"value": 5, "source": "default"},
            },
        }
    ]
    assert record["off"] == ["field.latent"]
    assert record["development"] == {"value": "live", "source": "default"}
    assert set(record["versions"]) == {"mcr", "python"}


def test_hash_ignores_layout_and_changes_with_any_setting():
    host = Host()
    host.module("recall.cued", settings={"limit": Setting(5, "Most results")})
    host.module("recall.spreading")

    def hash_of(text: str) -> str:
        return host.resolve(text).record()["hash"]

    base = hash_of(profile("recall.cued", "recall.spreading"))
    assert hash_of(profile("recall.spreading", "recall.cued")) == base
    changed = profile("recall.cued", "recall.spreading", extra='[settings."recall.cued"]\nlimit=6')
    assert hash_of(changed) != base
