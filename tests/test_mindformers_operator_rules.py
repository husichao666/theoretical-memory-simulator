import json
from pathlib import Path

from theoretical_memory_sim.frameworks.mindformers import (
    mindformers_pynative_rules,
)
from theoretical_memory_sim.ir import EvidenceLevel


FIXTURE = (
    Path(__file__).resolve().parent
    / "fixtures"
    / "mindformers_operator_probe_ms2_10.json"
)


def test_runtime_rules_match_saved_tensor_probe_fixture():
    evidence = json.loads(FIXTURE.read_text(encoding="utf-8"))
    observed = {item["name"]: item for item in evidence["operators"]}

    assert evidence["capture_kind"] == "mindspore-pynative-saved-tensors-hooks"
    assert evidence["environment"]["mindspore"] == "2.10.0"
    assert evidence["environment"]["mindformers"] == "1.9.0"

    for rule in mindformers_pynative_rules():
        assert rule.evidence is not None
        assert rule.evidence.level is EvidenceLevel.RUNTIME_VERIFIED
        probe = observed[rule.evidence.probe_name]
        expected = [selector.label() for selector in rule.saved_tensors]
        expected.extend(
            f"auxiliary[{index}]"
            for index, _ in enumerate(rule.auxiliary_saves)
        )
        actual = [
            saved_tensor["selector"]
            for saved_tensor in probe["saved_tensors"]
        ]
        assert actual == expected
        assert probe["fully_consumed"]
        assert probe["backward_completed"]


def test_every_rule_points_to_at_least_one_mindformers_source_location():
    for rule in mindformers_pynative_rules():
        assert rule.evidence is not None
        assert rule.evidence.source_locations
        assert all(
            location.startswith("mindformers/")
            for location in rule.evidence.source_locations
        )
