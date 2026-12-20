"""Structural and safety tests for the exported n8n workflow JSON."""

from __future__ import annotations

import json
import re
from pathlib import Path

WORKFLOW_PATH = Path(__file__).resolve().parent.parent / "workflows" / "lead-qualification.json"

SECRET_PATTERNS = (
    re.compile(r"sk-[A-Za-z0-9]{16,}"),
    re.compile(r"pat-[A-Za-z0-9-]{16,}"),
    re.compile(r"EAA[A-Za-z0-9]{20,}"),
    re.compile(r"gh[po]_[A-Za-z0-9]{20,}"),
)


def _load_workflow() -> dict:
    return json.loads(WORKFLOW_PATH.read_text(encoding="utf-8"))


def test_workflow_file_is_valid_n8n_structure():
    wf = _load_workflow()
    assert isinstance(wf.get("name"), str) and wf["name"]
    assert wf.get("active") is False
    assert isinstance(wf.get("nodes"), list) and len(wf["nodes"]) >= 8
    assert isinstance(wf.get("connections"), dict) and wf["connections"]
    assert wf.get("settings", {}).get("executionOrder") == "v1"


def test_all_connections_reference_existing_nodes():
    wf = _load_workflow()
    node_names = {node["name"] for node in wf["nodes"]}
    assert len(node_names) == len(wf["nodes"]), "Duplicate node names found"

    for source_name, outputs in wf["connections"].items():
        assert source_name in node_names, f"Unknown source node: {source_name}"
        for branch_list in outputs.get("main", []):
            for edge in branch_list:
                assert edge["node"] in node_names, f"Unknown target node: {edge['node']}"


def test_required_pipeline_stages_exist():
    wf = _load_workflow()
    names = {node["name"] for node in wf["nodes"]}
    expected = {
        "Enquiry Webhook",
        "Validate & Normalize",
        "Is Valid Enquiry",
        "OpenAI Lead Scoring",
        "Parse & Guard",
        "Switch on Label",
        "HubSpot Upsert Contact",
        "WhatsApp Sales Alert",
        "Format Run Log",
        "Respond Accepted",
        "Respond Invalid",
    }
    assert expected.issubset(names)


def test_external_http_nodes_have_retries_enabled():
    wf = _load_workflow()
    http_nodes = [n for n in wf["nodes"] if n["type"] == "n8n-nodes-base.httpRequest"]
    assert len(http_nodes) == 3
    for node in http_nodes:
        assert node.get("retryOnFail") is True, f"{node['name']} missing retryOnFail"
        assert node.get("maxTries", 0) >= 3, f"{node['name']} maxTries < 3"


def test_workflow_contains_no_hardcoded_secrets():
    raw = WORKFLOW_PATH.read_text(encoding="utf-8")
    for pattern in SECRET_PATTERNS:
        assert not pattern.search(raw), f"Potential hardcoded secret matched {pattern.pattern}"
