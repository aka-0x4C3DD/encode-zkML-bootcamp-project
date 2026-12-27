---
title: "README Showcase Screenshot, Mermaid Architecture & Sequence Diagrams"
description: "Require an authentic live-UI showcase screenshot and verified Mermaid architecture and sequence diagrams with GitHub-valid syntax in README.md."
type: check
when: "PRs modifying README.md, screenshots/**, AGENTS.md, .github/copilot-instructions.md, or .gitar/rules/**"
actions: "Verify README.md embeds an authentic live-UI showcase screenshot from screenshots/ near the top and contains both a Mermaid flowchart architecture diagram and a Mermaid sequenceDiagram with GitHub-valid syntax and zero unverified symbols."
---

## README Showcase Screenshot, Mermaid Architecture & Sequence Diagrams

When any listed path is changed:

- Confirm `README.md` embeds an authentic, secret-sanitized live-UI showcase screenshot near the top (before `## Architecture`), backed by a real PNG under `screenshots/` and documented in `screenshots/README.md` (never mocked/fabricated or exposing credentials/tokens).
- Confirm `README.md` includes at least one Mermaid `flowchart` architecture diagram and at least one Mermaid `sequenceDiagram`.
- Confirm `flowchart` node labels and `subgraph` titles containing parentheses `()` or brackets `[]` are enclosed in double quotes (for example, `Id["Label (detail)"]` and `subgraph SG["Group (detail)"]`), `sequenceDiagram` `participant` aliases, messages, `Note` text, and `loop` labels are **not** wrapped in surrounding literal double quotes (Mermaid renders outer quotes literally there), zero HTML tags (`<br>`, `<br/>`, `<b>`, `<code>`, etc.) appear in any Mermaid block (nodes, subgraphs, participants, notes, loops, or messages), and only GitHub-supported diagram types are used.
- Confirm all referenced modules, classes, CLI commands and flags, HTTP endpoints, and `ZKML_*` environment variables match the actual codebase (`src/zkml_emotion/**`, `scripts/**`, `Dockerfile`, and `pyproject.toml`).
