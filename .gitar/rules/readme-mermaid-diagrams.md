---
title: "README Mermaid Architecture & Sequence Diagrams"
description: "Require verified Mermaid architecture and sequence diagrams with GitHub-valid syntax in README.md."
type: check
when: "PRs modifying README.md, AGENTS.md, .github/copilot-instructions.md, or .gitar/rules/**"
actions: "Verify README.md contains both a Mermaid flowchart architecture diagram and a Mermaid sequenceDiagram with GitHub-valid syntax and zero unverified symbols."
---

## README Mermaid Architecture & Sequence Diagrams

When any listed path is changed:

- Confirm `README.md` includes at least one Mermaid `flowchart` architecture diagram and at least one Mermaid `sequenceDiagram`.
- Confirm every Mermaid node label and `subgraph` title containing parentheses `()` or brackets `[]` is enclosed in double quotes (for example, `Id["Label (detail)"]` and `subgraph SG["Group (detail)"]`), zero HTML tags (`<br>`, `<br/>`, `<b>`, etc.) appear in any Mermaid block (nodes, subgraphs, participants, notes, or messages), and only GitHub-supported diagram types are used.
- Confirm all referenced modules, classes, CLI commands and flags, HTTP endpoints, and `ZKML_*` environment variables match the actual codebase (`src/zkml_emotion/**`, `scripts/**`, `Dockerfile`, and `pyproject.toml`).
