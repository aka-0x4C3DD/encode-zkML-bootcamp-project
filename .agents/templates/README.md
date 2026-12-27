# Sanitized AI Agent & Automation Templates (Layer 4)

This directory contains **sanitized, host-agnostic** reference templates for AI coding assistants and automation integrations working with `zkml-emotion`.

## Repository vs. Host Boundary

| Scope | Tracked in Repository | Host-Local Only (Never Committed) |
| :--- | :--- | :--- |
| Agent Instructions | `AGENTS.md`, `.github/copilot-instructions.md`, `.agents/rules/` | `~/.gemini/AGENTS.md`, personal global skills |
| Templates & Manifests | `.agents/templates/*` (placeholder `${ENV_VAR}` syntax only) | Real API keys, OAuth tokens, PATs, `.env` |
| Private Artifacts | None | Private chat transcripts, local `graphify-out/`, `runtime_artifacts/` |

## Setup

1. Copy `.agents/templates/env.agent.example` to your local untracked environment (never commit real credentials).
2. Configure your local MCP client using `.agents/templates/mcp-servers.example.json`, supplying environment variables from your secret store or shell environment.
3. Review `.agents/templates/skills-manifest.json` for recommended quality, security, and documentation workflows.
