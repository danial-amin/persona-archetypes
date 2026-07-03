# Persona paradigms

Paradigms define **how** a persona is written. Definitions and prompts come from your [personas-paradigm](https://github.com/danial-amin/personas-paradigm) repo (local clone: `GitHub/personas-paradigm`).

| ID | Methodology | Source prompt |
|----|-------------|---------------|
| `goal-driven` | Alan Cooper goal-directed design | `goal-driven-persona-prompt.txt` |
| `engaging` | Lene Nielsen engaging personas | `engaging-persona-prompt.txt` |
| `role-based` | Grudin & Pruitt role-based | `role-based-persona-prompt.txt` |
| `extreme` | Extreme / edge users | `extreme-persona-prompt.txt` |
| `proto` | Rapid hypothesis proto-personas | `proto-prompt.txt` |

In this repo, copies live under `prompts/paradigms/`.

## Output formats

Same as `personas-paradigm`:

| Format | Output |
|--------|--------|
| `narrative` | Unified prose (`.txt`) |
| `structured` | JSON with methodology-aligned fields (`.json`) |

Structured schemas are in `persona_archetypes/structured_schemas.py` (from `personas-paradigm/scripts/structured_json_schemas.py`).

## Configuration

Edit `config/paradigms.yaml`:

```yaml
enabled:
  - engaging
  - goal-driven
output_formats:
  - narrative
  - structured
product: "your product or study domain"
```

The `[PRODUCT]` placeholder in paradigm prompts is replaced with `product`.

## Syncing with personas-paradigm

When you update prompts in `personas-paradigm`, re-copy into this repo:

```bash
cp GitHub/personas-paradigm/prompts/*-persona-prompt.txt persona-archetypes/prompts/paradigms/
# rename goal-driven-persona-prompt.txt → goal-driven.txt, etc.
```

Or symlink `prompts/paradigms/` to the source repo if you prefer a single source of truth.
