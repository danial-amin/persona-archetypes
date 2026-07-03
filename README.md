# persona-archetypes

Generate personas from **your research data** by categorizing users into **archetypes**, then rendering each archetype through persona **paradigms** from [personas-paradigm](https://github.com/danial-amin/personas-paradigm).

## Workflow

```
Configure taxonomy  →  Add data  →  Categorize archetypes  →  Generate per paradigm
```

See [docs/STRATEGY.md](docs/STRATEGY.md) and [docs/PARADIGMS.md](docs/PARADIGMS.md).

## Paradigms (from personas-paradigm)

| Paradigm | Methodology |
|----------|-------------|
| `goal-driven` | Alan Cooper goal-directed design |
| `engaging` | Lene Nielsen engaging personas |
| `role-based` | Grudin & Pruitt role-based |
| `extreme` | Extreme / edge users |
| `proto` | Rapid hypothesis proto-personas |

Each paradigm supports **narrative** (`.txt`) and **structured** (`.json`) output.

## Setup

```bash
python3 -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
cp .env.example .env
```

## Commands

```bash
python -m persona_archetypes status
python -m persona_archetypes prepare --data data/raw/*
python -m persona_archetypes categorize --data data/raw/*
python -m persona_archetypes generate --all
```

## Related repos

- [personas-paradigm](https://github.com/danial-amin/personas-paradigm) — paradigm prompts, experiment runner, structured schemas
- [persona-stereotypes](../persona-stereotypes) — personas from interview CSVs (different project)
