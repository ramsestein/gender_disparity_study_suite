# Contributing

Thank you for considering contributing to the Gender Disparity Suite!

## Development Setup

1. Clone the repository and create a virtual environment:
   ```bash
   python -m venv venv
   source venv/bin/activate  # Linux/macOS
   # or: venv\Scripts\activate  # Windows
   ```

2. Install the package in editable mode with development dependencies:
   ```bash
   pip install -e ".[dev]"
   ```

3. Install the frontend dependencies:
   ```bash
   cd frontend
   npm install
   ```

## Code Quality

Before submitting a pull request, run the quality gates locally:

```bash
# Linting (ruff)
ruff check gender_disparity tests

# Formatting
ruff format gender_disparity tests

# Tests (pytest)
pytest tests/ -v
```

All checks must pass. The project uses:
- **ruff** for linting and formatting
- **pytest** for unit and end-to-end tests
- **mypy** (optional) for static type checking

## Branching Model

- `main` — stable releases
- `feature/<name>` — new features
- `fix/<name>` — bug fixes

## Pull Request Process

1. Open an issue describing the bug or feature.
2. Fork the repository and create a branch from `main`.
3. Write or update tests to cover the change.
4. Ensure `ruff check` and `pytest` pass.
5. Open a PR referencing the issue and describing the change.

## Commit Messages

Use conventional commits when possible:
- `feat:` new feature
- `fix:` bug fix
- `docs:` documentation only
- `test:` adding or updating tests
- `refactor:` code change that neither fixes a bug nor adds a feature

## Reporting Bugs

When reporting a bug, please include:
- Python version and OS
- Steps to reproduce
- Expected vs actual behavior
- Full traceback (if applicable)
- Relevant `config.yaml` snippets (redact tokens)
