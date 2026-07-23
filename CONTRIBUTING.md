# Contributing to LTX Avatar Enhancer

Thank you for your interest in contributing! This document provides guidelines for contributing to the project.

## Development Setup

```bash
# Clone your fork
git clone https://github.com/YOUR_USERNAME/ltx-avatar-enhancer.git
cd ltx-avatar-enhancer

# Install in development mode
pip install -e ".[dev]"

# Install pre-commit hooks
pre-commit install
```

## Code Style

- Follow PEP 8 for Python code
- Use type hints where appropriate
- Add docstrings to all public functions/classes
- Run `black` and `flake8` before committing

## Testing

```bash
# Run tests
pytest tests/

# Run with coverage
pytest --cov=src tests/
```

## Pull Request Process

1. Fork the repository
2. Create a feature branch: `git checkout -b feature/amazing-feature`
3. Make your changes
4. Add tests for new functionality
5. Update documentation
6. Commit with clear messages
7. Push to your fork
8. Open a Pull Request

## Commit Message Format

```
type(scope): subject

body (optional)

footer (optional)
```

Types: `feat`, `fix`, `docs`, `style`, `refactor`, `test`, `chore`

Example:
```
feat(audio): add support for HuBERT encoder

Implements HuBERT as an alternative to Whisper for audio feature extraction.
Includes adapter compatibility layer.
```

## Areas for Contribution

- Additional audio encoders (Wav2Vec2, HuBERT, Data2Vec)
- New reward model dimensions
- Improved upscaling networks
- Additional ComfyUI nodes
- Performance optimizations
- Documentation improvements
- Bug fixes

## Code of Conduct

Be respectful, constructive, and inclusive in all interactions.

## Questions?

Open a [Discussion](https://github.com/yourusername/ltx-avatar-enhancer/discussions) or [Issue](https://github.com/yourusername/ltx-avatar-enhancer/issues).
