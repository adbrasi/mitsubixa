# Code Style and Conventions

## Python Style
- **Language**: Python 3.11+
- **Encoding**: UTF-8 with explicit encoding declarations
- **Import Style**: Standard library imports first, then third-party, then local
- **String Formatting**: f-strings preferred, with some .format() usage

## Naming Conventions
- **Constants**: UPPER_CASE (e.g., `BASE_DIR`, `TOML_TEMPLATE`)
- **Functions**: snake_case (e.g., `validate_project_name`, `ensure_dirs`)
- **Classes**: PascalCase (e.g., `WanTrainer`, `DownloadConfig`)
- **Variables**: snake_case
- **File Names**: snake_case.py

## Documentation
- **Docstrings**: Minimal, mostly for complex functions
- **Comments**: Portuguese and English mixed, focused on business logic
- **Type Hints**: Used sparingly, mainly for function parameters and returns
- **Error Messages**: Mix of Portuguese and English

## File Structure Patterns
- **CLI Scripts**: Each script has `main()` function and `if __name__ == "__main__"` guard
- **Configuration**: External TOML files for configuration (wan_config.toml)
- **Templates**: String templates for generated files (TOML_TEMPLATE)
- **Path Handling**: Pathlib.Path preferred over os.path

## Error Handling
- **Exceptions**: Custom ValueError for validation
- **Logging**: Basic print statements and structured logging
- **Graceful Degradation**: Fallbacks (e.g., OpenCV when ffmpeg unavailable)

## Dependencies
- **External Tools**: Shell command execution via subprocess
- **Optional Dependencies**: Graceful handling of missing tools
- **Token Management**: Multiple sources with precedence (CLI > hardcoded > env)

## Common Patterns
- **Base Paths**: Centralized path constants (`/workspace`, `/workspace/projects`)
- **Validation**: Input validation with descriptive error messages
- **Progress Tracking**: tqdm for long-running operations
- **Configuration**: External files rather than hardcoded values