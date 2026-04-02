# Python Code Formatting Tool

This directory contains the Python code formatting setup for Gysela-X using **Black** and **Ruff**.

- [**Black**](https://black.readthedocs.io/en/stable/#): Code formatter that automatically formats Python code according to PEP 8
- [**Ruff**](https://docs.astral.sh/ruff/): Fast Python linter and import sorter that replaces multiple tools (flake8, isort, autoflake, etc.)

## Project Structure

The formatting tool is organised in the `bin/python_formatter/` subfolder:

```none
bin/
└── python_formatter/         # Main formatting tool directory
    ├── format_python_files.py # Main formatting script
    ├── pyproject.toml        # Tool configuration
    └── README.md             # This documentation
```

## Quick Start

Get help and see available options:

```bash
python bin/python_formatter/format_python_files.py --help
```

## Prerequisites

Install the required formatting tools:

```bash
pip install black ruff
```

Or install from the project requirements:

```bash
pip install -r processing/requirements.txt
```

## Usage

### Basic Usage

Format all Python files in the default directories (`processing` and `bin`):

```bash
python bin/python_formatter/format_python_files.py
```

### Format Specific Files

Format specific Python files:

```bash
python bin/python_formatter/format_python_files.py --files file1.py file2.py
```

### Format Specific Directories

Format Python files in specific directories:

```bash
python bin/python_formatter/format_python_files.py --directories src tests
```

### Dry Run (Check Only)

See what changes would be made without applying them:

```bash
python bin/python_formatter/format_python_files.py --dry-run
```

### Verbose Output

Get detailed information about what's happening:

```bash
python bin/python_formatter/format_python_files.py --verbose
```

## Command Line Options

- `--dry-run`: Show what would be done without making changes
- `--directories`: Directories to format (default: processing bin)
- `--files`: Specific files to format (overrides --directories)
- `--exclude`: Patterns to exclude from formatting
- `--verbose`: Verbose output

## Configuration

The formatting tools are configured through:

- `pyproject.toml` - Main configuration for isort, black, and ruff
