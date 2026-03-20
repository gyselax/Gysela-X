#!/usr/bin/env python3
"""
Formatting tool for Gysela-X Python files.
This script runs Black for formatting and Ruff for linting.
"""

import argparse
import subprocess
import sys
from pathlib import Path


def run_command(cmd: list[str], dry_run: bool = False) -> tuple[bool, bool]:
    """Run a command and return (success_status, changes_detected)."""
    print(f"Running: {' '.join(cmd)}")
    try:
        result = subprocess.run(cmd, capture_output=True, text=True, check=True)
        if result.stdout:
            print(result.stdout)
        return True, False  # Success, no changes
    except subprocess.CalledProcessError as e:
        # Exit code 1 means "changes were made" for formatting tools
        if e.returncode == 1:
            if e.stdout:
                if dry_run:
                    print("Changes that would be made:")
                else:
                    print("Changes made:")
                print(e.stdout)
            if e.stderr:
                print("Additional info:")
                print(e.stderr)
            return True, True  # Success, changes detected
        else:
            print(f"Error running command: {' '.join(cmd)}")
            if e.stderr:
                raise RuntimeError(f"Houston, we have a problem: {e.stderr}")
            return False, False  # Failure, no changes


def find_python_files(directories: list[Path], exclude_patterns: list[str]) -> list[Path]:
    """Find Python files in the specified directories, excluding certain patterns."""
    python_files = []

    missing_dirs = []
    for directory in directories:
        if not directory.exists():
            missing_dirs.append(directory)
            continue

        for file_path in directory.rglob("*.py"):
            # Skip excluded patterns
            if not any(str(pattern) in str(file_path) for pattern in exclude_patterns):
                python_files.append(file_path)

    # Warn about missing directories
    if missing_dirs:
        print(f"Oops! Looks like these directories pulled a Houdini and disappeared: {missing_dirs} 🎩✨")

    return python_files


def main():

    # Get the Gysela-X home directory
    GYSELAX_HOME = Path(__file__).parent.parent.parent

    parser = argparse.ArgumentParser(description="Format Python files using Black and Ruff")
    parser.add_argument("--dry-run", action="store_true", help="Show what would change without modifying files")
    group = parser.add_mutually_exclusive_group()
    group.add_argument(
        "--directories",
        nargs="+",
        type=Path,
        default=[GYSELAX_HOME],
        help="Directories to format (default: processing bin)",
    )
    group.add_argument("--files", nargs="+", type=Path, help="Specific files to format (overrides --directories)")
    parser.add_argument(
        "--exclude",
        nargs="+",
        default=["__pycache__", ".git", "**/vendor/**", GYSELAX_HOME / "gyselalibxx"],
        help="Patterns to exclude from formatting",
    )
    parser.add_argument("--verbose", "-v", action="store_true", help="Verbose output")

    args = parser.parse_args()

    if sys.prefix != sys.base_prefix:
        venv_path = str(Path(sys.prefix).resolve())
        args.exclude.append(venv_path)
        if args.verbose:
            print(f"Automatically excluding active venv: {venv_path}")

    # Find Python files to format
    if args.files:
        # Use specific files if provided
        python_files = [f for f in args.files if f.suffix == ".py" and f.exists()]
    else:
        # Find files in directories
        python_files = find_python_files(args.directories, args.exclude)
    if not python_files:
        print("No Python files found to format.")
        return 0

    if args.verbose:
        print(f"Found {len(python_files)} Python files to format:")
        for file in python_files:
            print(f"  {file}")
        print()

    print(f"Formatting {len(python_files)} Python files...")
    if args.dry_run:
        print("DRY RUN MODE - Showing actual diffs of what would change")
    print()

    # Track if any changes would be made (for dry-run mode)
    changes_detected = False
    pyproject_toml = __file__.replace("format_python_files.py", "pyproject.toml")

    # Step 1: Run Ruff for linting and import sorting
    print("\n==================================================")
    print("Step 1: Running Ruff")
    ruff_cmd = ["ruff", "check", "--config", pyproject_toml]

    if not args.dry_run:
        ruff_cmd.append("--fix")
        ruff_cmd.append("--unsafe-fixes")

    # Add all Python files (convert Path objects to strings)
    ruff_cmd.extend([str(f) for f in python_files])

    success, changes = run_command(ruff_cmd, args.dry_run)
    if not success:
        print("Ruff failed")
        return 1
    changes_detected |= args.dry_run and changes

    # Step 2: Run Black for code formatting
    print("\n==================================================")
    print("Step 2: Running Black for code formatting...")
    black_cmd = ["black", "--config", pyproject_toml]

    if args.dry_run:
        black_cmd.append("--check")
        black_cmd.append("--diff")

    # Add all Python files (convert Path objects to strings)
    black_cmd.extend([str(f) for f in python_files])

    success, changes = run_command(black_cmd, args.dry_run)
    if not success:
        print("Black failed")
        return 1
    if args.dry_run and changes:
        changes_detected = True

    print("\nPython formatting completed successfully!")
    if args.dry_run:
        if changes_detected:
            print("This was a dry run. Changes were detected by one or more tools.\n")
            print("To apply changes locally run:")
            print("python bin/python_formatter/format_python_files.py --verbose")
            return 1
        else:
            print("This was a dry run. No changes needed.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
