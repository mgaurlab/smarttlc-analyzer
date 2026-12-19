#!/usr/bin/env python3
"""Start SmartTLC Analyzer:  python run_smarttlc.py [image-or-project] [--check]"""
import sys

try:
    from smarttlc.app import main
except ImportError as exc:
    message = f"Missing dependency: {exc}\nRun: pip install -r requirements.txt"
    try:
        from rich import box
        from rich.panel import Panel
        from rich.console import Console
        Console().print(Panel(message, border_style="red", box=box.ROUNDED))
    except ImportError:
        print(message)
    sys.exit(1)

if __name__ == "__main__":
    sys.exit(main())
