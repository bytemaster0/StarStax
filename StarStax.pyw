"""Double-click launcher for the StarStax GUI (no console window)."""
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from starstax.gui import main  # noqa: E402

if __name__ == "__main__":
    sys.exit(main(sys.argv))
