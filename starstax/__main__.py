import sys

if __name__ == "__main__":
    if len(sys.argv) > 1 and sys.argv[1] in ("stack", "process", "combine", "-h", "--help"):
        from .cli import main as cli_main
        cli_main(sys.argv[1:])
    else:
        from .gui import main
        sys.exit(main(sys.argv))
