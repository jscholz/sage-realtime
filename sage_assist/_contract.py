"""Share the server's contract when installed, otherwise use our bundled copy."""
try:
    from sage_protocol import events
    from sage_protocol.profile import DEFAULT_USER_NAME, Profile, clean
except ModuleNotFoundError as exc:
    if exc.name != "sage_protocol":
        raise
    from ._protocol import events
    from ._protocol.profile import DEFAULT_USER_NAME, Profile, clean
