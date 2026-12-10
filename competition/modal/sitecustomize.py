"""Container-local port fix for the reference kit.

The Halo image's ``net.ipv4.ip_local_port_range`` starts at 16000, below ``tests/common/ports.py``'s 20000 pool
floor, so the kit's ``free_port()`` raises before every torchrun launch. This sitecustomize replaces it with an
ephemeral bind on the dedicated benchmark container. It changes no kit file and applies to both the base and the
head tree.
"""

import socket

try:
    import tests.common.ports as ports
except Exception:
    ports = None


if ports is not None:
    _issued = set()

    def free_port() -> int:
        while True:
            with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as probe:
                probe.bind(("", 0))
                port = probe.getsockname()[1]
            if port not in _issued:
                _issued.add(port)
                return port

    ports.free_port = free_port
