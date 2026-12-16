"""Three separate ingress ports converging on one explicit contract."""

from .interaction import InteractionAnimation
from .video import GeneratedVideo, SearchVideo

PORTS = {
    "search": SearchVideo(),
    "generate": GeneratedVideo(),
    "interaction": InteractionAnimation(),
}


def ingest(route, source, **options):
    if route not in PORTS:
        raise ValueError(f"Unknown input port {route}")
    return PORTS[route].load(source, **options)
