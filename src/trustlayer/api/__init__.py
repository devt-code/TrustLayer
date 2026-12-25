"""The demo service: the API behind the live demo, run by `trustlayer demo`.

The demo pages live on GitHub Pages, as static files. They call this service, which runs
the same core as the gateway and the eval, on Render's free tier.

- `app`: the FastAPI app and its settings.
- `server`: runs it with uvicorn, and bounds what a connection can take.
- `middleware`: what every request passes through: the gate, the headers and the log.
- `limits`: what the gate counts: requests, the processor's time and the day's traffic.
- `workers`: the threads for work that keeps the processor busy.
- `lab`: the Attack Lab, which runs the benchmark's scenarios on demand under any layers.
- `links`: personal links for the connector, signed and expiring, with nothing stored.
- `connector`: checks a link before a request reaches the gateway's hosted mode.

Everything the service knows lives in memory. Nothing is written to disk, and a restart
forgets it all. This package is the only code that imports FastAPI or uvicorn.
"""

from trustlayer.api.app import Settings, create_app
from trustlayer.api.middleware import mask_path
from trustlayer.api.server import default_port, serve

__all__ = ["Settings", "create_app", "default_port", "mask_path", "serve"]
