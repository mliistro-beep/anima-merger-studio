"""The core request of a temporary merge, made from a `MergeUse`: the headers of the sources are
read, the weights built for model A and the checkpoints recognized.

The app builds it to check the merge before starting (`check_merge`), and the generation script
builds it again from the file of the job right before it merges: the same function on both sides,
so what was checked is what is made. The result is written in bf16, the type the DiT is loaded in.
"""

from anima_merger.core.arch import AnimaModel, detect_anima
from anima_merger.core.io import read_header, refuse_scaled_fp8
from anima_merger.core.merge_request import MergeRequest
from anima_merger.core.precision import Precision
from anima_merger.core.weights_options import build_weights
from anima_merger.preview.connector import refuse_connector
from anima_merger.preview.request import MergeUse

MERGE_PRECISION = Precision.BF16


def build_merge_request(use: MergeUse) -> tuple[AnimaModel, MergeRequest]:
    """Model A and the request that merges the sources of `use`; the typed errors of the files
    (a ComfyUI fp8 scaled file, a file that is not a checkpoint, a model A with the Semantic
    Connector) and of the weights go on."""
    headers = tuple(read_header(path) for path in use.sources)
    refuse_scaled_fp8(headers[0])
    model = detect_anima(headers[0])
    refuse_connector(model)
    weights = build_weights(
        model.profile,
        weights=use.weights,
        preset=use.preset,
        random_seed=use.random_seed,
        low=use.low,
        high=use.high,
    )
    request = MergeRequest(
        method=use.method,
        inputs=headers,
        weights=weights,
        precision=MERGE_PRECISION,
        new_blocks=use.new_blocks,
        seed=use.random_seed,
        hash_sources=False,
    )
    return model, request
