"""Opt-in conservative spans and symmetric edge coverage for the X5 T2 build."""

import hashlib
from textwrap import indent


_SPANS = "robocasa_batch_emit_row_spans_vec.h"
_RASTER = "robocasa_batch_raster_tiles_linear_vec.h"

# Ascriptor 8222cd1. Pin the complete inputs, including UB layout and instruction order.
_BASE = {
    _SPANS: "f53767c5fbb93d3813d4e9e794933024c8d18f47960b44e77d68acc81240844b",
    _RASTER: "e9ab37e4f02a93781f76435185f14afa7a499b7a39765577fd8fb153425e5adf",
}

# In this packet w0 and w1 already hold the BC and CA determinants times inverse area.
# Scratch still contains inverse area. Reuse the third weight and coverage buffers until
# the coverage comparison, then restore the original subtraction order for depth.
_AB = """PipeBarrier<PIPE_V>();
SetMaskCount();
SetVectorMask(64);
vmul(w2.ptr(), ax.ptr(), by.ptr(), 1, 1, 1, 1, 0, 0, 0);
vmul(coverage.ptr(), bx.ptr(), ay.ptr(), 1, 1, 1, 1, 0, 0, 0);
PipeBarrier<PIPE_V>();
vsub(w2.ptr(), w2.ptr(), coverage.ptr(), 1, 1, 1, 1, 0, 0, 0);
PipeBarrier<PIPE_V>();
vmul(w2.ptr(), w2.ptr(), scratch.ptr(), 1, 1, 1, 1, 0, 0, 0);
SetMaskNorm();
ResetMask();
PipeBarrier<PIPE_V>();
"""

# After vcmpvs_ge only coverage_bits is live. For very thin projected faces
# a negative residual can be large enough to invert the sign of depth.
# Clamp the third weight, dividing the other two by their sum implicitly.
_NORMALIZE = """PipeBarrier<PIPE_V>();
SetMaskCount();
SetVectorMask(64);
vmins(coverage.ptr(), w2.ptr(), 0.0f, 1, 1, 1, 0, 0, false, false);
PipeBarrier<PIPE_V>();
vmaxs(w2.ptr(), w2.ptr(), 0.0f, 1, 1, 1, 0, 0, false, false);
vsub(coverage.ptr(), ones.ptr(), coverage.ptr(), 1, 1, 1, 1, 0, 0, 0);
SetMaskNorm();
ResetMask();
PipeBarrier<PIPE_V>();
"""


def configure_shared_edges(project):
    """Lower shared edges in a verified build copy and return the resulting header digests."""
    folder = project / "op_kernel"
    inputs = {}
    for name, expected in _BASE.items():
        raw = (folder / name).read_bytes()
        if hashlib.sha256(raw).hexdigest() != expected:
            raise ValueError(f"Unexpected T2 header for shared edges: {name}")
        inputs[name] = raw.decode("utf8")

    # This is a candidate bound only. The final sample still has to pass three edge tests.
    bounds = inputs[_SPANS].replace("const float margin = 1e-10f", "const float margin = 1.1920929e-7f")
    source = inputs[_RASTER]
    start = source.index("                PipeBarrier<PIPE_V>();  // c220: V-V hazard #154\n")
    stop = source.index("                SetMaskCount();  // #156\n", start)
    after = source.index("                const Tensor<float, Position::UB> view_16 = geom[48];", stop)
    raster = (source[:start] + indent(_AB, " " * 16) + source[stop:after]
              + source[start:stop] + indent(_NORMALIZE, " " * 16) + source[after:])
    raster = raster.replace("vdiv(depth.ptr(), ones.ptr(),", "vdiv(depth.ptr(), coverage.ptr(),")
    outputs = {_SPANS: bounds.encode(), _RASTER: raster.encode()}
    for name, data in outputs.items():
        (folder / name).write_bytes(data)
    return {name: hashlib.sha256(data).hexdigest() for name, data in outputs.items()}
