"""Start the repository foundation service on loopback with explicit model paths."""
import os
import sys

from service_paths import here, models, hy3d_source, outputs

if __name__ == "__main__":
    os.environ.update(REAL2SIM_MODELS=str(models), HUNYUAN3D_ROOT=str(hy3d_source),
                      REAL2SIM_7450_OUTPUTS=str(outputs))
    sys.path.insert(0, str(here.parents[1]))
    import uvicorn
    from server import app

    uvicorn.run(app, host="127.0.0.1", port=int(os.environ.get("FOUNDATION_PORT", "7450")))
