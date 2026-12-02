"""Start the shared-light search from an ordinary native refinement.

Both stages use only the event's observed hits. The final shared likelihood still decides the result. This tests whether
a cheap, better starting state can replace repeated expensive complete-model gradient refreshes.
"""

from contextlib import contextmanager
import time
from unittest.mock import patch

import numpy as np

@contextmanager
def installed(*, updates=3):
    import licketyfit.fitter as controller
    from licketyfit.inference import final_fit

    shared_refine = controller.refine_final

    def refine(fitter, response, initializer, seed):
        if (fitter.profile.name not in ("WCTE", "IWCD") or fitter.optics.material.particle != "muon"):
            return shared_refine(fitter, response, initializer, seed)
        start = time.process_time()
        native, chart = final_fit.refine(fitter, response, initializer, seed)
        state = np.asarray(native["state"]).copy()
        cpu = time.process_time() - start
        with patch.object(final_fit, "initial_state", lambda *args: (chart, state.copy())):
            result, result_chart = shared_refine(fitter, response, initializer, seed)
        result["native_warm_start"] = dict(
            updates=updates, CPU_s=cpu, state=state.tolist(), native_posterior_nll=native["posterior_nll"],
            nll_scope="Ordinary native likelihood; not comparable with the shared-light score", truth_used=False
        )
        return result, result_chart

    with patch.object(controller, "refine_final", refine):
        yield
