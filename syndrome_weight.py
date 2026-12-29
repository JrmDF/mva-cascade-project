import ldpc
import numpy as np

from simulate.bb import BB_CODES
from simulate.circuits import memory

# At a fixed noise level, how often does BP-OSD fail on light and on heavy syndromes?
P, SHOTS = 0.0055, 20_000
code = BB_CODES["bb72"]
circuit = memory(code, code.d, "depolarizing", P)
decoder = ldpc.BpOsdDecoder(circuit.circuit, max_iterations=100, min_sum_normalization=0.875,
                            osd_method="OSD_CS", osd_order=10)
events, flips = circuit.sampler(5)(SHOTS)
failed = (np.asarray(decoder.batch_decode(events.astype(np.uint8))).astype(bool) != flips).any(axis=1)

weight = events.sum(axis=1)                            # number of detection events of each shot
print(f"p = {P}: {weight.mean():.1f} events on average, failure rate {failed.mean():.3f}")
for quarter in np.array_split(np.argsort(weight, kind="stable"), 4):
    print(f"weight {weight[quarter].min():3d} to {weight[quarter].max():3d}: failure rate {failed[quarter].mean():.3f}")
