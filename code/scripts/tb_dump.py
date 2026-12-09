import sys, glob
from tensorboard.backend.event_processing.event_accumulator import EventAccumulator
d = sys.argv[1]
ea = EventAccumulator(d, size_guidance={"scalars": 0}); ea.Reload()
keys = ["timing_s/step", "timing_s/gen", "timing_s/old_log_prob", "timing_s/update_actor", "critic/score/mean",
        "response_length/mean", "response_length/clip_ratio", "perf/max_memory_allocated_gb", "perf/throughput",
        "actor/entropy", "perf/total_num_tokens"]
tags = ea.Tags()["scalars"]
for k in keys:
    if k in tags:
        print(f"{k:34s}", " ".join(f"{e.value:.3g}" for e in ea.Scalars(k)))
print("n_tags", len(tags))
