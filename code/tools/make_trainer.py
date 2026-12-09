"""Build alloc/trainer.py = alloc/trainer_head.py.in + verl's RayPPOTrainer.fit with two patches.

Usage: python tools/make_trainer.py <path to verl/trainer/ppo/ray_trainer.py>
Every patch must match exactly once, so a verl upgrade that moves the code fails loudly here.
"""
import pathlib
import sys

ROOT = pathlib.Path(__file__).resolve().parents[1]

# 1. rollout: fixed `rollout.n` repeat (and the REMAX branch) -> allocation-aware generation
GEN_START = "                rollout_n = self.config.actor_rollout_ref.rollout.n\n"
GEN_END = "                    batch = batch.union(gen_batch_output)\n"
GEN_NEW = '''\
                # [ALLOC] allocation-aware rollout replaces the fixed rollout.n repeat (REMAX branch removed)
                is_last_step = self.global_steps >= self.total_training_steps
                with marked_timer("step", timing_raw):
                    with marked_timer("gen", timing_raw, color="red"):
                        if curr_step_profile:
                            self.llm_server_manager.start_profile()
                        batch, gen_batch_output = self._alloc_rollout(batch, gen_batch, timing_raw, metrics)
                        self.checkpoint_manager.sleep_replicas()
                        if curr_step_profile:
                            self.llm_server_manager.stop_profile()
                    batch = batch.union(gen_batch_output)
                    # [/ALLOC]
'''

# 2. after GRPO advantages: loss-weight control
ADV_ANCHOR = '''\
                            norm_adv_by_std_in_grpo=norm_adv_by_std_in_grpo,
                            config=self.config.algorithm,
                        )
'''
ADV_NEW = ADV_ANCHOR + '''\
                        # [ALLOC] loss-weight control by positive per-sample advantage scaling
                        self._apply_weight_control(batch, metrics)
                        # [/ALLOC]
'''


def main(src_path):
    src = pathlib.Path(src_path).read_text()
    fit = src[src.index("    def fit(self):\n"):]
    assert fit.count(GEN_START) == 1 and fit.count(GEN_END) == 1, "rollout patch anchor not unique"
    a, b = fit.index(GEN_START), fit.index(GEN_END) + len(GEN_END)
    fit = fit[:a] + GEN_NEW + fit[b:]
    assert fit.count(ADV_ANCHOR) == 1, "advantage patch anchor not unique"
    fit = fit.replace(ADV_ANCHOR, ADV_NEW)
    head = (ROOT / "alloc" / "trainer_head.py.in").read_text()
    (ROOT / "alloc" / "trainer.py").write_text(head + fit)
    print("wrote", ROOT / "alloc" / "trainer.py")


if __name__ == "__main__":
    main(sys.argv[1])
