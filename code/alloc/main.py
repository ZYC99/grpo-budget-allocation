"""Entry point: verl's main_ppo with the legacy (v0) TaskRunner building AllocRayPPOTrainer.

Run as `python -m alloc.main <hydra overrides>` with this directory's parent on PYTHONPATH, so that
Ray workers can import `alloc` as well.
"""
import os

import hydra
import ray

from verl.trainer import main_ppo as _verl_main
from verl.trainer.main_ppo_v0 import TaskRunner

CONFIG_DIR = os.path.join(os.path.dirname(_verl_main.__file__), "config")


@ray.remote
class AllocTaskRunner(TaskRunner.__ray_actor_class__):
    def run(self, config):
        # TaskRunner.run looks RayPPOTrainer up in its globals at call time. Ray ships the class by value,
        # so those globals are the function's own copy, not the module's: patch them where run reads them.
        from alloc.trainer import AllocRayPPOTrainer

        base_run = super().run
        base_run.__func__.__globals__["RayPPOTrainer"] = AllocRayPPOTrainer
        return base_run(config)


@hydra.main(config_path=CONFIG_DIR, config_name="ppo_trainer", version_base=None)
def main(config):
    assert not config.trainer.use_v1, "alloc runs on the legacy trainer: pass trainer.use_v1=False"
    _verl_main.auto_set_device(config)
    _verl_main.validate_config(
        config=config,
        use_reference_policy=_verl_main.need_reference_policy(config),
        use_critic=_verl_main.need_critic(config),
    )
    _verl_main.run_ppo(config, task_runner_class=AllocTaskRunner)


if __name__ == "__main__":
    main()
