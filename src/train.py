import argparse
import os
from collections import defaultdict
from typing import Any, Optional
import sys
import ray

from omegaconf import OmegaConf
from transformers import PreTrainedTokenizerBase

from nemo_rl.algorithms.grpo import MasterConfig, grpo_train, setup
from nemo_rl.algorithms.utils import get_tokenizer
from nemo_rl.data import DataConfig
from nemo_rl.data.datasets import AllTaskProcessedDataset, load_response_dataset
from nemo_rl.data.interfaces import TaskDataProcessFnCallable, TaskDataSpec
from nemo_rl.distributed.ray_actor_environment_registry import get_actor_python_env
from nemo_rl.distributed.virtual_cluster import init_ray
from nemo_rl.environments.interfaces import EnvironmentInterface
from nemo_rl.environments.utils import register_env
from nemo_rl.models.generation import configure_generation_config
from nemo_rl.utils.config import load_config, parse_hydra_overrides
from nemo_rl.utils.logger import get_next_experiment_dir
from nemo_rl.distributed.ray_actor_environment_registry import PY_EXECUTABLES
from nemo_rl.data.processors import register_processor

from src.text2sql_environment import Text2SQLEnvironment
from src.data_processor import text2sql_data_processor

OmegaConf.register_new_resolver("mul", lambda a, b: a * b)

register_env(
    env_name="text2sql",
    actor_class_fqn="src.text2sql_environment.Text2SQLEnvironment"
)
register_processor("text2sql_data_processor", text2sql_data_processor)


def parse_args() -> tuple[argparse.Namespace, list[str]]:
    parser = argparse.ArgumentParser(description="Run GRPO training with Text2SQL config")
    parser.add_argument("--config", type=str, default=None, help="Path to YAML config file")
    args, overrides = parser.parse_known_args()
    return args, overrides


TokenizerType = PreTrainedTokenizerBase

def setup_data(
    tokenizer: TokenizerType,
    data_config: DataConfig,
    env_configs: dict[str, Any],
    seed: int,
) -> tuple[
    AllTaskProcessedDataset,
    Optional[AllTaskProcessedDataset],
    dict[str, EnvironmentInterface],
    dict[str, EnvironmentInterface],
]:
    print("\n▶ Setting up Text2SQL data...")

    text2sql_task_spec = TaskDataSpec(
        task_name="text2sql",
        prompt_file=data_config.get("prompt_file", None),
        system_prompt_file=data_config.get("system_prompt_file", None),
    )

    data: Any = load_response_dataset(data_config, seed)
    task_name = getattr(data, "task_name", "text2sql")

    task_data_processors: dict[str, tuple[TaskDataSpec, TaskDataProcessFnCallable]] = defaultdict(
        lambda: (text2sql_task_spec, text2sql_data_processor)
    )
    task_data_processors[task_name] = (text2sql_task_spec, text2sql_data_processor)

    text2sql_env = Text2SQLEnvironment.options(
        runtime_env={
            "py_executable": PY_EXECUTABLES.SYSTEM,
            "env_vars": dict(os.environ),
        }
    ).remote(env_configs.get("text2sql", {}))

    dataset = AllTaskProcessedDataset(
        data.formatted_ds["train"],
        tokenizer,
        text2sql_task_spec,
        task_data_processors,
        max_seq_length=data_config["max_input_seq_length"],
    )

    val_dataset: Optional[AllTaskProcessedDataset] = None
    if data.formatted_ds.get("validation"):
        val_dataset = AllTaskProcessedDataset(
            data.formatted_ds["validation"],
            tokenizer,
            text2sql_task_spec,
            task_data_processors,
            max_seq_length=data_config["max_input_seq_length"],
        )

    task_to_env: dict[str, EnvironmentInterface] = defaultdict(lambda: text2sql_env)
    task_to_env[task_name] = text2sql_env

    return dataset, val_dataset, task_to_env, task_to_env


def main() -> None:
    args, overrides = parse_args()
    if not args.config:
        args.config = os.path.join(os.path.dirname(__file__), "configs", "grpo_text2sql.yaml")

    config = load_config(args.config)
    if overrides:
        config = parse_hydra_overrides(config, overrides)
    config: MasterConfig = OmegaConf.to_container(config, resolve=True)

    config["logger"]["log_dir"] = get_next_experiment_dir(config["logger"]["log_dir"])
    init_ray()

    tokenizer = get_tokenizer(config["policy"]["tokenizer"])
    config["policy"]["generation"] = configure_generation_config(config["policy"]["generation"], tokenizer)

    dataset, val_dataset, task_to_env, val_task_to_env = setup_data(
        tokenizer, config["data"], config["env"], config["grpo"]["seed"]
    )

    policy, policy_generation, cluster, dataloader, val_dataloader, loss_fn, logger, checkpointer, grpo_state, master_config = setup(
        config, tokenizer, dataset, val_dataset
    )

    grpo_train(
        policy,
        policy_generation,
        dataloader,
        val_dataloader,
        tokenizer,
        loss_fn,
        task_to_env,
        val_task_to_env,
        logger,
        checkpointer,
        grpo_state,
        master_config,
    )


if __name__ == "__main__":
    main()
