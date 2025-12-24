import ray
from typing import TypedDict, NotRequired
from src.sql_utils import (
    execute_sql,
    normalize_results
)
from nemo_rl.environments.interfaces import EnvironmentInterface, EnvironmentReturn
from nemo_rl.distributed.batched_data_dict import BatchedDataDict
from nemo_rl.distributed.virtual_cluster import PY_EXECUTABLES
from nemo_rl.data.interfaces import LLMMessageLogType
from nemo_rl.environments.utils import chunk_list_to_workers
import torch
import re
import sys

class Text2SQLEnvConfig(TypedDict):
    num_workers: int

class Text2SQLMetadata(TypedDict):
    ground_truth: str
    db_path: str
    extracted_sql: NotRequired[str]

@ray.remote
class SQLWorker:
    def verify(self, pred_responses, metadata_list):
        rewards = []
        extracted_sqls = []
        for response, metadata in zip(pred_responses, metadata_list):
            db_path = metadata['db_path']
            gt_sql = metadata['ground_truth']
            try:
                match = re.search(r'```sql(.*?)```', response, re.DOTALL)
                gen_sql = match.group(1).strip() if match else response.strip()
            except:
                gen_sql = response.strip()
            extracted_sqls.append(gen_sql)

            try:
                success, gen_results = execute_sql(gen_sql, db_path)
                _, gt_results = execute_sql(gt_sql, db_path)
                if not success:
                    rewards.append(0.0)
                elif normalize_results(gen_results) == normalize_results(gt_results):
                    rewards.append(1.0)
                else:
                    rewards.append(0.1)
            except:
                rewards.append(0.0)

        return rewards, extracted_sqls

@ray.remote(max_restarts=-1, max_task_retries=-1)
class Text2SQLEnvironment(EnvironmentInterface[Text2SQLMetadata]):
    def __init__(self, cfg: Text2SQLEnvConfig):
        self.cfg = cfg
        self.num_workers = cfg['num_workers']
        self.workers = [
            SQLWorker.options(runtime_env={'py_executable': PY_EXECUTABLES.SYSTEM}).remote()
            for _ in range(self.num_workers)
        ]
    
    def shutdown(self):
        for worker in self.workers:
            ray.kill(worker)

    def step(
        self, 
        message_log_batch: list[LLMMessageLogType], 
        metadata: list[Text2SQLMetadata],
        return_extracted_sql: bool = True
    ):
        assistant_responses = [
            "".join(m['content'] for m in msg if m['role'] == 'assistant')
            for msg in message_log_batch
        ]

        chunked_responses = chunk_list_to_workers(assistant_responses, self.num_workers)
        chunked_metadata = chunk_list_to_workers(metadata, self.num_workers)

        futures = [
            self.workers[i].verify.remote(responses, meta)
            for i, (responses, meta) in enumerate(zip(chunked_responses, chunked_metadata))
        ]

        worker_results = ray.get(futures)

        rewards, extracted_sqls = [], []
        for r, sqls in worker_results:
            rewards.extend(r)
            extracted_sqls.extend(sqls)

        observations = [
            {'role': 'environment', 'content': 'correct' if reward > 0 else 'incorrect'}
            for reward in rewards
        ]

        rewards_tensor = torch.tensor(rewards)
        done_tensor = torch.ones_like(rewards_tensor)

        for m, sql in zip(metadata, extracted_sqls):
            m['extracted_sql'] = sql
        
        return EnvironmentReturn(
            observations=observations,
            metadata=metadata,
            next_stop_strings=[None] * len(message_log_batch),
            rewards=rewards_tensor,
            terminateds=done_tensor,
            answers=extracted_sqls if return_extracted_sql else None
        )

    def global_post_process_and_metrics(self, batch: BatchedDataDict):
        batch['rewards'] = batch['rewards'] * batch.get('is_end', torch.ones_like(batch['rewards']))
        metrics = {
            'accuracy': batch['rewards'].float().mean().item(),
            'num_queries': batch['rewards'].shape[0]
        }
        return batch, metrics
