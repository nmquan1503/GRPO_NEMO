from typing import Any
from nemo_rl.data.interfaces import (
    LLMMessageLogType, 
    TaskDataSpec, 
    TokenizerType,
    DatumSpec
)

def text2sql_data_processor(
    datum_dict: dict[str, Any],
    task_data_spec: TaskDataSpec,
    tokenizer: TokenizerType,
    max_seq_length: int,
    idx: int
) -> DatumSpec:
    prompt = datum_dict['prompt']
    gt_sql = datum_dict['sql']
    db_path = datum_dict['db_path']

    extra_env_info = {
        'groundth_truth': gt_sql,
        'db_path': db_path
    }

    message_log = []
    if task_data_spec.system_prompt:
        sys_prompt = {
            'role': 'system',
            'content': task_data_spec.system_prompt
        }
        sys_msg = tokenizer.apply_chat_template(
            [sys_prompt], 
            tokenize=False, 
            add_generation_prompt=False,
            add_special_tokens=False
        )
        sys_prompt["token_ids"] = tokenizer(
            sys_msg, 
            return_tensors="pt", 
            add_special_tokens=False
        )["input_ids"][0]
        message_log.append(sys_prompt)
    if task_data_spec.prompt:
        prompt_text = task_data_spec.prompt.format(prompt=prompt_text)
    user_message = {"role": "user", "content": prompt_text}
    user_msg_formatted = tokenizer.apply_chat_template(
        [user_message], tokenize=False, add_generation_prompt=True, add_special_tokens=False
    )
    user_message["token_ids"] = tokenizer(user_msg_formatted, return_tensors="pt", add_special_tokens=False)["input_ids"][0]
    user_message["content"] = user_msg_formatted
    message_log.append(user_message)
    length = sum(len(m["token_ids"]) for m in message_log)
    loss_multiplier = 1.0
    if length > max_seq_length:
        for m in message_log:
            m["token_ids"] = m["token_ids"][: min(4, max_seq_length // len(message_log))]
        loss_multiplier = 0.0
    output: DatumSpec = {
        "message_log": message_log,
        "length": length,
        "extra_env_info": extra_env_info,
        "loss_multiplier": loss_multiplier,
        "idx": idx,
    }
    
    if "task_name" in datum_dict:
        output["task_name"] = datum_dict["task_name"]
    
    return output