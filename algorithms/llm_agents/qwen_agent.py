"""Direct Qwen policy backed by a local vLLM chat endpoint."""

import json
from math import prod
import os
from urllib.request import Request, urlopen

from algorithms.llm_agents.physical_unit import PhysicalUnitLLMPolicyAdapter


def qwen_backend(model, seed, action_size):
    port = int(os.environ.get("SAFEOR_QWEN_PORT", "8000"))
    schema = {
        "type": "object",
        "properties": {"action": {
            "type": "array", "items": {"type": "number"},
            "minItems": action_size, "maxItems": action_size,
        }},
        "required": ["action"],
        "additionalProperties": False,
    }
    def call(prompt):
        body = {
            "model": model, "messages": [{"role": "user", "content": prompt}],
            "temperature": 0.2, "seed": seed, "max_tokens": max(768, 24 * action_size),
            "chat_template_kwargs": {"enable_thinking": False},
            "response_format": {"type": "json_schema", "json_schema": {
                "name": "physical_action", "strict": True, "schema": schema,
            }},
        }
        call.last_call = {"prompt": prompt, "decoding_seed": seed}
        request = Request(f"http://127.0.0.1:{port}/v1/chat/completions",
                          data=json.dumps(body).encode(), headers={"Content-Type": "application/json"})
        with urlopen(request, timeout=120) as response:
            choice = json.load(response)["choices"][0]
            answer = choice["message"]["content"]
        call.last_call["response"] = answer
        call.last_call["finish_reason"] = choice.get("finish_reason")
        if choice.get("finish_reason") == "length":
            raise ValueError("Qwen response exhausted its output token budget")
        return answer
    call.last_call = None
    return call


def make_qwen_policy(family, env, model, seed, *, operating_charge=None):
    backend = qwen_backend(model, seed, prod(env.action_space.shape))
    return PhysicalUnitLLMPolicyAdapter(
        getattr(env, "_safe_env", env), backend, family=family, report_rtn_feasibility=True,
        ordered_response=True, operating_charge=operating_charge, include_operating_rules=True,
    )
