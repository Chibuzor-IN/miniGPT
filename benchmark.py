import statistics
import time

import torch
import dataset as ds

from torch.utils import benchmark
from torch.utils.benchmark.utils.common import TaskSpec
from bigram import MiniGPT

device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

def benchmark_op(fn, include_cpu_time=False):
    if include_cpu_time:
        if device.type == 'cuda':
            torch.cuda.synchronize(device)
        start = time.perf_counter()
        res = fn()
        if device.type == 'cuda':
            torch.cuda.synchronize(device)
        return (time.perf_counter() - start) * 1_000, res

    start_event = torch.cuda.Event(enable_timing=True)
    end_event = torch.cuda.Event(enable_timing=True)

    start_event.record()
    res = fn()
    end_event.record()

    end_event.synchronize()
    elapsed_ms = start_event.elapsed_time(end_event)
    return elapsed_ms, res

def inference_measurement(prompt_label: str, metric: str, elapsed_ms: float):
    return benchmark.Measurement(
        number_per_run=1,
        raw_times=[elapsed_ms / 1_000],
        task_spec=TaskSpec(
            stmt=metric,
            setup='',
            label='Inference stats',
            sub_label=metric,
            description=prompt_label,
        ),
    )

def get_decode_benchmarks(model: MiniGPT, prompt_str: str, prompt_label: str):
    runs = 200
    if len(prompt_str) + runs > ds.context_length:
        raise ValueError('prompt and decode runs exceed the model context length')

    model.eval()
    model.set_cache_enabled(True)
    model.reset_cache()
    encoded_prompt = ds.load_data_tensor(prompt_str, ds.char_to_token_map) # (T, 1)
    idx = encoded_prompt.unsqueeze(0).to(device) # (1, T, 1)
    include_cpu_time = device.type == 'cpu'
    decode_times_ms = []

    try:
        prefill_time_ms, idx_next = benchmark_op(
            lambda: model._prefill(idx, temperature=0),
            include_cpu_time=include_cpu_time,
        )
        prompt_len = idx.size(1)

        for i in range(runs):
            idx = torch.cat([idx, idx_next], dim=1)
            last_token = idx[:, -1:]
            current_token_index = prompt_len + i
            fn = lambda: model._decode(last_token, current_token_index, temperature=0)
            time_ms, idx_next = benchmark_op(fn, include_cpu_time=include_cpu_time)
            decode_times_ms.append(time_ms)
    finally:
        model.reset_cache()

    decode_tensor = torch.tensor(decode_times_ms)
    avg_decode_ms = statistics.mean(decode_times_ms)
    return [
        inference_measurement(prompt_label, 'Prefill', prefill_time_ms),
        inference_measurement(prompt_label, 'Avg decode', avg_decode_ms),
        inference_measurement(prompt_label, 'Decode p90', torch.quantile(decode_tensor, 0.90).item()),
        inference_measurement(prompt_label, 'Decode p95', torch.quantile(decode_tensor, 0.95).item()),
        inference_measurement(prompt_label, 'ITL', avg_decode_ms),
    ]


def get_model_benchmarks(model: MiniGPT):
    # Given a model we want to benchmark
    # cached and uncached prefill and decode
    results = []
    prompts = [
        "Before we proceed any further, hear me speak.",
        "You are all resolved rather to die than to famish?",
        "First, you know Caius Marcius is chief enemy to the people.",
        "Let us kill him, and we'll have corn at our own price.",
        "No more talking on't; let it be done: away, away!",
    ]
    
    for prompt_number, prompt in enumerate(prompts, start=1):
        results.append(benchmark.Timer(
            stmt='model.prompt(prompt, max_new_tokens=10, disable_cache=True)',
            globals={'model': model, 'prompt': prompt},
            label="Full prompt",
            sub_label=prompt,
            description='uncached',
        ).blocked_autorange(min_run_time=1))
        results.append(benchmark.Timer(
            stmt='model.prompt(prompt, max_new_tokens=10)',
            globals={'model': model, 'prompt': prompt},
            label="Full prompt",
            sub_label=prompt,
            description='cached',
        ).blocked_autorange(min_run_time=1))
        results.extend(get_decode_benchmarks(model, prompt, f'Prompt {prompt_number}'))

    compare = benchmark.Compare(results)
    return compare
