import torch
import dataset as ds

from torch.utils import benchmark
from bigram import MiniGPT

device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

def benchmark_op(fn):
    start_event = torch.cuda.Event(enable_timing=True)
    end_event = torch.cuda.Event(enable_timing=True)

    start_event.record()
    res = fn()
    end_event.record()

    end_event.synchronize()
    elapsed_ms = start_event.elapsed_time(end_event)
    return elapsed_ms, res

def get_decode_benchmarks(model: MiniGPT, prompt_str: str):
    model.set_cache_enabled(True)
    model.reset_cache()
    encoded_prompt = ds.load_data_tensor(prompt_str, ds.char_to_token_map) # (T, 1)
    idx = encoded_prompt.unsqueeze(0).to(device) # (1, T, 1)
    idx_next = model._prefill(idx, temperature=0)
    prompt_len = idx.size(1)

    runs = 20
    for i in range(runs):
        idx = torch.cat([idx, idx_next], dim=1)
        last_token = idx[:, -1]
        current_token_index = prompt_len + i
        fn = lambda: model._decode(last_token, current_token_index, temperature=0)
        time_ms, idx_next = benchmark_op(fn)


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
    
    for prompt in prompts:
        # Full prompt
        results.append(benchmark.Timer(
            stmt='model.prompt(prompt, disable_cache=True)',
            globals={'model': model, 'prompt': prompt},
            label="Full prompt",
            sub_label=prompt,
            description='uncached',
        ).blocked_autorange(min_run_time=1))
        results.append(benchmark.Timer(
            stmt='model.prompt(prompt)',
            globals={'model': model, 'prompt': prompt},
            label="Full prompt",
            sub_label=prompt,
            description='cached',
        ).blocked_autorange(min_run_time=1))

    compare = benchmark.Compare(results)
    return compare