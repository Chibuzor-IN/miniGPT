import torch
import dataset as ds

from torch.utils import benchmark

device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

def get_model_benchmarks(model):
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