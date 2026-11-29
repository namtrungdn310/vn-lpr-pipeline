"""Một vòng đo dùng chung cho notebook 10, 11 và đánh giá val."""

import random
import time


def measure_pass(infer, pixels, warm, parameters, seed, before=None):
    for _ in range(parameters["warmup"]):
        infer(warm)
    predictions = [None] * len(pixels)
    times = [None] * len(pixels)
    order = list(range(len(pixels)))
    random.Random(seed).shuffle(order)
    context = before() if before else None
    for index in order:
        start = time.perf_counter_ns()
        output = infer(pixels[index])
        elapsed = (time.perf_counter_ns() - start) / 1e6
        predictions[index] = output["text"]
        times[index] = elapsed
    return predictions, times, context
