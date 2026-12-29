"""Original timing protocol with progress reported strictly after the stop clock."""
import random
import time


def measure_progress(infer,pixels,warm,parameters,seed,before=None,progress=None):
    for _ in range(parameters['warmup']):infer(warm)
    predictions=[None]*len(pixels);times=[None]*len(pixels);order=list(range(len(pixels)))
    random.Random(seed).shuffle(order);context=before() if before else None
    for step,index in enumerate(order,1):
        begin=time.perf_counter_ns();output=infer(pixels[index]);elapsed=(time.perf_counter_ns()-begin)/1e6
        predictions[index]=output['text'];times[index]=elapsed
        if progress is not None and (step%16==0 or step==len(pixels)):progress(step,len(pixels))
    return predictions,times,context
