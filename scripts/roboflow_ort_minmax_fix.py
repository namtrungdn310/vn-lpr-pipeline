"""Process-local ORT1.20.1 MinMax buffer fix; original library stays untouched.

Upstream clears a full intermediate-output buffer without reducing it first.
Reduce each full buffer into the existing global MinMax range before clearing.
"""
from pathlib import Path

completed_sample_counts = []

def collect_data(self, data_reader):
    from onnxruntime.quantization.calibrate import TensorsData
    samples = 0
    while True:
        inputs = data_reader.get_next()
        if not inputs:
            break
        self.intermediate_outputs.append(self.infer_session.run(None, inputs))
        samples += 1
        if self.max_intermediate_outputs and len(self.intermediate_outputs) >= self.max_intermediate_outputs:
            self.compute_data()  # Merge this buffer into the accumulated range.
            self.clear_collected_data()
    if not self.intermediate_outputs and self.calibrate_tensors_range is None:
        raise ValueError('No data is collected.')
    result = self.compute_data()
    if not isinstance(result, TensorsData):
        raise TypeError('Expected MinMax TensorsData')
    self.clear_collected_data()
    self.complete_sample_count = samples
    completed_sample_counts.append(samples)


def install():
    import onnxruntime
    from onnxruntime.quantization.calibrate import MinMaxCalibrater
    if onnxruntime.__version__ != '1.20.1':
        raise ValueError('This compatibility fix is audited only for ORT1.20.1')
    MinMaxCalibrater.collect_data = collect_data


def prepare(name):
    from onnxruntime.quantization import calibrate
    from scripts.roboflow_paper import quantization
    from scripts.roboflow_paper.common import sha, folder, read
    install()
    original = quantization.int8
    def with_evidence(*args, **kwargs):
        completed_sample_counts.clear()
        details = original(*args, **kwargs)
        if completed_sample_counts != [len(args[2])]:
            raise ValueError('MinMax did not consume the complete calibration split')
        details['minmax_buffer_compatibility_fix'] = {
            'script_sha256': sha(__file__), 'upstream_calibrate_sha256': sha(calibrate.__file__),
            'method': 'Reduce and merge each complete four-sample buffer before clearing; include remaining samples.',
            'calibration_selection_or_quantization_math_changed': False,
            'actual_samples_reduced': completed_sample_counts[0],
            'addendum_sha256': sha(folder()/'minmax_compatibility_addendum.json')}
        return details
    quantization.int8 = with_evidence
    return quantization.prepare(name)


if __name__ == '__main__':
    import argparse
    parser = argparse.ArgumentParser(); parser.add_argument('name')
    prepare(parser.parse_args().name)
