"""Resume the frozen study with a disclosed process-local ORT MinMax fix."""
from scripts.roboflow_paper import runner


def run():
    from scripts.roboflow_paper.common import folder, read, sha, validate
    validate()
    evidence = read(folder()/'minmax_compatibility_addendum.json')
    for name, expected in evidence['additional_sources_sha256'].items():
        if sha(name) != expected:
            raise ValueError('MinMax compatibility code changed')
    original = runner.child
    def child(environment, module, *args, **kwargs):
        if module == 'scripts.roboflow_paper.quantization':
            module = 'scripts.roboflow_ort_minmax_fix'
        return original(environment, module, *args, **kwargs)
    runner.child = child
    runner.run()


if __name__ == '__main__':
    run()
