import subprocess
import sys

import blocksmith_dfa
import blocksmith_lm


def _loaded_after(statement: str) -> set[str]:
    code = f"import sys\n{statement}\nprint('\\n'.join(sorted(sys.modules)))"
    out = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, check=True).stdout
    return set(out.split())


def test_task_package_loads_without_torch_or_the_model_package():
    loaded = _loaded_after("import blocksmith_dfa, blocksmith_dfa.dataset, blocksmith_dfa.suite")
    assert "blocksmith_dfa.dataset" in loaded
    assert "torch" not in loaded
    assert not any(name == "blocksmith_lm" or name.startswith("blocksmith_lm.") for name in loaded)


def test_generating_samples_needs_no_torch():
    loaded = _loaded_after(
        "import numpy as np\n"
        "from blocksmith_dfa import TASK_DFAS, default_manifest, generate_dataset\n"
        "m = default_manifest('ends_with_101', num_train_samples=20)\n"
        "generate_dataset(TASK_DFAS['ends_with_101'], m, split='train', rng=np.random.default_rng(0))"
    )
    assert "torch" not in loaded


def test_model_package_does_not_carry_the_task_code():
    assert not hasattr(blocksmith_lm, "DFA")
    assert not hasattr(blocksmith_lm, "generate_sample")


def test_both_packages_report_the_distribution_version():
    assert blocksmith_dfa.__version__ == blocksmith_lm.__version__


def test_public_names_resolve():
    for name in blocksmith_dfa.__all__:
        assert hasattr(blocksmith_dfa, name), name


def test_command_line_builds_a_task(tmp_path):
    cmd = [sys.executable, "-m", "blocksmith_dfa.dataset", "--task", "parity", "--output-root", str(tmp_path)]
    done = subprocess.run(cmd, capture_output=True, text=True, check=False)
    assert done.returncode == 0, done.stderr
    assert (tmp_path / "parity" / "train_metadata.jsonl").exists()
    assert (tmp_path / "parity" / "vocab.pickle").exists()

    bad = subprocess.run(cmd[:-4] + ["--task", "no_such_task", "--output-root", str(tmp_path)],
                         capture_output=True, text=True, check=False)
    assert bad.returncode != 0 and "unknown task" in bad.stderr
