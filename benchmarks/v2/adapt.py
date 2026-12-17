"""The same compiled source served the paired sweep and the control of the routing experiment."""


def adaptive_kernel(code, modes):
    assert len(modes) == 8
    modes.extend(["no_swap", "no_swap_tree", "tail", "gate"])
    return "frozen_control.cu"
