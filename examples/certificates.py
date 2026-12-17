"""Run from the repository root with python -m examples.certificates."""

from dual_draft import build_plan, build_routed_plan


def main():
    q = [1, 1, 1]
    for p, reach in [(q, 0.4), ([8, 1, 1], 1), (q, 1), (q, 0)]:
        plan = build_routed_plan(q, p, reach=reach, terminal=True)
        print(f"{plan.path:10} p={p}, reach={reach}, hit={plan.optimum:.6f}")
        print(
            " " * 10,
            "given B,C -> (A, B, C, virtual)",
            tuple(round(v, 6) for v in plan.conditional(1, 2)),
        )
    for n in (4, 8, 16, 32):
        eps = 1 / (2 * n * n * (n - 1))
        p = [1 / n - (n - 1) * eps] + [1 / n + eps] * (n - 1)
        plan = build_plan([1] * n, p)
        print(f"n={n:2}  witness edges={len(plan.edges):2}  hit={plan.optimum:.6f}")


if __name__ == "__main__":
    main()
