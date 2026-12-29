"""Paired holdout protocol. Each physical case is attempted once per frozen controller."""

from dataclasses import dataclass


@dataclass(frozen=True)
class Case:
    name: str
    xy: tuple = (0.0, 0.0)
    yaw: float = 0.0
    base: tuple = (0.0, 0.0)
    arm: float = 0.0
    bias: tuple = (0.0, 0.0)
    push: float = 0.0


GENERALIZATION = ("offset", "yaw", "layout", "start", "stance", "outer")
ROBUSTNESS = ("bias", "push", "mass", "combined")


def summarize(rows, modes, names):
    if [(r["mode"], r["name"]) for r in rows] != [(m, n) for m in modes for n in names]:
        raise ValueError("Missing, duplicated or reordered paired trial")
    if any(
        type(r["passed"]) is not bool or (r["passed"] and (not r["goal"] or r["veto"]))
        for r in rows
    ):
        raise ValueError("Inconsistent acceptance")

    def count(items):
        return {
            "passed": sum(i["passed"] for i in items),
            "goal": sum(i["goal"] for i in items),
            "total": len(items),
        }

    groups = {"generalization": GENERALIZATION, "robustness": ROBUSTNESS}
    groups.update({k: (k,) for k in ("nominal", *GENERALIZATION, *ROBUSTNESS)})
    result = {}
    for mode in modes:
        items = [r for r in rows if r["mode"] == mode]
        result[mode] = {"all": count(items)}
        for label, keys in groups.items():
            subset = [r for r in items if r["name"].split("-")[0] in keys]
            if subset:
                result[mode][label] = count(subset)
    return result


def native_cases():
    """One nominal case and 50 preset interventions, in metres, degrees and newtons."""
    cases = [Case("nominal-00")]
    for sign in (-1, 1):

        def add(group, **kw):
            cases.append(Case(f"{group}-{len(cases):02}", **kw))

        for x, y, yaw in [(6, -5, 0), (8, 6, 0), (0, 0, 0.65), (0, 0, 1.5), (4, -3, 2), (8, 6, -2)]:
            add("layout", xy=(x * sign * 0.001, y * 0.001), yaw=yaw * sign)
        for x, y, angle in [(4, 1, 0), (7, -4, 0), (0, 0, 1), (0, 0, 3), (2, -1, 2), (3, 2, -2)]:
            add("start", base=(x * sign * 0.001, y * 0.001), arm=angle * sign)
        for x, y in [(1, 0), (2, -1), (3, -2), (3, 2), (5, -3), (5, 3)]:
            add("bias", bias=(x * sign * 0.001, y * 0.001))
        for strength in (1.0, 1.5, 2.0, 2.5, 3.0, 3.5):
            add("push", push=sign * strength)
        add(
            "combined",
            xy=(sign * 0.003, -0.002),
            base=(0, sign * 0.002),
            push=sign * 2.5,
            arm=sign * 1.5,
        )
    return cases


def validation_cases():
    """Development layouts for periodic checkpoint monitoring, distinct from the 51-case panel."""
    return [
        Case(f"layout-val-{i:02}", xy=(x * 0.001, y * 0.001), yaw=angle)
        for i, (x, y, angle) in enumerate(
            [
                (0.25, 0.0, 0.0),
                (-0.25, 0.0, 0.0),
                (0.0, 0.25, 0.0),
                (0.0, -0.25, 0.0),
                (1.5, -0.5, 0.1),
                (-1.5, 0.5, -0.1),
                (3.5, 1.5, -0.2),
                (-3.5, -1.5, 0.2),
                (5.5, 2.5, -0.4),
                (-5.5, -2.5, 0.4),
                (0.0, 4.5, 0.3),
                (0.0, -4.5, -0.3),
            ]
        )
    ]
