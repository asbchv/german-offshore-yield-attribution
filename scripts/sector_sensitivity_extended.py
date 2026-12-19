"""Section 4.4 sector checks including all zero-exposure control sectors."""
import pandas as pd
from wake_checks import wr, final_build, POSTm, PREm, TARGETS
from wake_panel import exposure


def main():
    expected, clean, *_ = final_build()
    rows = []
    for farm in TARGETS:
        shares = exposure(farm)
        orig = wr.SETS[farm]
        strict = list(shares[shares >= .75].index)
        controls = [a for a in orig["unexposed"]
                    if all(shares[(a + offset) % 360] == 0 for offset in (-30, 0, 30))]
        assert set(orig["main"]) == set(shares[shares >= .5].index)
        assert all(shares[a] == 0 for a in orig["unexposed"])
        for label, wake, other in [
            ("main", orig["main"], orig["unexposed"]),
            ("core", orig["core"], orig["unexposed"]),
            ("strict75", strict, orig["unexposed"]),
            ("all_zero_exposure", orig["main"], list(shares[shares == 0].index)),
            ("nonadjacent_controls", orig["main"], controls),
        ]:
            try:
                wr.SETS[farm] = dict(orig, main=wake, unexposed=other)
                cells = wr.cell_arrays(expected, clean, farm, POSTm, PREm)
                loss = wr.integ(cells, wr.FARMS.index(farm))
            finally:
                wr.SETS[farm] = orig
            rows.append(dict(farm=farm, variant=label, wake_deg=" ".join(map(str, wake)),
                             control_deg=" ".join(map(str, other)), loss_pct=loss))
    wr.OUT.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(rows).to_csv(wr.OUT / "sector_sensitivity_extended.csv", index=False, float_format="%.6f")


if __name__ == "__main__":
    main()
