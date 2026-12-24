"""The band edge of rows frozen from R misha, for the tests that compare with them."""


def band_d2_edge(df, band):
    """R's band cut reaches one base past the band's d2 diagonal; correct the frozen rows.

    A band ``(d1, d2)`` holds the points with ``d1 <= x - y < d2``, so a cell whose lowest
    y sits exactly on the d2 diagonal (``start2 == start1 - d2``), or whose highest x does
    (``end1 == end2 + d2``), has one base of its box outside the band. pymisha cuts it;
    R misha up to 5.24 returns it.
    """
    if band is None or df is None or len(df) == 0:
        return df
    d2 = band[1]
    df = df.copy()
    on_start2 = df["start2"].to_numpy() == df["start1"].to_numpy() - d2
    on_end1 = df["end1"].to_numpy() == df["end2"].to_numpy() + d2
    df.loc[on_start2, "start2"] += 1
    df.loc[on_end1, "end1"] -= 1
    return df
