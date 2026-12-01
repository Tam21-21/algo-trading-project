# Algo trading project

Two strategies, shown in one Streamlit app.

- **Part one, Swing**: trend following on 9 US stocks with Kaufman's swings (*Trading Systems and Methods*, ch. 5), with a meta-labeling filter.
- **Part two, Straddle**: a long straddle on Apple, bought when our volatility forecast (log HAR) is above implied volatility.

## Folders

```
streamlit_plot/     the presentation app (app.py is the entry point)
scripts/data/       download, build and check the data
scripts/part_one/   the swing strategy
scripts/part_two/   the straddle strategy, its forecast and its results
```

## Run it

```
uv venv --python 3.13 && uv pip install -r requirements.txt
.venv/bin/python -m streamlit run streamlit_plot/app.py
```

Both pages open from this repository alone, no data needed:

- The Straddle page reads its numbers from `streamlit_plot/part_two_results.sqlite`.
- The Swing page reads its numbers from `streamlit_plot/part_one_results.sqlite`, saved by `scripts/part_one/save_results.py`. The price files are not shared. When `data/processed/stocks/` is present, the page reruns the backtest itself instead.

## Authors and licence

Part one by [Mathmarquez](https://github.com/Mathmarquez), part two by Tamer.

The code is under the MIT licence (see `LICENSE`). The licence covers the code only: the market data behind the results belongs to its vendors, and the strategy ideas come from the books cited above.

This is a school project, not investment advice.
