# Portfolio Optimisation in Australian Mining and Metals

This project builds and compares five portfolios of Australian mining stocks and gold. The weights are chosen with data from 2021–2023 and then tested on January 2024 to May 2025, a period the models did not see.

The 11 assets are BHP, Rio Tinto, Fortescue (iron ore), Evolution, Northern Star (gold miners), Pilbara Minerals, Liontown (lithium), IGO (nickel, lithium), Sandfire (copper), Silver Mines (silver) and a physical gold ETF.

| Model | Idea |
|---|---|
| Maximum Sharpe | Most return per unit of risk, based on past average returns (Markowitz) |
| Minimum volatility | Lowest possible volatility (Markowitz) |
| Risk parity | Every asset contributes the same amount of risk |
| Black-Litterman | Starting returns adjusted by an investor's view |
| Minimum CVaR | Smallest average loss on the worst 5% of days |

The formulas are explained in [Portfolio models (PDF)](docs/portfolio_models.pdf).

## Results

Test period, January 2024 to 22 May 2025. The Sharpe ratio uses a risk-free rate of 3%.

| Portfolio | Return per year | Volatility per year | Sharpe ratio | Sharpe ratio 2021–2023 | Maximum drawdown |
|---|---|---|---|---|---|
| Maximum Sharpe | 5.7% | 17.6% | 0.15 | 1.35 | 17.4% |
| Minimum volatility | 27.4% | 13.3% | 1.84 | 0.81 | 7.1% |
| Risk parity | 14.3% | 17.1% | 0.66 | 0.86 | 16.6% |
| Black-Litterman | 1.1% | 24.6% | -0.08 | 0.83 | 27.3% |
| Minimum CVaR | 27.1% | 13.4% | 1.80 | 0.85 | 7.0% |
| Equal weight | -0.2% | 25.3% | -0.13 | 0.85 | 28.3% |
| ASX 200 ETF | 12.0% | 12.9% | 0.70 | 0.47 | 13.2% |

![Sharpe ratios in the training and test periods](results/sharpe.png)

- **The best portfolio on past data did poorly afterwards.** Maximum Sharpe put 27% into the two lithium stocks after their strong 2021–2023. Pilbara then lost 66% and Liontown 61%.
- **The low-risk portfolios did best, partly through luck.** Minimum volatility and minimum CVaR hold 78% gold because it was the calmest asset. The gold ETF then rose 70%, which the models did not predict.
- **Risk parity is the most balanced result.** Its Sharpe ratio changed the least between the two periods, but it did not beat the ASX 200 ETF.
- **Black-Litterman stays close to equal weights.** It starts from equal weights and has only one view, so it shares their weak result.

![Portfolio weights](results/weights.png)

![Efficient frontier](results/efficient_frontier.png)

## Setup

You need [uv](https://docs.astral.sh/uv/getting-started/installation/). This command installs the locked dependencies, downloads the prices, builds the portfolios and writes `results/`:

```bash
uv run python -m portfolio_optimisation
```

Other commands:

```bash
uv run python -m portfolio_optimisation --refresh   # download the prices again
uv run pytest                                       # tests
uv run --group docs python docs/build.py            # rebuild the PDF
```

The data comes from Yahoo Finance and is not included in this repository. Yahoo sometimes corrects past prices, so new downloads can give slightly different numbers.

## Code structure

```
docs/                          PDF and its Typst source
notebooks/eda.ipynb            prices, volumes, returns and correlations
results/                       charts and summary.json
src/portfolio_optimisation/
  data.py                      download, load and split the data
  models.py                    the five models and equal weights
  backtest.py                  return, risk and drawdown calculations
  plots.py                     charts
  __main__.py                  command line
tests/
```

The tests use made-up returns and need no internet connection. They check, for example, that no random portfolio beats the optimised ones and that risk parity really gives equal risk contributions.

## What changed from the first version

This started as a university project in a single notebook. While turning it into a package, I fixed these problems:

- The risk parity optimiser stopped at its starting point and returned equal weights.
- Black-Litterman mixed daily covariances with an annual view, and the view did not compare the two assets.
- Portfolios were tested on the same data that was used to choose them.
- Some daily figures were labelled as annual, and the drawdown was measured in dollars and not as a percentage of the peak.
- Gold was a US dollar futures contract with different trading hours. It is now an ETF that trades on the ASX in Australian dollars.
- The benchmark was a price index without dividends, while the stock prices included them. It is now an ASX 200 ETF with dividends.

## Limitations

- There is one test period of 17 months, and gold did unusually well in it. Another period could give a different ranking.
- The stocks were chosen in 2025, so companies that failed or shrank earlier are missing.
- The 26% view in Black-Litterman comes from the first version, which used data up to 2025. It is not a true forecast from 2023.
- Trading costs and taxes are ignored, and the portfolios are rebalanced every day.
- This is a study project and not investment advice.

## License

[MIT](LICENSE)
