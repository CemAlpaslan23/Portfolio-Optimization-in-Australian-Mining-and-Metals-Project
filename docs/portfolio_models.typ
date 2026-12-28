#import "style.typ": report
#show: report.with("Portfolio Models", "Mathematical formulation of the five models in this project")
#set math.equation(numbering: "(1)")
#show figure: set block(above: 1.4em, below: 1.4em)

= Setting

An investor divides money between $n = 11$ assets listed in Australia: ten mining companies and a gold ETF. The models differ in how they define a good portfolio, but they share two rules: all money is invested, and short selling is not allowed.

$ sum_(i=1)^n w_i = 1, quad w_i >= 0 quad forall i $ <basic>

#table(
  columns: (auto, 1fr),
  table.header([*Symbol*], [*Meaning*]),
  [$w$], [Vector of portfolio weights],
  [$mu$], [Vector of expected returns per year],
  [$Sigma$], [Covariance matrix of returns per year],
  [$r_f$], [Risk-free rate, 3% per year],
  [$r_t$], [Vector of asset returns on day $t = 1, dots, T$],
)

Returns are simple daily returns, $r_(t i) = P_(t i) \/ P_(t-1, i) - 1$, because the return of a portfolio is then exactly the weighted sum $w^top r_t$. Daily means and covariances are multiplied by 252 trading days, so every input is annual. For a portfolio $w$:

$ "return" = w^top mu, quad "volatility" = sqrt(w^top Sigma w), quad "Sharpe ratio" = (w^top mu - r_f) / sqrt(w^top Sigma w) $

= Mean-variance models

*Minimum volatility.* This model ignores expected returns and looks for the calmest portfolio:

$ min_w quad w^top Sigma w quad "subject to" #ref(<basic>) $

*Efficient frontier.* Adding a minimum return $w^top mu >= R$ and solving for many values of $R$ gives the lowest possible risk for each return level.

*Maximum Sharpe ratio.* This is the point on the frontier with the most return above $r_f$ per unit of risk, also called the tangency portfolio. The ratio itself is not convex. Its value does not change when $w$ is multiplied by a constant, so the excess return can be fixed at 1:

$ min_y quad y^top Sigma y quad "subject to" quad (mu - r_f)^top y = 1, quad y >= 0 $

The weights are then $w = y \/ sum_i y_i$. This works when at least one asset has an expected return above $r_f$.

#figure(image("../results/efficient_frontier.png", width: 82%), caption: [Efficient frontier for the training period.])

= Risk parity

Portfolio variance can be split into one part per asset. The share of asset $i$ is

$ "RC"_i = (w_i (Sigma w)_i) / (w^top Sigma w), quad sum_i "RC"_i = 1 $

Risk parity asks for $"RC"_i = 1\/n$ for every asset. Calm assets therefore get more money than volatile ones. The weights come from a convex problem:

$ min_(x > 0) quad 1/2 x^top Sigma x - sum_(i=1)^n ln x_i $

At the minimum, the derivative is zero, so $x_i (Sigma x)_i = 1$ for every asset: all contributions are equal. Scaling with $w = x \/ sum_i x_i$ keeps them equal.

= Black-Litterman

Average past returns are poor forecasts. Black-Litterman starts instead from the returns that would make a reference portfolio $w_"ref"$ optimal, and then adjusts them with the investor's views.

$ Pi = delta Sigma w_"ref" $

Here $delta = 2.5$ is the risk aversion. The usual reference is the market portfolio. This project uses equal weights, because past market values are not part of the data. A view is written as $P mu = Q$ with uncertainty $Omega$. The combined excess returns are

$ mu_"BL" = [(tau Sigma)^(-1) + P^top Omega^(-1) P]^(-1) [(tau Sigma)^(-1) Pi + P^top Omega^(-1) Q] $ <bl>

with $tau = 0.05$. There is one view: Liontown (LTR) returns 26% per year more than gold. So $P$ has $+1$ for LTR, $-1$ for gold and 0 elsewhere, and $Q = 0.26$. The view is treated as exactly as uncertain as the starting estimate, $Omega = P (tau Sigma) P^top$. With a single view, @bl then simplifies to

$ mu_"BL" = Pi + (Sigma P^top) / (P Sigma P^top) dot (Q - P Pi) / 2 $

The final weights maximise the Sharpe ratio with expected returns $r_f + mu_"BL"$.

*What the view does here.* The starting returns already imply that LTR beats gold by 31.4% per year, because LTR is so volatile. A view of 26% is lower than that. It reduces the expected gap to 28.7%, so the weight of LTR goes _down_ from 9.1% to 7.5%. A view only matters relative to what the starting returns already assume.

= Minimum CVaR

Volatility treats gains and losses alike. Conditional Value-at-Risk (CVaR) looks only at the worst days: at confidence $alpha = 0.95$ it is the average loss on the worst 5% of days. With one extra variable $z_t$ per day, minimising it is a linear programme:

$ min_(w, v, z) quad & v + 1 / ((1 - alpha) T) sum_(t=1)^T z_t \
  "subject to" quad & z_t >= -w^top r_t - v, quad z_t >= 0 quad forall t \
  & sum_(i=1)^n w_i = 1, quad w_i >= 0 quad forall i $

At the optimum, $v$ is the Value-at-Risk and $z_t$ is the loss beyond it on day $t$.

= Testing the portfolios

Weights are chosen with data from January 2021 to December 2023 and then kept fixed for January 2024 to 22 May 2025. The test assumes daily rebalancing and no trading costs. Besides return, volatility, Sharpe ratio and CVaR, it reports the maximum drawdown, the largest fall from an earlier peak:

$ "MDD" = max_t (1 - V_t / (max_(s <= t) V_s)) $

where $V_t$ is the portfolio value. The results are in the README.

= References

- H. Markowitz (1952). Portfolio Selection. _The Journal of Finance_, 7(1), 77–91.
- F. Black and R. Litterman (1992). Global Portfolio Optimization. _Financial Analysts Journal_, 48(5), 28–43.
- R. T. Rockafellar and S. Uryasev (2000). Optimization of Conditional Value-at-Risk. _Journal of Risk_, 2(3), 21–41.
- S. Maillard, T. Roncalli and J. Teïletche (2010). The Properties of Equally Weighted Risk Contribution Portfolios. _The Journal of Portfolio Management_, 36(4), 60–70.
