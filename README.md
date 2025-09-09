# Monte Carlo Options Pricing

This project implements a Monte Carlo approach to price vanilla and exotic options on a single underlying asset.

For most options, particularly exotics like barrier, binary, or Asian-style options, closed-form analytical solutions for price do not exist. By using Monte Carlo methods we have a versatile method to estimate the value of an option with a given payout structure by simulating the stochastic process that models the underlying asset, and computing the discounted expected payoff of the option.

This project implements:

- Geometric Brownian Motion to simulate the underlying asset paths;
- Various derivative classes (`EuropeanCall`, `EuropeanPut`, `CashOrNothingBinaryCall`, etc.)'
- Monte Carlo simulation engine to calculate discounted expected payoff across many paths of the underlying; and
- Visualisation through plots of asset paths and payoff distributions.

## Mathematical framework

We model the underlying asset price at time $t$, $S_t$ with a Geometric Brownian Motion:

$$ dS_t = \mu S_tdt + \sigma S_tdW_t\qquad t\in[t_0,T].$$

It is useful to derive the analytical solution for this simulation, and we call on many useful results to do so. Firstly, let's recall Itô's lemma:

$$ dy(t, X_t)=\frac{\partial y}{\partial t}dt + \frac{\partial y}{\partial X_t}dX_t+\frac{1}{2}\frac{\partial^2y}{\partial X_t^2}dX_t^2.$$

If we consider $f(S_t)=\ln(S_t)$ we can invoke the above lemma.

$$ df(S_t)=\frac{\partial f}{\partial t}dt+\frac{\partial f}{\partial S_t}dS_t+\frac{1}{2}\frac{\partial^2 f}{\partial S_t^2}dS_t^2$$

We can easily deduce the following from the above:

- $\frac{\partial f}{\partial t}=0 $
- $\frac{\partial f}{\partial S_t}=\frac{1}{S_t}$
- $\frac{\partial^2 f}{\partial S_t^2}=\frac{-1}{S_t^2}$
- $dS_t^2=(\mu S_tdt)^2+2\mu S_tdt\sigma S_tdW_t+(\sigma S_tdW_t)^2=0+0+\sigma^2S_t^2dW_t^2=\sigma^2S_t^2dt$

The last point above makes use of a few results from stochastic calc ($dt^2=0$, $dW_t^2=dt$ and $dtdW_t=0$) which I won't discuss here because these are just taken as known. We then substitute and get

$$ df(S_t)=0+\frac{1}{S_t}(\mu S_tdt+\sigma S_tdW_t)+\frac{1}{2}\frac{-1}{S_t^2}\sigma^2S_t^2dt$$

$$
df(S_t) = \mu dt+\sigma dW_t-\frac{1}{2}\sigma^2dt
$$

$$df(S_t)=\left(\mu-\frac{1}{2}\sigma^2\right)dt+\sigma dW_t$$

now integrating:

$$
\int\limits_{t_0}^Tdg(S_t)=\int\limits_{t_0}^T\left(\mu-\frac{1}{2}\sigma^2\right)dt+\int\limits_{t_0}^T\sigma dW_t=g(S_T)-g(S_{t_0})
$$

$$
\ln\left(\frac{S_t}{S_{t_0}}\right)=\left(\mu-\frac{1}{2}\sigma^2\right)(T-T_0)+\sigma(W_T-W_{t_0})
$$

$$
\frac{S_T}{S_{t_0}}=\exp\left(\left(\mu-\frac{1}{2}\sigma^2\right)(T-T_0)+\sigma(W_T-W_{t_0})\right)
$$

$$ \boxed{S_T = S_{t_0}\exp\left(\left(\mu-\frac{1}{2}\sigma^2\right)(T-T_0)+\sigma(W_T-W_{t_0})\right)}$$

For our simulation we want to find the $S_{t+\delta t}$ given $S_t$. This requires evaluating the below:

$$\int\limits_{T}^{T+\delta T}df(S_t)=\int\limits_{T}^{T+\delta T}\left(\mu-\frac{1}{2}\sigma^2\right)dt+\int\limits_{T}^{T+\delta T}\sigma dW_t=f(S_{T+\delta T})-f(S_{T}) $$

which will, in the same way as above, give

$$ S_{T+\delta T} = S_T\exp\left[\left(\mu-\frac{1}{2}\sigma^2\right)\delta T+\sigma\left(W_{T+\delta T}-W_T\right)\right]$$

the increments of the Wiener process $W_t$ are Gaussian and independent, that is $W_{t+u}-W{t}\sim\mathcal{N}(0,u)$. So we get

$$ S_{T+\delta T} = S_T\exp\left[\left(\mu-\frac{1}{2}\sigma^2\right)\delta T+\sigma\mathcal{N}(0,\delta T)\right] $$

which we standardise to get our final recurrence relation:

$$ S_{T+\delta T}=S_T\exp\left(\left(\mu-\frac{1}{2}\sigma^2\right)\delta T+\sigma\sqrt{\delta T}\mathcal{Z}\right)$$

where $\mathcal{Z}\sim\mathcal{N}(0,1)$. This is used for the paths of the underlying.

## File Structure

```
.
|
+-main.py               entry point with hard-coded values
+-src/
|   |
|   +-processes.py      GBM path generator
|   +-options.py        classes for the different derivatives
|   +-simulators.py     Monte Carlo engine
|   +-plotting.py       visualisations
+-requirements.txt
```

## Next Steps
This project is by no means perfect, eventually I want to add a few more bits to it to make it a more comprehensive simulation. 

There is one main issue though. Currently, this Monte Carlo simulation prices European-style options and exotic options whose payoff function only depends on the terminal or pathwise asset value. American options allow early exercise. This cannot be directly priced with the current method because the decision to exercise early is not accounted for. Simply discounting the terminal payoff of an American-style option undervalues it if there is an opportunity to exercise the option early that is advantageous to the holder. One way to handle this seems to be a Least Squares Monte Carlo, first proposed by Longstaff and Schwartz (2001), which approximates the value of continuing to hold an option and thus account for early exercise decisions.