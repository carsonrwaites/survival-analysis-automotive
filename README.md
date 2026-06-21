Survival analysis is a necessary tool in mortgage finance, my professional background. 
My goal here is to apply what I know about estimating mortgage "failures" (defaults) to the automotive industry, and then use those estimates to simulate potential claim costs.

Warranty analysts must be able to understand failure rates of vehicles or parts over time and attribute those failures to the unit's covariates.
This allows the proper estimation of future failures and reserving for warranty claims/payouts.

Broadly, this analysis uncovers what effect the change of transmission had on survival rates and claim costs between F-150 generations, when Ford moved from legacy 4-speed to 6-speed transmissions.

_Note: I used Claude Code to help write and structure the code. This markdown and analysis was written entirely by me._

## Setup
In this project, I will be working with the NHTSA's complaint database, a publicly-available dataset that has incident-level data for vehicle failures.
We will be doing an analysis on Ford F-150s, due to their prevalence in the market, focusing on transmission failures.

In general, my understanding of the flow in survival analysis goes something like this:

1) Get and clean failure data, alongside total vehicle population over time (if available, I make strong assumptions here due to data limitations)
2) Plot K-M curves with proper stratification; becomes true failure data reference
3) Fit a Cox PH model on the data with the covariates included in NHTSA; explains hazard relative to covariates
4) Fit a Weibull model on the data; creates an estimate that allows for simulation
5) Use fitted Weibull distribution to simulate failures/claims and calculate necessary reserves

## Assumptions and Limitations
Because I don't have access to an internal database of warranty claims, my data is very imperfect and requires many assumptions.
I think it's important that they are explicitly laid out:

- I don't know the full size of the F-150 cohort, so this data is heavily censored. I am using total annual sales numbers as a proxy.
  - Because there are so few complaints relative to the cohort size, much of this analysis is events-only, meaning only using observed failures, keeping unobserved vehicles censored. The analysis is much cleaner this way for this project.
- My data when stratified by year is very thin. In order to increase the volume to a meaningful level, I will be grouping by F-150 generation instead of by production year. This is a very imperfect solution, but sufficient for this sample analysis, especially since Ford generally has introduced new transmissions around the generation change.
- The explanatory covariates included in the NHTSA data are very limited, and often null. Because of that, we will mainly just be using generation and geographic region as the covariates.
  - Both of these are defensible choices at this high-level in my opinion, because while they encode many smaller bits of information, the generation of truck and the region it is driven in are orthogonal in nature.
- I believe the best measure of "time" relative to a vehicle's wear is the mileage. However, the NHTSA has very incomplete data for mileage (only about half of records indicate mileage), whereas time since production is complete. Therefore, I'm using time since production as a proxy for mileage for better data coverage.



## Results
### Kaplan-Meier (KM) Curve
![](outputs/figures/km_by_generation_events.png)
Gens 9-11 follow very similar KM curves.
More recent generations have seen longer time to complaint, and I believe this is because, starting with the Gen 12 F-150s, Ford introduced the 6R80 6-speed transmission.
This is a regime shift in the transmission history, moving from 4-speed transmissions, and helps to explain the plateau between months 24 and 96.
Then the 10R80 10-speed transmission was introduced in Gen 13, which saw even fewer complaints.

_Note: The data is incomplete for Gen 13 relative to other generations, because only 120 months have elapsed since the first models have been produced.
Over time, we should expect to see the total complaint volume increase, and the purple line will be scaled upwards, because it is a function of total complaints._

_Second Note: This is not a true survival curve relative to the entire population.
Instead, it measures when complaints occur, like a population censored to only include known complaints.
Because of this, I am not too worried that the curves overlap, and as such are not true proportional hazards._

### Cox Proportional Hazard (PH) Model
I fit the Cox PH model using the `lifelines` package.
The covariates were the generation number (Gens 9 through 14) and the region, all encoded as categorical variables.

The model fits the form $h_i(t)=h_0 (t) \times \exp(\beta ^Tx_i)$, where $h_i (t)$ is vehicle $i$'s hazard and $h_0 (t)$ is the baseline hazard rate, which we won't specify.
Each covariate gets a coefficient in the vector $\beta$.

The results from the fit are below. Unfortunately, none of the region coefficients were significant.
However, several of the generations were:

| Covariate | Coefficient | p-value     |
|-----------|-------------|-------------|
| Gen 11    | **0.271**   | **0.002**   |
| Gen 12    | **-0.680**  | **<0.0005** |
| Gen 13    | **-0.336**  | **0.004**   |
| Gen 14    | 0.385       | 0.169       |
| Gen 8     | -0.234      | 0.333       |
| Gen 9     | -0.103      | 0.263       |
| Northeast | 0.008       | 0.935       |
| South     | -0.046      | 0.526       |
| Unknown   | 0.280       | 0.516       |
| West      | -0.103      | 0.926       |

Intuitively, this lines up with our earlier exploration of the KM curves.
**Gen 11's coefficient is positive, implying increasing hazard, while Gen 12 and 13 have negative coefficients, implying decreasing hazard, consistent with the transmission change that occurred between generations.**
Gens 8, 9, and 14 appear insignificant, likely due to sparse data.

Plotting the model's hazard ratios demonstrates this result:

![](outputs/figures/cox_hazard_ratios_model_a.png)

Mathematically, we can calculate the ratio of hazard from Gen 11 to Gen 12 as 

$$h_{G11} (t) / h_{G12} (t) = \exp({\beta (x_{G11} - x_{G12})})$$

Isolating the generation effect, we get $h_{G11} (t) = 2.59\times h_{G12}(t)$.
So the introduction of the 6R80 transmission reduced Cox transmission-related hazard by 2.59x (per consumer complaint data).

### Weibull Regression
Prior to this project I haven't had much exposure to the Weibull distribution, but I understand now that it is natively used in engineering.
It is a conceptual analogue of the exponential/lognormal distribution which are very common in finance, but the capacity to model wear-and-tear makes sense in engineering.

First, I fit the Weibull (again with the `lifelines` package) with no covariates _on events only_. I expect the $\beta>1$, indicating wear-out, based on the KM curves. The fit estimates reflect this:
- $\beta=1.084 \longrightarrow$ wear-out, $p<0.0005$
- $\eta=52.1$ months $\longrightarrow$ 4.3 years characteristic life, $p=0.016$

The results indicate a good fit on the aggregate. We can compare this fit against the full KM curve. _Both are events-only (failures-only)._

![](outputs/figures/weibull_vs_km.png)

Next I fit the model with generation/region covariates.
_(Technically this is an Accelerated Failure Time (AFT) model with the Weibull random error term. It is also built-in to the `lifelines` package.)_

I won't display the full fit results, but it is worth noting that again, Gens 11, 12, and 13 were significant, with the same coefficient meanings as before.
_Technical note: Because AFT models predict failure time, all coefficients are positive, but Gens 12 and 13 are much higher than Gen 11._ All regions were again insignificant.

Also significant was the fit's $\beta = 1.187$, again indicating wear-out (which is expected behavior).

### Cost Projection
Now that we have a model fit to estimate claim frequency over time, we can use that estimate to project future claims and reserve for them.
The question begins as "What vehicles are under warranty and how many claims might we expect per year moving forward?", followed by "And how expensive will those claims be?"

From the Weibull itself we have an analogue to the Loss Development Factor in IBNR actuarial estimation.
Based on the CDF of the distribution, what's the cumulative increase between right now and the end of the warranty period?
This gives a multiplicative factor that we can use to project total claims in the warranty period given what we've observed so far.

Mathematically, for cohort $c$,
$$LDF(c)=\frac{F(t_{end})-F(t_{current})}{F(t_{current})} $$
where $F(t)$ is the CDF of our Weibull up to time $t$. Then if we've seen $n$ claims until now, the total future claims is $n\times LDF(c)$.
This expresses our expected future claims as a percentage of the claims we've already seen, a claim-based version of the loss triangle in IBNR.
_Note: This is not exactly the same as the actuarial loss development factor. I have adapted it here to fit the above mathematical construction._

For example, we've seen 3 complaints so far for model year 2023 vehicles; with an LDF of $0.96$, we expect to see about 3 more complaints within the warranty period.

Calculating this for each model year is straightforward and deterministic based on the Weibull's parameters.
A strong assumption I will make is that claim cost will come from the lognormal distribution, s.t. $\ln Cost \sim \mathcal{N}(\$2500, 0.15)$.
This isn't really calibrated on any actual repair data, but is rather a placeholder for a better cost estimate.
The lognormal distribution is generally good for right-skewed quantities like repair costs.

Our expected future claim (IBNR) count for the extended 10-year warranty portfolio is $16.36$ based on our Weibull, and at an average of \$2,500 apiece, that puts our expected reserve at \$40,900.
However, all of these parameters, including the Weibull parameter estimates, carry uncertainty.


The power of Monte Carlo simulation is to simultaneously simulate our three sources of uncertainty--the two Weibull parameters (via their standard errors) and the cost amount (via its lognormal distribution)--and come up with a more robust distribution of possible payouts.
Reserving for the average would, on the average (no pun intended), be fine, but we know that both claim count and cost are right-skewed; being caught flat-footed on the wrong side of the distribution could be disastrous financially.
We might rather have a high degree of confidence to say that in 95% of simulations our reserves would cover claims.

The simulation results are below, and demonstrate the right-skew of the potential reserve amounts.


![](outputs/figures/mc_reserve_distribution.png)

Choosing the confidence level is a professional judgment or regulatory requirement in many industries, but will result in something like $65-70K for the extended reserve.

Finally, a quick sensitivity analysis on the claim cost mean parameter reveals the importance of its proper estimation.
A \$1,000 difference in mean claim cost changes the 50-th percentile reserve by $\approx$\$15,000 for the extended warranty.

![](outputs/figures/mc_cost_sensitivity.png)

### (A Brief) Root Cause Analysis
In general, many things changed between F-150 generations.
However, because we are conditioning our complaint data on transmission failures, we have more freedom to understand how changes to the transmission between generations impact survival and cost.

Moving from the 4-speed to the 6-speed transmission provided several benefits for the F-150's longevity.
A few of the major changes include:
- Closer gear ratios between speeds
- Removing transmission bands, less mechanical complexity
- Increased torque for towing and hauling

With greater data, like an actual warranty database, this analysis could be re-done with true survival curves and better covariates to create an even better picture as to the mechanical changes between generations and how that impacts survival.




