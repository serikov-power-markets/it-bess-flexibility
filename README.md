# Batteries, solar and flexible loads in the Italian power system

How much is a battery worth in the Italian market zones once its wear is priced, how much storage do the national scenarios put where, and what is the value of coordinating a site that combines solar, a battery, electric vehicles and a flexible data-centre load? A zonal study on public data: seven Italian market zones, three years of ENTSO-E day-ahead data and the scenario tables of the Italian system operator. A research study, not an investment case or a market-participation plan.

## Questions and data

1. Can a small zonal model of Italy (a calibration year plus the 2030 and 2040 scenarios of Terna and Snam) reproduce day-ahead prices, and where does storage go in it?
2. What does a 1 MW / 4 MWh battery earn in the day-ahead market of the northern, southern and Sicilian zones compared with Germany, with and without a cycle-depth degradation cost?
3. What is coordinated operation of a site with PV, battery, vehicles and a deferrable data-centre load worth against uncoordinated operation, against a deterministic plan and against perfect foresight (EVPI and VSS)?
4. How large a change of the site's grid exchange can it offer in an hour, at what reliability?

Data: ENTSO-E Transparency Platform for the seven zones (North, Centre-North, Centre-South, South, Calabria, Sicily, Sardinia), 2023 to 2025: day-ahead prices, load, generation by type and physical cross-border flows. Terna and Snam, *Documento di Descrizione degli Scenari 2024* (DDS 2024): zonal solar, wind and storage capacities (Tables 14, 15 and 16), the national electricity balance (Table 18) and interzonal transfer limits (Figure 12, values read from the figure; the direction of the two arrows of a link is ambiguous, so the model uses the mean of the two values both ways). PyPSA technology-data v0.16.0 for battery and peaker costs. The 2023 average of TTF (42.1 EUR/MWh) from weekly front-month closes; the carbon price (83 EUR/t in the calibration, 80 in the scenarios) and the gas price of the scenarios (35 EUR/MWh) are assumptions. German prices come from the SMARD data of the `de-power-market-ppa` repository. The processed DDS tables are in `data/processed/`; the ENTSO-E downloads (about 100 MB) are not stored in the repository (`scripts/01_download_entsoe.py`, token needed).

## Methods

- **Zonal system (PyPSA, HiGHS).** Seven nodes, interzonal links with the DDS limits, hourly 2023 shapes (3-hour steps) of load, solar, wind, hydro and imports scaled to the energy of each DDS scenario, existing gas plants with 110% of the highest hourly output seen in 2023, pumped hydro and batteries from the DDS storage table, new peakers and batteries (2, 4 and 8 hours) as investment options, load shedding at 3,000 EUR/MWh (assumed). The fleet efficiency of the gas plants is the single parameter fitted to the 2023 price level.
- **Battery.** Daily mixed-integer programme with perfect foresight of the day-ahead price, round-trip efficiency 88%, a binary that forbids simultaneous charging and discharging, and a convex cycle-depth cost made piecewise linear with 8 layers (the layer method of Xu et al., IEEE Transactions on Power Systems, 2018). The curve, with 5,000 full cycles to end of life and a depth exponent of 1.5, is assumed (see limits); an independent rainflow count of the schedule checks the wear model (tests). Replacement value 189.9 EUR/kWh.
- **Site.** 5 MWp PV, a 2 MW / 4 MWh battery, a grid connection of 6 MW import and 4 MW export, ten groups of vehicles with synthetic sessions, a data-centre IT load of 2 MW of which 30% can be shifted within the day (cooling factor 1.3). One day is a two-stage linear programme: the day-ahead position is chosen before the day is known, the operation follows the realised price and PV, and a deviation from the position costs an imbalance spread of 15 EUR/MWh (assumed). Scenarios are the 30 previous days of the same kind (weekday or weekend); the test is 60 days of 2025, out of sample.
- **Envelope.** The largest change of the grid exchange of a single hour that the site can deliver from the committed plan, separately for each PV scenario; the reliable offer at 90% is the 10% quantile over the 30 scenarios.

## Results

All numbers come from the scripts in `scripts/` and are stored in `results/`.

1. **Calibration.** With a fleet efficiency of 0.48 the model mean price in 2023 is 126.7 EUR/MWh against 126.1 observed, so the level is fitted. The fit of the shape is modest: correlation with the observed 3-hour prices of the northern zone 0.36 (0.46 for daily means), mean absolute error 26.7 EUR/MWh; the north-south price difference is 1.3 against 1.8 EUR/MWh observed (`results/calibration.csv`). The model should be read as a screening tool for zonal structure, not a price forecast.
2. **Zonal prices and storage in 2030 and 2040.** With only the storage of the DDS (50 GWh of utility-scale in 2030, 140 GWh in 2040) the mean price is 82.8 EUR/MWh in 2030 and 60.1 in 2040, and the north is 33 to 37 EUR/MWh dearer than Sicily because the solar and wind capacity sits in the south and the links are limited. Left free to choose, the model builds 11.5 GWh of batteries in 2030 (1.4 GW, all 8-hour, in Calabria, Sicily and the south) and 49 GWh in 2040 (6.1 GW, mainly the south, Sicily and Sardinia), well below the DDS values, with the assumed costs, a single weather year and perfect foresight (`results/system_scenarios.csv`, `system_storage.csv`). The revenue of the new batteries in that file equals their annualised cost by construction (a property of the optimum) and is not a market revenue.
3. **Battery revenue.** Day-ahead net revenue with perfect foresight, mean 2023 to 2025 in kEUR per MW and year: without wear cost 59 to 66 in the north, 74 to 83 in the south, 76 to 87 in Sicily and 98 to 133 in Germany; with the cycle-depth cost 21 to 28, 32 to 41, 37 to 44 and 49 to 80. Over the three years the wear cost removes 44% of the revenue in Germany and 52 to 61% in the Italian zones, and the batteries do about 195 to 230 equivalent full cycles per year in Italy and 275 in Germany instead of about 480 to 545 without a wear cost. Halving the cycle life of the assumed curve lowers the 2025 northern revenue from 24 to 11 kEUR/MW/yr, doubling it raises it to 37 (`results/battery_summary.csv`). These are upper bounds: no forecast error, no intraday, ancillary or capacity-market revenue.
4. **Site coordination, 60 days of 2025 (EUR per day, mean and standard error).** Uncoordinated operation 5,861 (256); deterministic plan 5,339 (277); stochastic plan 5,338 (278); stochastic plan with CVaR 5,376 (271); hourly model-predictive control 5,373 (273); perfect foresight 5,179 (279). Coordination is worth 523 EUR/day (50 s.e.) against uncoordinated operation, about 9% of the cost. The expected value of perfect information is 159 EUR/day (11 s.e.), and the value of the stochastic solution is 1.0 EUR/day (3.1 s.e.), which is nothing: with these scenarios the deterministic plan is as good as the stochastic one, and the CVaR weight did not lower the 90th percentile of the daily cost (8,669 against 8,592 for the stochastic plan). The model-predictive controller does not beat the day-ahead plan in this set-up (+35, s.e. 29 EUR/day) (`results/site_coordination_*.csv`).
5. **Flexibility envelope.** Measured from the committed plan of a typical weekday of each season, one hour at a time (the other hours adjust freely, so the offers are not additive). Reducing the import, the offer reliable at 90% averages 2.9 MW in winter, 2.6 in spring, 2.8 in summer and 2.7 in autumn over the 24 hours, against 2.9, 2.3, 2.6 and 2.5 MW for an offer that must hold in all 30 scenarios; the gap comes from the PV hours (in July, hour 15: 4.3 MW at 90% against 3.4 MW at 100%) and the offer is zero in the summer hours 8 and 20. Raising the import is limited by the connection, the battery, the vehicles and the data-centre load, not by PV: 3.3 MW in winter, 4.2 in spring, 4.7 in summer and 4.1 in autumn, equal at 90% and 100%. Scaling the PV deviation from its mean by 0.5, 1 and 2 in summer lowers the reduce-import offer reliable at 90% from 2.90 to 2.82 and 2.66 MW and the all-scenario offer from 2.80 to 2.60 and 2.16 MW (`results/flex_envelope*.csv`).

![results](figures/results.png)

## Limits

- Perfect-foresight battery revenue is an upper bound for the day-ahead market; intraday, the balancing market (MSD) and the capacity-market storage auctions (MACSE) are not modelled and no Italian intraday or MSD data were used.
- The cycle-life curve is assumed. An open cycle-life dataset (Naumann et al.) is behind a bot challenge and was not downloaded; the sensitivity of the result to the curve is shown with the cycle life halved and doubled.
- The site (PV, vehicles, data-centre profile, grid limits, imbalance spread) is synthetic and not measured; prices and PV shape come from the northern zone. Weather years are 2023 shapes for 2030 and 2040.
- The zonal model has one weather year, 3-hour steps, aggregated hydro (profile of 2023), exogenous imports (shape of 2023 flows scaled to the DDS balance) and a single fleet efficiency for all gas plants; the calibration reproduces the price level but little of the hourly shape.
- Transfer limits are read from a figure. The DDS tables were typed from the PDF text (Table 16 sums agree with the totals of the document).
- The linopy semantics of absent slots (shifted state of charge) rely on the pinned version `linopy==0.10.1`.
- Tests (`pytest`): wear cost against the analytic value and an independent rainflow count, battery schedules, site balance and limits, two-stage structure, MPC against the full-day optimum, zonal network calibration and storage monotonicity (the zonal tests need the ENTSO-E data and are skipped without it).

## Reproduce

```
pip install -e ".[test]"
python scripts/01_download_entsoe.py     # token in the environment (see the script header)
python scripts/02_battery_markets.py     # about 8,800 mixed-integer programmes
python scripts/03_system_study.py        # calibration and scenarios
python scripts/04_site_coordination.py 60
python scripts/05_flex_envelope.py
python scripts/06_figures.py
pytest
```

Code: MIT licence. Data keep the licences of their sources.
