# EPA Fuel Cost Prediction

Predicting annual fuel cost and analyzing the impact of vehicle characteristics on fuel efficiency using the 2025 EPA Fuel Economy dataset.

Author: Samay Suratwala

## Project Overview

This project analyzes the 2025 EPA Fuel Economy Guide dataset to understand what vehicle characteristics are associated with annual fuel cost and whether transmission type is associated with combined fuel efficiency.

The dataset contains 868 vehicle configurations across 23 manufacturers and 20 vehicle classes. Each observation represents a specific vehicle configuration, including engine displacement, cylinder count, transmission type, drivetrain, vehicle class, fuel efficiency ratings, and EPA-estimated annual fuel cost.

The project includes exploratory data analysis, statistical testing, multiple linear regression, and a multi-model predictive benchmark comparing linear and tree-based machine learning models.

## Research Questions

1. Can a parsimonious set of measurable vehicle characteristics reliably predict a vehicle's annual fuel cost?

2. Is there a statistically significant association between transmission type and combined fuel efficiency?

## Dataset

The dataset used in this project is:

`2025 Fuel Economy Dataset(FEguide).csv`

Source: 2025 EPA Fuel Economy Guide.

Key variables include:

- `annual_fuel_cost`: EPA-estimated annual fuel cost, used as the target variable.
- `comb_fe`: combined fuel efficiency in miles per gallon.
- `city_fe`: city fuel efficiency.
- `hwy_fe`: highway fuel efficiency.
- `engine_displacement`: engine size in liters.
- `num_of_cylinders`: number of cylinders.
- `trans_description`: transmission type.
- `drive_desc`: drivetrain type.
- `carline_class_desc`: EPA vehicle class.
- `air_aspiration`: engine aspiration type, such as naturally aspirated, turbocharged, or supercharged.
- `stop_start_system_status`: whether the vehicle has a stop/start system.

The EPA annual fuel cost estimates are based on the assumption that the vehicle is driven 15,000 miles per year, with 55% city driving and 45% highway driving. Fuel price assumptions used by the EPA include approximately $3.99 per gallon for regular unleaded gasoline, $4.98 per gallon for mid-grade unleaded gasoline, and $5.61 per gallon for premium unleaded gasoline.

## Data Cleaning

The data was cleaned before analysis and modeling.

Major cleaning steps include:

- Column names were cleaned into machine-friendly lowercase names.
- Leading and trailing whitespace was removed from character variables.
- Blank values and common missing-value placeholders were converted to proper missing values.
- Character variables were converted to factors.
- Release dates were parsed into date format.
- `max_biodiesel_percent` was removed because it was missing for more than 97% of observations and had only one non-missing value.
- `max_ethanol_percent` and `release_date` were not used in the final modeling because they were not central to the research questions.
- `model_year` was not used as a predictor because every observation is from the 2025 model year.
- `x4dr_pass_vol` is sparse and only applies to certain 4-door vehicles, so it was explored selectively rather than used as a core predictor.

## Exploratory Data Analysis Highlights

The exploratory analysis revealed several important patterns.

### Fuel efficiency is strongly related to annual fuel cost

Combined fuel efficiency has a strong negative relationship with annual fuel cost. Vehicles with higher combined MPG tend to have substantially lower annual fuel costs.

### Engine size and cylinder count increase fuel cost

Engine displacement and cylinder count are positively correlated with annual fuel cost. Larger engines and higher cylinder counts are generally associated with higher fuel spending.

### Transmission type matters

Different transmission types show clear differences in combined fuel efficiency. Continuously variable transmissions and automated manual transmissions tend to show higher efficiency, while conventional automatics and manuals show wider variation.

### Stop/start systems often help city fuel economy

Stop/start systems are associated with higher city fuel economy in many vehicle classes, especially larger passenger cars. However, the benefit is not uniform across all vehicle classes.

### Turbocharging affects cost

Turbocharged vehicles often show higher annual fuel cost than naturally aspirated vehicles at similar engine displacement levels.

## Modeling Approach

The project uses both inferential and predictive modeling.

### Inferential analysis

A one-way ANOVA was used to test whether transmission type is significantly associated with combined fuel efficiency.

A multiple linear regression model was fit using:

`annual_fuel_cost ~ comb_fe + num_of_cylinders + drive_desc + carline_class_desc`

Vehicle class was simplified into interpretable groups:

- Passenger Car
- Performance/Small
- Pickup Truck
- SUV/Crossover
- Van/Minivan
- Other

### Predictive benchmark

Seven models were compared:

1. Ordinary Least Squares Regression
2. Elastic Net Regression
3. Quantile Regression
4. Bayesian Regression
5. Decision Tree
6. Random Forest
7. XGBoost

The modeling process used:

- A 70/30 training/test split.
- Stratification by annual fuel cost.
- 10-fold cross-validation on the training set.
- Evaluation using RMSE, MAE, R-squared, and MAPE.

## Key Results

### ANOVA

Transmission type is significantly associated with combined fuel efficiency.

Approximate ANOVA result:

- F-statistic: 111.48
- p-value: less than 0.0001

This provides strong evidence that transmission type is related to combined fuel economy.

### Multiple linear regression

The multiple linear regression model explained about 87.7% of the variation in annual fuel cost.

Approximate model performance:

- R-squared: 0.877
- Adjusted R-squared: 0.876
- Residual standard error: about $276

Important regression findings:

- Each additional MPG of combined fuel efficiency is associated with about $73 lower annual fuel cost.
- Each additional cylinder is associated with about $160 higher annual fuel cost.
- All-wheel drive adds about $125 compared with front-wheel drive.
- Four-wheel drive adds about $149 compared with front-wheel drive.
- Performance/Small vehicles have a cost premium of about $353 relative to the reference group.
- Pickup trucks and vans/minivans show lower costs relative to the reference group after controlling for efficiency, cylinders, and drivetrain.

### Predictive model benchmark

Tree-based models outperformed linear models.

Approximate test-set results:

| Model | RMSE | R-squared | MAPE |
|---|---:|---:|---:|
| XGBoost | 183.48 | 0.9425 | 5.16% |
| Random Forest | 184.86 | 0.9417 | 4.76% |
| Decision Tree | 193.07 | 0.9366 | 5.59% |
| Elastic Net | 266.42 | 0.8794 | 8.75% |
| OLS | 266.59 | 0.8797 | 8.81% |
| Quantile Regression | 278.91 | 0.8732 | 9.10% |
| Bayesian Regression | 1964.71 | 0.7866 | 74.09% |

XGBoost produced the best overall predictive performance, while Random Forest was very close and had the lowest MAPE.

### Variable importance

Random Forest variable importance confirmed that combined fuel efficiency is the most important predictor of annual fuel cost, followed by drivetrain type, cylinder count, and vehicle class.

## Repository Contents

- `2025 Fuel Economy Dataset(FEguide).csv`: Main dataset used for analysis.
- `EPA Fuel Economy EDA - Samay Suratwala.Rmd`: R Markdown file containing the exploratory data analysis.
- `EPA-Fuel-Economy-EDA---Samay-Suratwala.html`: Rendered HTML output of the exploratory data analysis.
- `Annual_Fuel_Cost_Prediction_Final_Paper_SamaySuratwala.Rmd`: R Markdown file containing the final analysis and modeling paper.
- `Annual_Fuel_Cost_Prediction_Final_Paper_SamaySuratwala.html`: Rendered HTML output of the final paper.
- `Fuel_Cost_Prediction_Presentation - Samay Suratwala.pdf`: Presentation summarizing the project.
- `README.md`: Project description and documentation.

## How to Reproduce the Analysis

To reproduce the analysis:

1. Install R and RStudio.
2. Clone or download this repository.
3. Make sure the dataset file `2025 Fuel Economy Dataset(FEguide).csv` is in the same folder as the R Markdown files.
4. Open `EPA Fuel Economy EDA - Samay Suratwala.Rmd` or `Annual_Fuel_Cost_Prediction_Final_Paper_SamaySuratwala.Rmd` in RStudio.
5. Knit the document to reproduce the HTML output.

Required R packages include:

tidyverse, janitor, funModeling, skimr, readxl, readr, lubridate, DataExplorer, dlookr, knitr, gt, ggridges, PerformanceAnalytics, tidymodels, vip, rpart.plot, ranger, xgboost, rstanarm, quantreg, kableExtra, randomForest, broom, and cowplot.

If needed, install packages in R using:

install.packages("tidyverse")
install.packages("janitor")
install.packages("funModeling")
install.packages("skimr")
install.packages("readxl")
install.packages("readr")
install.packages("lubridate")
install.packages("DataExplorer")
install.packages("dlookr")
install.packages("knitr")
install.packages("gt")
install.packages("ggridges")
install.packages("PerformanceAnalytics")
install.packages("tidymodels")
install.packages("vip")
install.packages("rpart.plot")
install.packages("ranger")
install.packages("xgboost")
install.packages("rstanarm")
install.packages("quantreg")
install.packages("kableExtra")
install.packages("randomForest")
install.packages("broom")
install.packages("cowplot")

## Limitations

This analysis has several limitations.

- The dataset does not include vehicle weight, which is an important determinant of fuel consumption.
- Aerodynamic drag, tire rolling resistance, and detailed transmission gear ratios are not available.
- The analysis is limited to the 2025 model year.
- EPA laboratory test values may not perfectly reflect real-world driving behavior.
- Engine displacement and cylinder count are highly correlated, so careful feature selection was needed.
- The Bayesian regression model used relatively tight priors for this data scale, which affected its performance.

## Future Work

Possible extensions include:

- Adding interaction terms such as combined fuel efficiency by cylinder count or combined fuel efficiency by drivetrain.
- Testing stacking or blending methods that combine linear model interpretability with tree-based predictive strength.
- Incorporating multiple years of EPA fuel economy data to study trends over time.
- Expanding the analysis to include electrified vehicles.
- Incorporating real-world fuel prices, driving patterns, and regional cost differences.

## Conclusion

Combined fuel efficiency is the strongest predictor of annual fuel cost. Cylinder count, drivetrain type, and vehicle class add meaningful explanatory power even after controlling for fuel efficiency.

Transmission type is significantly associated with combined fuel efficiency, with CVTs and automated manual transmissions generally showing stronger efficiency performance.

Tree-based models, especially XGBoost and Random Forest, outperform linear models, indicating that nonlinear relationships and interactions improve prediction of annual fuel cost.

For consumers, the most practical takeaway is that combined MPG is the single most useful specification for estimating annual fuel cost. For manufacturers and policymakers, the results highlight the value of powertrain efficiency, transmission technology, and right-sized engine design.

## License

This project is licensed under the MIT License. See [LICENSE](LICENSE) for details.

The EPA Fuel Economy dataset is included for analysis and reproducibility and may be subject to its own data terms.