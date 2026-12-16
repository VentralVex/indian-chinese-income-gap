# Overview

I'm studying the income gap between Indian Americans and Chinese Americans using the 2024 ACS IPUMS data. 

Please save figures to the Figures folder and keep the cleaned version of the data in the Data folder. Include figures notes for each figure. Tables should be saved as figures in an image format. Write the code in Python.

Drop observations that don't have all of the relevant variables and let me know what percent of the Chinese/Indian observations are dropped.

# Analysis
Produce a summary stats table with columns for Indian-Americans and Chinese-Americans, respectively. Display standard errors, clustered by PUMA, in parenthesis. Use survey weights to generate the summary statistics. Include number of observations at the bottom of each column. 

Include the following summary stats:
- Proportion of population (survey-weighted fraction of the census)
- Household income
- Individual income
- Sex
- Employment rate
- Labor force participation rate
- Years of schooling; convert the EDUC codes into estimated years of schooling. For example, grade 9 is 10 years of schooling. Treat 5+ years of college as 18 years of schooling (an underestimate).

Create categories for highest level of education based on EDUC:
- No high school
- High school
- Some college
- College
- Grad school

Produce two separate pie charts (slices are ordered monotonically in size and have text and percentage labels). These should show the proportion of Indian and Chinese, respectively, in different industry sectors. Industries are coded under the IND variable according to the 2022-2027 industry codes. Make sure you use the broadest possible categories, as accessible on this webpage: https://usa.ipums.org/usa/volii/ind2022.shtml. Examples include Retail Trade.

Produce dual kdensity plots of log household income for Chinese and Indian Americans. Repeat with log individual income. 

Produce a histogram of the difference in mean household income between Chinese and Indian Americans across PUMA that have at least one of each. Repeat with individual income. Then repeat with median household income and median individual income.

Produce a rotated triple bar graph of median individual income. The different bars are the all industry median, Indian industry median, and Chinese industry median. The categories are different industries. For example, for industry X, we have triple bars that show the median individual income for all Americans in the industry, Indians, and Chinese. Sort them in descending order of all industry median. 

Run a few regression specifications and compile the results into a table with multiple columns for each specification. Rows should detail the specification. For example, there could be a row for PUMA fixed effects that's "Yes" for some specs. There could also be one for dependent variable that could be either individual or household income. Here are the specifications, all clustered at the PUMA:
1. Household income on sex, and education dummies
2. Previous regression but with individual income as dependent variable
3. First regression but with industry fixed effects added
4. First regression but with industry fixed effects added and individual income as dependent variable
5. Third regression but with PUMA fixed effects added
6. Fourth regression but with PUMA fixed effects added

Treat no high school as the omitted education dummy.

Decompose the income difference between Indian and Chinese Americans. There should be two columns , one using household income as the dependent variable and the other using individual income. The rows should be different combinations of independent variables (e.g., sex + education). The cells are the percent explained by that combination of independent variables for the corresponding outcome. For example, maybe 70% is explained by education. Please list the following combinations as rows:
- Education
- Sex
- Industry
- PUMA
- Each possible combination of two where there are no missing observations in each cell
- Each possible combination of three where there are no missing observations in each cell