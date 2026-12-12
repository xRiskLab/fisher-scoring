* Reference fits for tests/test_stata_crosscheck.py.
*
* Fits models to the simulated data in stata_crosscheck.csv and writes the
* coefficients and standard errors to stata_crosscheck_reference.csv.
* Generated with Stata/SE 12.0. Run from the repository root.
version 12
set more off
insheet using tests/data/stata_crosscheck.csv, clear comma double
local tight "tolerance(1e-12) ltolerance(1e-13) nrtolerance(1e-12)"

tempname out
file open `out' using tests/data/stata_crosscheck_reference.csv, write replace
file write `out' "model,term,estimate,std_error" _n

capture program drop write_fit
program write_fit
    args handle model
    tempname b V
    matrix `b' = e(b)
    matrix `V' = e(V)
    local i = 0
    foreach term in x1 x2 _cons {
        local ++i
        file write `handle' "`model',`term'," %20.0g (`b'[1,`i']) "," ///
            %20.0g (sqrt(`V'[`i',`i'])) _n
    }
end

* Logistic regression
quietly logit y_binary x1 x2, `tight'
write_fit `out' logit

* Negative Binomial with fixed alpha = 0.5; irls gives expected-information SEs
quietly glm y_count x1 x2, family(nbinomial 0.5) offset(offset) irls ltolerance(1e-13)
write_fit `out' negative_binomial

* Logistic regression contaminated by a fair coin, with eps fixed at 0.1:
* P(y | x) = 0.9 * Bernoulli(y; p) + 0.1 * 0.5. SEs from the observed information.
capture program drop contaminated_lf
program contaminated_lf
    args lnf xb
    quietly replace `lnf' = ///
        ln(0.9 * cond($ML_y1 == 1, invlogit(`xb'), invlogit(-`xb')) + 0.05)
end
ml model lf contaminated_lf (y_contaminated = x1 x2)
quietly ml maximize, `tight'
write_fit `out' contaminated

* Focal objective (1 - pt)^2 * ln(pt), gamma = 2. vce(robust) is the sandwich
* covariance times n / (n - 1).
capture program drop focal_lf
program focal_lf
    args lnf xb
    quietly replace `lnf' = cond($ML_y1 == 1, ///
        invlogit(-`xb')^2 * ln(invlogit(`xb')), invlogit(`xb')^2 * ln(invlogit(-`xb')))
end
ml model lf focal_lf (y_binary = x1 x2), vce(robust)
quietly ml maximize, `tight'
write_fit `out' focal

file close `out'
