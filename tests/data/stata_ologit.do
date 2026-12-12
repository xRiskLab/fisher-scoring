* Reference fits for tests/test_stata_ologit.py.
*
* ologit reports standard errors from the observed information, or from the outer
* product of the scores with vce(opg), which is the empirical information.
* The expected information is not an ologit option, so it is accumulated from its
* definition: the sum over categories of (dp/dtheta)(dp/dtheta)' / p.
* The parallel-slopes tests use suest on one logit per cutoff.
* Generated with Stata/SE 12.0. Run from the repository root.
version 12
set more off
insheet using tests/data/stata_ologit.csv, clear comma double

tempname out
file open `out' using tests/data/stata_ologit_reference.csv, write replace
file write `out' "model,term,estimate,se_expected,se_opg,log_likelihood,null_log_likelihood" _n
tempname tests
file open `tests' using tests/data/stata_ologit_parallel.csv, write replace
file write `tests' "model,term,chi2,df,p_value" _n

local features x1 x2 z
foreach model in parallel varying {
    quietly levelsof y_`model'
    local categories : word count `r(levels)'
    local cuts = `categories' - 1
    local opt tolerance(1e-12) ltolerance(1e-14) nrtolerance(1e-13)
    quietly ologit y_`model' `features', vce(opg) `opt'
    tempname G
    matrix `G' = e(V)
    quietly ologit y_`model' `features', `opt'
    assert e(converged) == 1
    tempname b info part V O
    matrix `b' = e(b)
    matrix `O' = e(V)
    tempvar xb
    quietly predict double `xb', xb

    * d p_k / d (xb) and d p_k / d cut_j, written as regressors scaled by 1 / sqrt(p)
    local first 1
    forvalues k = 1/`categories' {
        tempvar up low p
        quietly gen double `up' = 0
        quietly gen double `low' = 0
        quietly gen double `p' = 1
        if `k' <= `cuts' {
            quietly replace `p' = invlogit(_b[/cut`k'] - `xb')
            quietly replace `up' = `p' * (1 - `p')
        }
        if `k' > 1 {
            local j = `k' - 1
            tempvar q
            quietly gen double `q' = invlogit(_b[/cut`j'] - `xb')
            quietly replace `low' = `q' * (1 - `q')
            quietly replace `p' = `p' - `q'
        }
        local columns
        foreach x of local features {
            tempvar d
            quietly gen double `d' = -(`up' - `low') * `x' / sqrt(`p')
            local columns `columns' `d'
        }
        forvalues c = 1/`cuts' {
            tempvar d
            quietly gen double `d' = ((`c' == `k') * `up' - (`c' == `k' - 1) * `low') / sqrt(`p')
            local columns `columns' `d'
        }
        quietly matrix accum `part' = `columns', noconstant
        matrix rownames `part' = `: colnames `b''
        matrix colnames `part' = `: colnames `b''
        if `first' matrix `info' = `part'
        else matrix `info' = `info' + `part'
        local first 0
    }
    matrix `V' = syminv(`info')
    local i 0
    local names `features'
    forvalues c = 1/`cuts' {
        local names `names' cut`c'
    }
    foreach term of local names {
        local ++i
        file write `out' "`model',`term'," %20.0g (`b'[1,`i']) "," ///
            %20.0g (sqrt(`V'[`i',`i'])) "," %20.0g (sqrt(`G'[`i',`i'])) "," ///
            %20.0g (e(ll)) "," %20.0g (e(ll_0)) _n
        display "`model' `term': oim se / expected se = " %8.6f ///
            sqrt(`O'[`i',`i']) / sqrt(`V'[`i',`i'])
    }

    local fits
    forvalues c = 1/`cuts' {
        quietly gen byte above`c' = y_`model' > `c'
        quietly logit above`c' `features', `opt'
        estimates store m`c'
        local fits `fits' m`c'
    }
    quietly suest `fits'
    local all
    foreach x of local features {
        local one
        forvalues c = 2/`cuts' {
            local one `one' ([m`c'_above`c']`x' = [m1_above1]`x')
        }
        quietly test `one'
        file write `tests' "`model',`x'," %20.0g (r(chi2)) "," (r(df)) "," %20.0g (r(p)) _n
        local all `all' `one'
    }
    quietly test `all'
    file write `tests' "`model',all," %20.0g (r(chi2)) "," (r(df)) "," %20.0g (r(p)) _n
    drop above*
    estimates clear
}
file close `out'
file close `tests'
