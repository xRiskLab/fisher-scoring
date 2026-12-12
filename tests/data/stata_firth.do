* Reference fits for tests/test_stata_firth.py.
*
* Firth logistic regression is written out from its definition and maximized by
* ml: log likelihood + 0.5 * ln|X'WX|, with W = p * (1 - p). Standard errors come
* from the inverse of X'WX at the estimates, as in FirthLogisticRegression.
* Generated with Stata/SE 12.0. Run from the repository root.
version 12
set more off
insheet using tests/data/stata_firth.csv, clear comma double

capture program drop firth_d0
program firth_d0
    args todo b lnf
    tempvar xb l w
    tempname info
    mleval `xb' = `b'
    quietly gen double `l' = ln(cond($ML_y1 == 1, invlogit(`xb'), invlogit(-`xb')))
    mlsum `lnf' = `l'
    if `lnf' >= . exit
    quietly gen double `w' = invlogit(`xb') * invlogit(-`xb')
    quietly matrix accum `info' = $firth_x [iweight = `w']
    scalar `lnf' = `lnf' + 0.5 * ln(det(`info'))
end

tempname out
file open `out' using tests/data/stata_firth_reference.csv, write replace
file write `out' "model,term,estimate,std_error,penalized_ll" _n

foreach model in rare separated {
    global firth_x "x1 x2"
    if "`model'" == "separated" global firth_x "x1 z"
    quietly ml model d0 firth_d0 (y_`model' = $firth_x)
    quietly ml maximize, tolerance(1e-10) ltolerance(1e-13) nrtolerance(1e-11)
    display "`model': converged = " e(converged)
    assert e(converged) == 1
    tempvar xb w
    quietly predict double `xb', xb
    quietly gen double `w' = invlogit(`xb') * invlogit(-`xb')
    tempname b info V
    matrix `b' = e(b)
    quietly matrix accum `info' = $firth_x [iweight = `w']
    matrix `V' = syminv(`info')
    local i = 0
    foreach term in $firth_x _cons {
        local ++i
        file write `out' "`model',`term'," %20.0g (`b'[1,`i']) "," ///
            %20.0g (sqrt(`V'[`i',`i'])) "," %20.0g (e(ll)) _n
    }
}
file close `out'

* For comparison: maximum likelihood has no finite estimate under separation
capture noisily logit y_separated x1 z
