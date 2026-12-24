// Stopping criteria of the AJD algorithms of pyRiemann: report of the
// benchmark. Build: typst compile docs/report/report.typ. Tables read
// docs/report/data/*.csv, written by
// `uv run python -m reports.stopping_criteria <results> --out <dir>`;
// figures come from docs/report/figures/fig_*.py <results>.

#import "@preview/bloated-neurips:0.8.0": appendix, neurips2026

#show: neurips2026.with(
  title: [Stopping criteria of the joint diagonalization algorithms of pyRiemann],
  authors: (((name: "pyRiemann", affl: ()),), (:)),
  keywords: ("approximate joint diagonalization", "stopping criterion", "benchmark"),
  abstract: [
    The approximate joint diagonalization (AJD) functions of pyRiemann,
    `jade`, `ajd_pham` and `uwedge`, stop when a criterion of their own
    falls below `eps`, or after `n_iter_max` iterations. This report
    checks, for each of them and for qndiag, whether these criteria and
    four candidates stop when the diagonalizer is within the tolerance of
    the limit of the algorithm, and not long before or after. Every
    iterate of 324 runs, on 36 simulated datasets and on EEG matrices of
    the CSP and AJDC use cases, is replayed with benchopt. The criteria of
    `ajd_pham` and `uwedge` are not calibrated: Pham's stops with errors
    about $10^6$ times the tolerance, U-WEDGE's is early or late depending
    on the tolerance. The distance between successive iterates, corrected
    by its observed contraction $hat(rho) \/ (1 - hat(rho))$, stops the
    three algorithms of pyRiemann within 1.21 times the tolerance in 95~%
    of the runs, at every tolerance from $10^(-6)$ to $10^(-16)$, at the cost of
    more iterations than the current `n_iter_max`. The report proposes it
    for `ajd_pham` and `uwedge`, with `eps` bounding the error of the
    diagonalizer, while `jade` keeps its own rule, within a factor 60 of
    `eps`.
  ],
  accepted: none,
  bibliography: bibliography("references.bib"),
  aux: (
    get-notice: _ => [Technical report of the benchmark
      #link("https://github.com/pyRiemann/benchmark_jointdiag")[`pyRiemann/benchmark_jointdiag`], December 2026.],
  ),
)

#show table: set par(justify: false)
// keep each heading on the page of its first paragraph
#show heading: it => block(sticky: true, it)

#let bad = rgb("#c62828")
// error at the stop over tol, 95th percentile: dark green up to 1 (the
// green of the kept defaults), light green below 10, red from 10
#let q-good = rgb("#008763")
#let q-fair = rgb("#4DAF4A")
// defaults of the functions: kept in green, changed in bold deep orange,
// as in the figure of the defaults (dark shades of #009E73 and #D55E00)
#let kept = rgb("#008763")
#let changed = rgb("#C35600")
#let kp(x) = text(fill: kept, x)
#let ch(x) = text(fill: changed, weight: "bold", x)

#let summary = csv("data/summary.csv", row-type: dictionary)
#let algorithms = ("Jade", "Pham", "U-WEDGE", "qndiag", "qndiag ortho")
#let criteria = (
  ("crit", [own criterion]),
  ("step", [step $delta_k$]),
  ("step_corrected", [corrected step $c_k$]),
  ("rel_grad", [relative gradient]),
  ("off_change", [off-diagonal change]),
)

// three significant digits in [0.01, 1000), so that a ratio shows on
// which side of 1 or 10 it falls; else two, as a power of ten. Text, not
// math, so that bold applies.
#let fmt(x) = {
  if x == 0 { return [0] }
  let e = calc.floor(calc.log(x, base: 10))
  if e >= -2 and e < 3 {
    [#calc.round(x, digits: calc.max(0, 2 - e))]
  } else {
    let m = calc.round(x / calc.pow(10.0, e), digits: 1)
    if m == 10 { e = e + 1; m = 1.0 }
    let pow = [10#super[#if e < 0 { "−" + str(-e) } else { str(e) }]]
    if m == 1 { pow } else { [#m#sym.dot.c#pow] }
  }
}

// order of magnitude of a ratio of at least 10: > 10, > 10^2...
#let order(x) = {
  let e = calc.floor(calc.log(x, base: 10))
  [#sym.gt#h(0.15em)#if e == 1 [10] else [10#super[#e]]]
}

// one cell: 95th percentile of the error at the stop over tol, with the
// share of runs that never stop
#let q-cell(algo, crit, tol, bold: false) = {
  let r = summary.find(r => r.algo == algo and r.crit == crit and r.tol == tol)
  if r == none { return [] }
  let never = float(r.never_pct)
  if r.err_stop_95 == "" { return text(fill: bad)[never] }
  let q = float(r.err_stop_95) / float(r.tol)
  let w = if bold { "bold" } else { "regular" }
  let num = if q >= 10 { text(fill: bad, order(q)) }
    else { text(fill: if q <= 1 { q-good } else { q-fair }, weight: w, fmt(q)) }
  if never > 0 { num + text(size: 0.8em, fill: bad)[ (#calc.round(never) %)] } else { num }
}

#let results-table = {
  let tols = ("0.0001", "1e-08", "1e-12", "1e-16")
  let cells = ()
  for (i, algo) in algorithms.enumerate() {
    if i > 0 { cells.push(table.hline(stroke: 0.5pt + rgb("#707070"))) }
    cells.push(table.cell(colspan: 5)[*#algo*])
    if algo == "Jade" {
      cells.push([#sym.dagger #strong[own criterion]])
      cells.push(table.cell(colspan: 4, align: center)[not replayed: real runs of `jade(eps)`, @fig-jade])
    }
    for (c, name) in criteria {
      if not summary.any(r => r.algo == algo and r.crit == c) { continue }
      let rec = c == "step_corrected" and algo in ("Pham", "U-WEDGE")
      cells.push(if rec { [#sym.dagger #strong(name)] } else { name })
      for tol in tols { cells.push(q-cell(algo, c, tol, bold: rec)) }
    }
  }
  set text(size: 9pt)
  table(
    columns: (auto,) + (1fr,) * 4,
    align: (left,) + (right,) * 4,
    stroke: none,
    inset: (x: 4pt, y: 2.2pt),
    table.hline(),
    table.header([*criterion*], [$"tol" = 10^(-4)$], [$10^(-8)$], [$10^(-12)$], [$10^(-16)$]),
    table.hline(stroke: 0.5pt),
    ..cells,
    table.hline(),
  )
}

= Summary <summary>

Each AJD function of pyRiemann @pyriemann stops when a criterion of its
own falls below `eps`, or after `n_iter_max` iterations. This report
checks whether these criteria, and four candidates, stop at the right
time: when the diagonalizer $B_k$ is within the tolerance of the limit of
the algorithm, and not much later (@algorithms). Each algorithm runs once
per dataset with `eps = 0`, every iterate is recorded, and each criterion
is replayed afterwards with benchopt @moreau2022, which also draws the
figures of this report in its HTML page (@protocol, @benchopt-plots[Appendix]).
@fig-trajectory shows the protocol on one run. The data are 36 simulated
datasets of controlled size, noise and conditioning, and the matrices
that CSP and AJDC diagonalize on the EEG of 9 subjects (@datasets).
@tab-algos gives the current stopping rule of each function and
@tab-verdict the proposed one, a criterion, a tolerance and a maximum
number of iterations; @conclusion gives the observations behind them, and
@computation-time their cost in time.

#figure(
  placement: auto,
  image("figures/trajectory.pdf", width: 82%),
  caption: [The protocol on one run of `ajd_pham`, AJDC matrices of
    subject 7. The error is the Amari distance to the last iterate; each
    criterion stops at the first iteration $k^*$ where it falls below
    $"tol" = 10^(-8)$ (large markers). Details in @criteria-def[Appendix].],
) <fig-trajectory>

#figure(
  placement: auto,
  table(
    columns: (auto, auto, auto, 1fr, auto),
    align: left,
    stroke: none,
    inset: (x: 4pt, y: 3pt),
    table.hline(),
    table.header([*algorithm*], [*function*], [*$B$*], [*own criterion*], [*defaults*]),
    table.hline(stroke: 0.5pt),
    [Jade @cardoso1996], [`jade`], [orthogonal], [largest $|sin theta|$ of the rotations of a sweep], [$10^(-8)$, 100],
    [Pham @pham2001], [`ajd_pham`], [any], [Newton decrement of a sweep over $n(n-1)$], [$10^(-6)$, 20],
    [U-WEDGE @tichavsky2008], [`uwedge`], [any], [absolute change of the off-diagonal energy], [$10^(-7)$, 100],
    [qndiag @ablin2018], [--], [both], [relative gradient norm, below], [--],
    table.hline(),
  ),
  caption: [The algorithms, their functions in pyRiemann and their own
    stopping criteria, with the default `eps` and `n_iter_max`. The
    wrapper `ajd` sets `eps` $= 10^(-6)$ and `n_iter_max` $= 100$ for
    all of them.],
) <tab-algos>

#figure(
  placement: auto,
  table(
    columns: (auto, 1fr, 1fr, auto, auto),
    align: left,
    stroke: none,
    inset: (x: 4pt, y: 3pt),
    table.hline(),
    table.header([*function*], [*current rule*], [*proposed criterion*], [*`eps`*], [*`n_iter_max`*]),
    table.hline(stroke: 0.5pt),
    [`jade`], [largest sine of a sweep, $10^(-8)$, 100], [#kp[kept]], [#kp[10#super[−8]]], [#ch[250]],
    [`ajd_pham`], [Newton decrement, $10^(-6)$, 20], [#ch[corrected step]], [#ch[10#super[−8]]], [#ch[2500]],
    [`uwedge`], [change of the off-diagonal energy, $10^(-7)$, 100], [#ch[corrected step]], [#ch[10#super[−8]]], [#ch[2000]],
    [`ajd`], [$10^(-6)$, 100 for every method], [#ch[the defaults of each function]], [--], [--],
    [`AJDC`], [`ajd_pham`, $10^(-6)$, 100], [#ch[the defaults of `ajd_pham`]], [--], [--],
    table.hline(),
  ),
  caption: [Proposed stopping rule of each AJD function of pyRiemann.
    `eps` bounds the error of $B$: the corrected step, measured in the
    Amari distance, is compared with $"eps"^2$. `n_iter_max` covers the
    slowest run at that tolerance. Kept values in green, changed ones in
    bold orange.],
) <tab-verdict>

= Algorithms and criteria <algorithms>

An AJD algorithm looks for a matrix $B$ that makes the matrices
$C_1, dots, C_m$ of size $n times n$ as diagonal as possible,
$D_i = B C_i B^top$. $B$ is defined up to the permutation and the scaling
of its rows. pyRiemann has three such algorithms (@tab-algos): Jade, which
restricts $B$ to orthogonal matrices and applies Jacobi rotations by
sweeps over the pairs of rows @cardoso1996; Pham's algorithm, which
minimizes a log-likelihood criterion @pham2001; and U-WEDGE, by Gauss
iterations on a weighted least-squares criterion
@tichavsky2008 @tichavsky2009. qndiag, a quasi-Newton method on Pham's
criterion @ablin2018, is benchmarked for comparison, on both problems: it
is not part of pyRiemann.

Since $B$ is defined up to permutation and scaling, iterates are compared
with the Amari distance @amari1996 of $G = W A$ to the permutation and
scaling matrices,
$ d_A (G) = 1/(2n) (sum_p (sum_q P_(p q))/(max_q P_(p q))
  + sum_q (sum_p P_(p q))/(max_p P_(p q)) - 2n),
  quad P_(p q) = (|G_(p q)|^2)/(max_r |G_(p r)|^2). $
It vanishes when $G$ is a permutation and scaling matrix, and it is
quadratic in the error: if $B = (I + E) B_star$ up to permutation and
scaling, $d_A (B B_star^(-1))$ is of the order of $norm(E)^2 \/ n$. A
tolerance $"tol"$ on $d_A$ thus asks for an error of about
$sqrt("tol")$ on $B$.

The candidate criteria are computed on the iterates $B_k$ and the matrices
$D_(i,k) = B_k C_i B_k^top$ (@tab-criteria). The step and the corrected
step are those of the report of benchmark_mean: the corrected step
estimates the remaining distance to the limit of a sequence that
contracts by $hat(rho)_k$ at each iteration, and the square roots put
the contraction on the scale of $B$. The relative gradient is qndiag's
criterion made independent of the scale of the rows of $B$; it vanishes
only at the limits of Pham and qndiag, which minimize the same criterion.

#figure(
  placement: auto,
  table(
    columns: (auto, 1fr),
    align: (left, left),
    stroke: none,
    inset: (x: 4pt, y: 4pt),
    table.hline(),
    table.header([*criterion*], [*definition*]),
    table.hline(stroke: 0.5pt),
    [error], [$e_k = d_A (B_k B_K^(-1))$, $B_K$ the last iterate of the run],
    [step], [$delta_k = d_A (B_k B_(k-1)^(-1))$],
    [corrected step], [$c_k = (hat(rho)_k \/ (1 - hat(rho)_k))^2 delta_k$, $hat(rho)_k = sqrt(delta_k \/ delta_(k-1))$; $+infinity$ if $hat(rho)_k >= 1$],
    [relative gradient], [$norm(1/m sum_i "diag"(D_(i,k))^(-1) D_(i,k) - I)_F \/ sqrt(n)$, rows of $B_k$ scaled to $1/m sum_i "diag"(D_(i,k)) = I$],
    [off-diagonal change], [$|o_k - o_(k-1)| \/ o_k$, $o_k = 1/(m n (n-1)) sum_i sum_(p != q) (D_(i,k))_(p q)^2 \/ ((D_(i,k))_(p p) (D_(i,k))_(q q))$],
    table.hline(),
  ),
  caption: [Error and candidate criteria at iteration $k$. The own
    criteria of the algorithms are in @tab-algos.],
) <tab-criteria>

= Protocol <protocol>

Each algorithm runs once per dataset with `eps = 0`, through the
`callback` argument of the branch `feature/ajd-callback` of the fork
`sylvchev/pyRiemann` (commit `267d6fa`), which passes every iterate
$B_k$ and the value that the function compares to `eps`. A run stops after
5000 iterations, or at a fixed point: three iterations that leave $B$
unchanged to four units in the last place. The reference $B_K$ is the
last iterate, so that the error $e_k$ measures the distance to the limit
of the algorithm, not to the mixing matrix of the simulations: with noise
the two differ, and the algorithms minimize different criteria. 223 of
the 270 runs of the three algorithms of pyRiemann and qndiag reach a fixed
point or stop by themselves; the others end at 5000 iterations with a
last step below $10^(-21)$, within rounding of their limit
(@tab-reference[Appendix]).

benchopt then replays each run iterate by iterate and computes every
criterion (@tab-criteria). For a criterion and a tolerance, the rule stops
at the first $k$ with criterion below $"tol"$, written $k^*$; its quality
is $q = e_(k^*) \/ "tol"$: a calibrated criterion gives $q$ close to 1,
an early one $q >> 1$, and a late one $q << 1$ at the cost of
iterations. The tables give the 95th percentile of $q$ over the 54 runs of
each algorithm, at tolerances from $10^(-2)$ to $10^(-16)$.

`jade` skips the rotations whose sine is below `eps`, so its replay with
`eps = 0` does not reproduce `jade(eps)`. Its own rule is therefore
measured by real runs of `jade(eps)` for seven values of `eps`, whose
error is measured against the limit of the replay.

= Datasets <datasets>

The simulated matrices are $C_i = A Lambda_i A^top + sigma^2 N_i N_i^top$,
with $Lambda_i$ diagonal of entries uniform on $[0, 1]$, $N_i$ and $A$
Gaussian, $i = 1, dots, m$. The grid crosses $m in {20, 100}$,
$n in {5, 10, 20}$, $sigma in {0.01, 0.1}$ and the condition number of
the mixing matrix $A$: that of a Gaussian matrix, 1 (an orthogonal $A$),
or 100, set through its singular values. This gives 36 datasets.

The EEG matrices come from the 22 channels of the 9 subjects of
BNCI2014_001 @tangermann2012, through MOABB @jayaram2018 (motor imagery,
four classes, 250 Hz). They are those of two uses of AJD in pyRiemann:
the Riemannian means of the covariance matrices of the four classes, that
multiclass CSP diagonalizes @grossewentrup2008; and the cospectra between
8 and 30 Hz averaged over the epochs, normalized by their trace and
whitened by their mean, that AJDC diagonalizes @congedo2008, without the
weights of AJDC. Each of the 54 datasets is diagonalized by Jade and the
orthogonal qndiag, and by Pham, U-WEDGE and qndiag without constraint.

= Results <results>

@tab-results gives the quality of the stops of every criterion,
@fig-stops the same numbers at every tolerance, and @fig-calibration the
error against three criteria at each iterate.

#figure(
  placement: auto,
  results-table,
  caption: [95th percentile over 54 runs of the error at the stop over
    the tolerance, $q = e_(k^*) \/ "tol"$: dark green up to 1, light green
    below 10, red from 10, as its order of magnitude; in parentheses, the
    share of runs that never stop. †~The proposed criterion, in bold.],
) <tab-results>

At $10^(-2)$, the corrected step is early for every algorithm ($q$
between 15 and 50): the contraction is not established in the first
iterations. Below, the algorithms differ.

*Jade.* The corrected step is calibrated from $10^(-4)$ to $10^(-16)$,
with $q$ between 0.83 and 1.2 at the 95th percentile; the worst run stays
within a factor 7, except one run stopped 703 times above $10^(-12)$. The
step stops about 18 times above the tolerance. The real runs of
`jade(eps)` stop with a median error of about $10 thin "eps"^2$ and at most
$4 dot 10^3 thin "eps"^2$ (@fig-jade), so that `eps` bounds the error of $B$
within a factor 60, after up to 182 sweeps for `eps` $= 10^(-8)$, more
than the default 100. The exception is `eps` $= 10^(-3)$, where one run
stops at an error of 0.14.

#figure(
  placement: auto,
  image("figures/stops.pdf", width: 100%),
  caption: [Error at the stop over the tolerance, 95th percentile over
    54 runs, against the tolerance. Below the dashed line, the stops are
    within the tolerance.],
) <fig-stops>

*Pham.* Its own criterion stops with errors $1.7 dot 10^6$ times the
tolerance at every tolerance below $10^(-6)$, and $4 dot 10^8$ times in
the worst run: at the default `eps` $= 10^(-6)$, the 95th percentile of
the error is 0.27. The corrected step is calibrated from $10^(-4)$
($q <= 1.15$ at the 95th percentile, at most 2.6), and in every run below
$10^(-12)$; it needs a median of 52 and at most 2370 iterations at
$10^(-16)$, far above the default 20.

#figure(
  placement: auto,
  image("figures/calibration.pdf", width: 100%),
  caption: [Error against criterion at up to 60 log-spaced iterates of
    each run, all datasets together. In the shaded half, a tolerance equal
    to the criterion would stop too early.],
) <fig-calibration>

*U-WEDGE.* Its own criterion, an absolute change, is early at large
tolerances ($q = 280$ at $10^(-8)$), late at small ones, and never stops
7~% of the runs from $10^(-14)$. The corrected step is calibrated from
$10^(-6)$ ($q <= 1.21$ at the 95th percentile; at most 14, at
$10^(-8)$), after at most 1760 iterations at $10^(-16)$.

*qndiag.* Its own criterion, the gradient norm, is early at $10^(-4)$
($q = 730$), within a factor 3 at $10^(-8)$, late below, and never stops
at $10^(-16)$. The corrected step is calibrated from $10^(-6)$ to
$10^(-8)$, then early ($q = 270$ at $10^(-12)$, on the CSP matrices
only): a step halved by the line search reads as a fast contraction, and
the estimate falls far below the error (@fig-calibration, @limits). The package
`qndiag` and the reimplementation of the benchmark give the same stops
down to $10^(-8)$, and differ below.

#figure(
  placement: auto,
  image("figures/jade_eps.pdf", width: 60%),
  caption: [Error of `jade(eps)` at its own stop, one point per dataset,
    against `eps`; families shifted along the horizontal axis for
    legibility.],
) <fig-jade>

= Computation time <computation-time>

A replay gives the iterations of each stop, not its time. The time of a
stop is that of the setup and of its iterations, each timed apart for the
number and the size of the matrices of the dataset, on one core of a
laptop (@defaults-app[Appendix]). One iteration takes from about 0.3~ms, for
20 matrices of size 5, to 12~ms, for 100 matrices of size 20, with `jade`
and `ajd_pham`, and from 0.12 to 1.0~ms with `uwedge`; about 6.7~ms with
`ajd_pham` on the AJDC matrices, 11 of size 22. The proposed test, an
Amari distance between successive diagonalizers, changes the cost of an
iteration by $-2$ to $+11$~% for `ajd_pham` and by 0 to $+26$~% for
`uwedge`, the most on the CSP matrices, where an iteration of `uwedge`
takes 0.15~ms; the timings of the unchanged `jade` vary by 6~%. The last row of
@fig-defaults gives the time of each run against `n_iter_max`.

Precision is cheap (@fig-tradeoff). From `eps` $= 10^(-4)$ to
$10^(-10)$, the median error falls by about 12 orders of magnitude, while
the time of a run grows from about 0.55 to 1.2 times its time with the
proposed defaults: each decade of `eps` costs 10 to 12~% of that time,
since the convergence is linear and each digit takes the same number of
iterations. Against the current defaults
(@tab-time), the proposed ones leave the median time of `jade` unchanged,
and multiply that of `ajd_pham` by 5, to 0.2~s, and that of `uwedge` by
1.7, to 15~ms, while their median error falls from $2 dot 10^(-5)$ and
$3 dot 10^(-13)$ to below $10^(-16)$. The longest stop, 11.7~s for
`ajd_pham`, is a run on 20 matrices of size 20, conditioning 100 and
noise 0.1, that converges in 1943 iterations; its current default stops
it at 20, with an error of 1.0.

`n_iter_max` bounds the time of a run that does not converge: 2500
iterations of `ajd_pham` take 31~s on 100 matrices of size 20, and 17~s
on the AJDC matrices; 2000 of `uwedge`, 2.1~s; 250 sweeps of `jade`,
3.1~s. In the benchmark, 8 runs of `ajd_pham` out of 54 take more than
1~s, and the 95th percentile is 4.8~s.

#figure(
  placement: top,
  image("figures/defaults.pdf", width: 100%),
  caption: [Choice of each parameter of the AJD functions, the two others
    at their proposed values, one point per run. Colour: verdict on the
    value; square: current default of the function or of `ajd()`; filled:
    the run reaches `n_iter_max`; bars: medians; dashes: $"eps"^2$ and
    `n_iter_max`. Settings in @defaults-app[Appendix].],
) <fig-defaults>

#figure(
  placement: auto,
  image("figures/tradeoff.pdf", width: 100%),
  caption: [Error against time at the stop, one point per run, with the
    proposed criterion and `n_iter_max`; the time of each run is divided by
    its time with the proposed defaults. Grey lines join the stops of a run
    at each tested `eps`; the large square is the median of the current
    default. Timing in @defaults-app[Appendix].],
) <fig-tradeoff>

#let times = csv("data/time.csv", row-type: dictionary)
#figure(
  placement: auto,
  {
    let names = (
      "default": [default],
      "ajd()": [`ajd()`],
      "ajd(), AJDC": [`ajd()`, AJDC],
      "proposed": [#sym.dagger proposed],
    )
    let cells = ()
    for (i, f) in ("jade", "ajd_pham", "uwedge").enumerate() {
      if i > 0 { cells.push(table.hline(stroke: 0.5pt + rgb("#707070"))) }
      for (key, name) in names {
        let r = times.find(r => r.function == f and r.setting == key)
        if r == none { continue }
        let w = if key == "proposed" { "bold" } else { "regular" }
        let num(x) = text(weight: w, fmt(float(x)))
        cells += (
          if key == "default" { raw(f) } else { [] },
          text(weight: w, name),
          text(weight: w, r.n_iter_max),
          num(r.err_median), num(r.err_max),
          num(r.time_median_s), num(r.time_max_s),
          text(weight: w, r.capped),
          num(r.time_cap_s),
        )
      }
    }
    set text(size: 9pt)
    table(
      columns: (auto, auto) + (1fr,) * 7,
      align: (left, left) + (right,) * 7,
      stroke: none,
      inset: (x: 3pt, y: 2.2pt),
      table.hline(),
      table.header(
        [], [], [],
        table.cell(colspan: 2, align: center)[*error at the stop*],
        table.cell(colspan: 2, align: center)[*time at the stop (s)*],
        [], [],
        [*function*], [*setting*], [*`n_iter_max`*], [*median*], [*max*],
        [*median*], [*max*], [*capped*], [*cap (s)*],
      ),
      table.hline(stroke: 0.5pt),
      ..cells,
      table.hline(),
    )
  },
  caption: [Stops of the current and proposed (#sym.dagger) defaults over
    the 54 runs: error in $d_A$, time, runs that reach `n_iter_max`, and
    time of `n_iter_max` iterations on the largest problem timed.],
) <tab-time>

= Limits <limits>

The reference is the last iterate of the same run: a run that has not
converged after 5000 iterations is judged against where it stands, and
the error cannot be measured below the rounding floor, around $10^(-30)$
in $d_A$. The error is the Amari distance, quadratic in the error of $B$;
a tolerance on it is the square of a tolerance on $B$, which the proposed
`eps` takes into account (@tab-verdict). Each algorithm runs once per
dataset from its default initialization, the data are deterministic, and
the comparison is made in iterations, converted into time with the cost
of one iteration timed apart (@computation-time). AJDC is run without its weights.

The early stops of the corrected step on qndiag below $10^(-8)$ come from
its line search, which halves the step until the loss decreases. Replayed
on the CSP matrices of subject 5, four matrices of size 22, qndiag
contracts at $hat(rho) = 0.956$ until a full step decreases the loss by
about $10^(-14)$, a few units of rounding of the loss ($-10.24$, spacing
$1.8 dot 10^(-15)$). The test of the line search is then decided by
rounding: the step is halved at random iterations, from iteration 220 in
the benchmark and 223 in the replay on a laptop, and each halving reads
as a contraction of 0.48, which stops the rule. The AJD functions of
pyRiemann evaluate no loss and have no line search.

The runs of 23 December 2026 took 4.8 CPU hours charged on the Margaret cluster, 0.07 kWh and
2.3 gCO2e as estimated by GA4HPC, the HPC version of Green Algorithms
@lannelongue2021, with 8.6 W per core, PUE 1.56 and 33.44 gCO2e/kWh. The
analysis, run on a laptop, is not counted.

= Conclusion and recommendations <conclusion>

The recommendations rest on four observations. First, the own criteria
of `ajd_pham` and `uwedge` are not calibrated. Pham's stops with an
error a million times the tolerance, so that its default `eps` of
$10^(-6)$ leaves errors of order 0.3 in the Amari distance; U-WEDGE's
measures an absolute change, early or late depending on the tolerance.
Jade's sine is better behaved: its error stays within a factor 60 of
`eps` on $B$ for `eps` $<= 10^(-4)$.

Second, the distance between successive iterates stops 18 to 2000 times
above the tolerance: the algorithms converge linearly, and these ratios
imply contraction rates on $B$ from about 0.8 for Jade to 0.98 for
U-WEDGE, so that the remaining distance is many steps.
Corrected by $hat(rho)_k \/ (1 - hat(rho)_k)$, the step stops Jade, Pham
and U-WEDGE within 1.21 times the tolerance in 95~% of the runs at every
tolerance from $10^(-6)$ to $10^(-16)$, and within a factor 15 in all but
one run,
as it did for the slow means of benchmark_mean. It needs no constant of
the algorithm and no unit, since the Amari distance depends neither on
the scale of the matrices nor on that of the rows of $B$.

Third, a calibrated stop costs iterations: at $10^(-16)$ in $d_A$, a
median of 13, 52 and 64 iterations for Jade, Pham and U-WEDGE, and up to
211, 2370 and 1760 on the slowest runs, simulated with conditioning 100
and noise 0.1, or for Jade the AJDC matrices of subject 4. The default `n_iter_max` of `ajd_pham`, 20, stops before the
median run converges. In time, the median stop of the proposed rules
takes 0.05, 0.2 and 0.015~s, and the slowest 2.2, 11.7 and 1.8~s, on one
core of a laptop (@computation-time).

Finally, the defaults of the functions are not those that run: the
wrapper `ajd`, through which CSP goes, sets `eps` $= 10^(-6)$ and
`n_iter_max` $= 100$ for every method, and AJDC calls `ajd_pham` with
`n_iter_max` $= 100$; only a direct call of `ajd_pham` stops after 20
iterations. A change of the rule must reach `ajd` and AJDC as well.

@tab-verdict follows from these observations. `eps` bounds the error of
$B$, as the sine of `jade` already does, so that the corrected step is
compared with $"eps"^2$ in the Amari distance; at the proposed $10^(-8)$,
$B$ is accurate to about 8 digits. `jade` keeps its own rule, which stays
within a factor 60 of `eps` and whose behaviour users know; its
`n_iter_max` rises to 250, above the 182 sweeps of its slowest run at
$10^(-8)$. The values of `n_iter_max` cover the slowest run rather than a
percentile: the cap costs time only on runs that are slow anyway, the
functions warn when they reach it, and caps at the 95th percentile, 769
and 738 iterations for Pham and U-WEDGE at $10^(-16)$, would make 5~% of
their runs in the benchmark warn. The early stops of the corrected step on qndiag come from
its line search (@limits), which the functions of pyRiemann do not have.

@fig-defaults shows each choice run by run, one parameter per row, the
two others at their proposed values. The corrected step is the only
criterion that stops `ajd_pham` and `uwedge` at the tolerance: the step,
and the own criterion of `ajd_pham`, stop earlier, the off-diagonal
change, the relative gradient and the own criterion of `uwedge` much
later (first row). Each decade of `eps` divides the error by about 100,
as the square of a tolerance on $B$ (second row). The proposed
`n_iter_max` is the first tested value that no run reaches (third row),
and the time it adds falls on the slow runs only (fourth row). With
their current defaults (@tab-time), `ajd_pham` stops with a median error
of $2 dot 10^(-5)$ in $d_A$, and up to 1.4, and 11 of the 54 runs reach
its 20 iterations; `uwedge` stops at a median of $3 dot 10^(-13)$, and up
to 0.48, and 11 runs reach its 100 iterations. With the proposed rules,
both stop below $2 dot 10^(-16)$ in every run, after a median of 52 and
64 iterations. `jade` keeps its stops, but for the three runs that the
cap of 100 sweeps cuts.

#show: appendix

= Convergence of the references <reference-app>

#let refs = csv("data/references.csv", row-type: dictionary)
#figure(
  table(
    columns: 6,
    align: (left,) + (right,) * 5,
    stroke: none,
    inset: (x: 4pt, y: 2.5pt),
    table.hline(),
    table.header([*algorithm*], [*runs*], [*converged*], [*iterations, median*], [*max*], [*last step, capped runs*]),
    table.hline(stroke: 0.5pt),
    ..refs.map(r => (
      r.algo, str(int(float(r.runs))), str(int(float(r.converged))),
      str(float(r.iter_median)), str(int(float(r.iter_max))),
      if r.capped_step_max == "" { [--] } else { [≤ #fmt(float(r.capped_step_max))] },
    )).flatten(),
    table.hline(),
  ),
  caption: [Runs that reach a fixed point or stop by themselves
    (converged), their iterations, and the largest last step $delta_K$ of
    the runs capped at 5000 iterations.],
) <tab-reference>

= Definitions in detail <criteria-def>

The own criteria are the values that the functions of pyRiemann compare
to `eps` (branch `feature/ajd-callback`): for `jade`, the largest sine of
the Jacobi angles of a sweep; for `ajd_pham`, the Newton decrement of the
sweep, $m "Re"(g_(p q) overline(h_(p q)) + g_(q p) h_(q p)) \/ 2$ summed
over the pairs of rows, $g$ the gradient and $h$ the Newton step of the
pair, divided by $n(n-1)$; for `uwedge`, the absolute change of the
off-diagonal energy $sum_i sum_(p != q) (D_(i,k))_(p q)^2$ between two
iterations; for qndiag, $norm(1/m sum_i "diag"(D_(i,k))^(-1) D_(i,k) - I)_F \/ sqrt(n)$,
without scaling. In @fig-trajectory, the AJDC matrices of subject 7 are
diagonalized by `ajd_pham`; its own criterion stops at $k^* = 15$ with an
error 560 times the tolerance, the step at $k^* = 22$ (6.8 times), and the
corrected step at $k^* = 26$ (0.56 times).

= Current and proposed defaults <defaults-app>

@fig-defaults, @fig-tradeoff and @tab-time replay, on the recorded
iterates of `ajd_pham` and `uwedge`, the rule of each setting: the first
iteration whose criterion is below the tolerance, or `n_iter_max`, where
the function warns. In @fig-defaults, each row changes one parameter of
the proposed rule, the corrected step compared with $"eps"^2 = 10^(-16)$
and `n_iter_max` $= 2500$ and 2000; every replayed criterion is compared
with $"eps"^2$, so that the first row judges them at the same tolerance
on $d_A$. The current defaults compare the own criterion with `eps`, as
the functions do: a direct call stops at `eps` $= 10^(-6)$ after at most
20 iterations for `ajd_pham`, and at $10^(-7)$ after 100 for `uwedge`;
`ajd()` sets $10^(-6)$ and 100 for every method, as AJDC does for
`ajd_pham`. For `jade`, the points are the real runs of `jade(eps)` and
their sweeps, its sine being compared with `eps`. The runs that need more
sweeps than `n_iter_max`, three at $10^(-8)$ and two at $10^(-6)$ for a
cap of 100, are cut; their error is approximated by that of the replay
with `eps` $= 0$ at that sweep, which also applies the rotations below
`eps`.

The time of a stop after $k^*$ iterations is $t_0 + k^* t_1$, where the
setup $t_0$ and the time $t_1$ of one iteration depend on the function
and on the number and the size of the matrices of the dataset
(`reports/iteration_time.py`). With $t(K)$ the shortest of five calls of
$K$ iterations with `eps` $= 0$ on random SPD matrices of that size,
$t_0 = t(0)$ and $t_1 = (t(K) - t_0) \/ K$, with $K$ such that $t(K)$ is
about 0.2~s; one core of a laptop, one thread for the linear algebra. The
current defaults are timed with pyRiemann before the change, the
proposed ones after it. The time to estimate the matrices is not
counted.

= Figures in the HTML page of benchopt <benchopt-plots>

The figures of this report draw the data of three custom plots of
benchopt, in `plots/`: "Error at the stop" (@fig-stops, without the
division by the tolerance), "Error against criterion"
(@fig-calibration) and "jade(eps)" (@fig-jade). Their HTML page is
rendered by `uv run python -m reports.benchopt_html <results>`, which
leaves out the default curves of benchopt: with every measured column of
every run, they made a page of 1.3 GB on the full grid. The trajectory of
@fig-trajectory is among these default curves, column `dist_ref`. @fig-tradeoff,
@fig-defaults and @tab-time have no custom plot: their stops come from
`rule_stops` in `benchmark_utils/stopping.py`, and their times from the
timings of `reports/iteration_time.py`.
