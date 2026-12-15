# What AI-assisted pro se lawsuits may cost (estimate, Dec 2026)

**This is a model, not a measurement.** No court records which cases were written with AI, so the totals below combine measured case counts with published fee and court-cost figures. Each input has a low, middle and high value. Treat the middle column as a rough central estimate and the high column as an upper bound.

Scope: civil lawsuits filed by self-represented (pro se) plaintiffs that were drafted with AI. Costs counted: lawyers' fees paid by defendants, plus judge and court-staff time. Not counted: the plaintiff's own costs, appeals beyond what the averages include, insurance overhead, and time spent by defendants themselves.

## Formula

For each level (federal, state):

    cost = pro se plaintiff cases × AI share × share that reach a defendant × defense cost per case
         + AI-assisted cases × court hours per case × court cost per hour

Defense cost per case = hours per defendant × blended hourly rate × number of separately represented defendants.

## Inputs

| Input | Low | Middle | High | Source |
|---|---|---|---|---|
| Federal pro se non-prisoner civil cases per year | 36,894 | 36,894 | 36,894 | FJC Integrated Database, FY2026, original filings only (about 44,000 counting removals and transfers; see RESULTS.md) |
| State general-civil cases with a pro se plaintiff per year | 150k | 225k | 300k | Assumption: 3–6% of ~5M state general-civil filings (11.8M civil filings minus debt collection, evictions and small claims; NCSC Landscape of Civil Litigation) |
| Share drafted with AI | 18% | 28% | 50% | Shah & Levy (18% of a mostly lawyer-written sample of federal complaints, early 2026; a lower bound for pro se); this detector on Supreme Court pro se petitions (21–28%, see RESULTS.md) |
| Share that reach a defendant (federal) | 35% | 45% | 53% | FJC IDB, FY2023–24 pro se cases: answered or litigated vs dismissed at screening |
| Share that reach a defendant (state) | 40% | 55% | 65% | Assumed near the federal figure; state courts screen less |
| Blended defense rate (partner + associate) | $275/h | $375/h | $500/h | Clio Legal Trends 2025 (Ohio civil litigation $296/h; national $349–362/h); corporate and insurer defense often $400–800/h |
| Hours per defendant, case ends at motion to dismiss (60% of defended cases) | 60 | 100 | 150 | Institute for Free Speech ($21k–55k to defeat a meritless suit, mostly at dismissal) |
| Hours per defendant, discovery / summary judgment / mid-case settlement (30%) | 250 | 400 | 600 | NCSC Civil Litigation Cost Model (state cases through trial: $43k–122k median) |
| Hours per defendant, long cases: trial, appeal, repeated motions (10%) | 600 | 900 | 1,400 | Same; heavy-tail allowance |
| Separately represented defendants per case | 1.5 | 2.0 | 2.5 | Median 3 named defendants in AI-flagged federal pro se cases; not all hire separate counsel |
| Judge and staff hours per case (screened out / reached a defendant) | 1 / 8 | 1.5 / 15 | 2 / 30 | RAND civil-justice cost studies (1 h per state civil case, 2.5 h federal, averaged over all cases) |
| Court cost per judge-hour, incl. chambers and clerk share | $850 federal, $730 state | | | Judgeship support cost (2011, $770k/yr) and RAND state "judge package" costs, inflated |

**Checks against known figures.** In the middle scenario a typical case that ends at a motion to dismiss costs one defendant about $38,000. That matches the Institute for Free Speech median ($39k) and the Federal Judicial Center's 2009 survey median ($20k in 2008 dollars, about $31k today). In this project's federal data (Federal MTD dataset, 2023–26), self-represented cases had a median of 31–37 docket entries by the time of the motion-to-dismiss ruling, 7–11 months after filing, which is consistent with 60–150 defense hours.

## Results per year

| | Low | Middle | High |
|---|---|---|---|
| Typical cost to one defendant, case ends at motion to dismiss | $16k | $38k | $75k |
| Average cost per defended case (all defendants, all stages) | $71k | $202k | $512k |
| **Federal** (defense + court time) | $0.18B | **$1.0B** | $5.3B |
| **State courts, national** | $0.84B | **$7.4B** | $52B |
| **All U.S.** | $1.0B | **$8.4B** | $57B |
| Ohio (state share by population) | $29M | $260M | $1.8B |
| A county of 100,000 people (by population) | $0.25M | $2.2M | $15M |
| Defended AI-assisted cases in that county | 3 | 10 | 29 |

Court time is the smaller part: about $0.07B federal and $0.4B state in the middle scenario. County and state figures are population shares of the national estimate, not measurements of any county.

## Sanity checks against published totals

| Our estimate (middle) | Published total | Share |
|---|---|---|
| Federal court time, $67M | Federal courts' salaries and expenses, $6.66B (FY2026 enacted) | 1% |
| State defense fees, $7.0B | Corporate litigation spending, $32B (BTI, 2026 projection; large companies only) | 22% |
| All defense fees, about $8B | U.S. tort system costs and compensation, $656B (U.S. Chamber ILR, 2025) | about 1% |

The federal numbers fit comfortably. The middle state figure is plausible because the $32B corporate total leaves out insurers, governments, individuals and smaller businesses. The high state figure is 1.6 times that corporate total, so read the high column as an upper bound.

## What drives the cost: more cases, and a heavy tail

- **Cases, not heavier cases.** In matched Texas appellate data (19 AI cases, 28 comparison pro se cases), the median AI case had the same number of filings (6) and about the same pages. Federal complaints flagged by this detector were not longer and reached the motion-to-dismiss ruling with fewer docket entries than unflagged ones.
- **The tail.** The heaviest tenth of Texas AI cases were about twice as heavy as the heaviest comparison cases (90th percentile: 22 vs 13 filings, 760 vs 415 total pages; about 2 cases per group, so suggestive only). A few cases that balloon account for most of the cost.

## Limits

- The AI share and the state case count are the least certain inputs; both move the totals in proportion.
- Defense hours and rates vary widely by defendant (an individual with a local lawyer vs a company with outside counsel).
- Federal per-case figures come from all civil cases, not pro se cases specifically.
- No data exist yet on county-level costs for AI-assisted cases; the county row is a population share.

## Sources

- Federal Judicial Center, [Integrated Database](https://www.fjc.gov/research/idb), civil, FY2017–2026.
- Shah and Levy, [Access to Justice in the Age of AI: Evidence from U.S. Federal Courts](https://avshah1.github.io/assets/pdf/papers/pro-se/Pro_Se_Automation.pdf) (March 2026).
- Clio, [Ohio lawyer rates](https://www.clio.com/resources/legal-trends/compare-lawyer-rates/oh/) and [national rates](https://clio.com/resources/legal-trends/compare-lawyer-rates/).
- Institute for Free Speech, [cost of defending a meritless defamation suit](https://ifs.org/?p=17779).
- Federal Judicial Center, [Litigation Costs in Civil Cases](https://www.fjc.gov/sites/default/files/2012/CostCiv1.pdf) (2010).
- NCSC, [Civil Litigation Cost Model](https://www.srln.org/system/files/attachments/CSPH_online2.pdf) (2013) and [The Landscape of Civil Litigation in State Courts](https://iaals.du.edu/sites/default/files/documents/publications/landscape_civil_justice_report_2015.pdf) (2015).
- RAND, [Costs of the Civil Justice System](https://www.rand.org/pubs/reports/R2985.html).
- Harvard Journal on Legislation on [judgeship costs](https://journals.law.harvard.edu/jol/wp-content/uploads/sites/86/2016/02/HLL102_crop.pdf).
- U.S. Courts, [FY2027 salaries and expenses](https://www.uscourts.gov/sites/default/files/document/section-04-salaries-expenses-fy2027.pdf) (FY2026 enacted).
- BTI via Law360, [litigation spending outlook](https://www.gibsondunn.com/wp-content/uploads/2025/09/GDC-Litigation-Spending-To-Keep-Growing-As-Biz-Risks-Run-High-Law360-9-18-25.pdf).
- U.S. Chamber ILR, [Tort Costs in America](https://www.uschamber.com/assets/documents/ILR-Tort-Costs-in-America_4thEd.pdf) (4th ed.).
